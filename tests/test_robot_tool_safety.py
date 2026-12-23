"""Robot-only physics tests. No room, network, rendering or model call is needed."""
import copy

import mujoco
import numpy as np
import pytest

from roboaide.robots import interface, tool_layer

ROBOTS = ["g1", "tiago_dual", "rby1a"]


@pytest.fixture(scope="module")
def models():
    return {}


@pytest.fixture
def layer(request, models):
    return make_layer(request.param, models)


def make_layer(name, models):
    try:
        interface.source_files(name)
    except FileNotFoundError:
        pytest.skip("robot sources are not installed")
    if name not in models:
        models[name] = interface.build_lineup_empty(name, settle_s=0)[0]
    model = copy.copy(models[name])
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    robot = interface.Robot(name, model, data, prefix="robot/")
    robot.place()
    mujoco.mj_forward(model, data)
    out = tool_layer.LineupLayer(robot)
    run(out, .7)
    return out


def run(layer, seconds):
    dt = layer.m.opt.timestep
    for _ in range(round(seconds / dt)):
        layer.step(dt)
        mujoco.mj_step(layer.m, layer.d)


def send(layer, op, cid=None, **data):
    ok, message = layer.start("robot", dict(op=op, call_id=cid, data=dict(data, wait=False)))
    assert ok, message
    assert not layer.busy
    return layer.result()


@pytest.mark.parametrize("layer", ROBOTS, indirect=True)
def test_stop_cancels_future_closure(layer):
    def opening():
        return layer.model_state()["grippers"]["left"]["opening_m"]

    send(layer, "gripper", "g", side="left", opening_m=0, force_n=10)
    run(layer, .1)
    before = opening()
    assert send(layer, "stop", call_id="g")["ok"]
    run(layer, 1.2)
    assert opening() >= before - .004


@pytest.mark.parametrize("layer", ROBOTS, indirect=True)
def test_invalid_batch_does_not_command_the_hand(layer):
    reply = send(layer, "action_batch", actions=[
        dict(op="gripper", data=dict(side="left", opening_m=0., force_n=10)),
        dict(op="joints", data=dict(group="arm_left", positions=[], duration=.25)),
    ])
    assert not reply["ok"]
    assert not layer.actions


@pytest.mark.parametrize("layer", ROBOTS, indirect=True)
def test_action_id_ownership_and_retry(layer):
    send(layer, "base_velocity", "c1", vx=.1, vy=0., wz=0., duration=3.)
    assert send(layer, "gripper", side="left", opening_m=.03, force_n=1.)["call_id"] != "c1"
    assert send(layer, "job", call_id="c1")["execution"]["op"] == "base_velocity"
    for _ in range(2):
        assert not send(layer, "gripper", "x", side="bad", opening_m=.03, force_n=1.)["ok"]


@pytest.mark.parametrize("layer", ["tiago_dual"], indirect=True)
def test_home_obeys_dynamics_and_estop(layer):
    send(layer, "joints", group="head", positions=[.4, -.8], duration=1)
    run(layer, 1.2)
    before = layer.d.qpos.copy()
    t = layer.d.time
    assert send(layer, "home")["ok"]
    assert not send(layer, "home", settle_steps=2)["ok"]
    assert layer.d.time == t
    np.testing.assert_array_equal(before, layer.d.qpos)
    send(layer, "estop", pressed=True)
    assert not send(layer, "home")["ok"]
    np.testing.assert_array_equal(before, layer.d.qpos)


@pytest.mark.parametrize("layer", ["tiago_dual", "rby1a"], indirect=True)
def test_zero_duration_has_no_drive_ramp(layer):
    send(layer, "base_velocity", vx=.3, vy=0, wz=0, duration=0.)
    run(layer, .04)
    np.testing.assert_array_equal(layer.d.ctrl[layer.rob.driver.wheel_act], 0.)


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_posture_and_emergency_stop(layer):
    assert not send(layer, "set_posture", rpy=[.1])["ok"]
    assert send(layer, "set_posture", "p", height=.1, duration=1.5)["status"] == "clipped"
    run(layer, .1)
    before = layer.rob.driver.robot.height
    assert send(layer, "stop", call_id="p")["ok"]
    run(layer, .1)
    assert layer.rob.driver.robot.height == before
    send(layer, "estop", pressed=True)
    assert not send(layer, "set_base_height", height=.65)["ok"]
    assert not send(layer, "gripper", side="right", opening_m=.01, force_n=1)["ok"]
    run(layer, 2.)
    fall = layer.model_state()["native"]["controller"]["fall"]
    assert fall and "pos" not in fall


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_invalid_native_command_preserves_active_mode(layer):
    driver = layer.rob.driver
    good = dict(kind="joint_position", minimum_time=2., position=[0.] * 7)
    assert send(layer, "submit", command=dict(arm_left=good))["ok"]
    original = driver.task["arm_left"]
    bad = dict(kind="impedance", link="ee_left", k_trans=[1.] * 3, k_rot=[1.] * 3)
    for cmd in (bad, dict(bad, k_trans=[2.], zeta=1.)):
        assert not send(layer, "submit", command=dict(arm_left=cmd))["ok"]
        assert driver.mode["arm_left"] == "position"
        assert driver.task["arm_left"] is original and not original["done"]


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_both_pad_gaps_match_the_opening(layer):
    m, d = layer.m, layer.d
    for side in ("left", "right"):
        pads = []
        for index in (1, 2):
            body = m.body(f"robot/ee_finger_{side[0]}{index}").id
            pads.extend(int(g) for g in np.flatnonzero(m.geom_bodyid == body)
                        if (m.geom_contype[g] or m.geom_conaffinity[g])
                        and m.geom_dataid[g] >= 0 and m.mesh(m.geom_dataid[g]).name.endswith("EE_FINGER_0"))
        assert len(pads) == 2
        for opening in (0., .008, .012, .032, .1):
            for index in (1, 2):
                d.joint(f"robot/gripper_finger_{side[0]}{index}").qpos[0] = -opening / 2
            mujoco.mj_forward(m, d)
            gap = mujoco.mj_geomDistance(m, d, *pads, .2, None)
            assert gap == pytest.approx(opening, abs=1e-6)


@pytest.mark.parametrize("layer", ["tiago_dual", "rby1a"], indirect=True)
def test_reopening_an_unpowered_hand_does_not_squeeze(layer):
    maximum = .09 if layer.rob.name == "tiago_dual" else .10
    for side in ("left", "right"):
        send(layer, "gripper", side=side, opening_m=0., force_n=0.)
    run(layer, 1.5)
    before = layer.model_state()["grippers"]
    for side in before:
        assert before[side]["force_n_raw"] == 0.
        send(layer, "gripper", side=side, opening_m=maximum, force_n=10.)
    for _ in range(30):
        run(layer, .01)
        for side, g in layer.model_state()["grippers"].items():
            assert g["opening_m"] >= before[side]["opening_m"] - .001
    for g in layer.model_state()["grippers"].values():
        assert g["opening_m"] == pytest.approx(maximum, abs=.001)


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_partial_dex3_closure_preserves_clearance(layer):
    for side in ("left", "right"):
        send(layer, "gripper", side=side, opening_m=.04, force_n=10.)
    for _ in range(80):
        run(layer, .01)
        for side in ("left", "right"):
            assert layer.rob.driver.opening(side) >= .038
    for side in ("left", "right"):
        assert layer.rob.driver.opening(side) == pytest.approx(.04, abs=.002)


@pytest.mark.parametrize("layer", ["tiago_dual"], indirect=True)
def test_unpowered_hand_rejects_joint_moves_and_home_before_motion(layer):
    send(layer, "gripper", side="left", opening_m=0., force_n=0.)
    joints = dict(group="hand_left", positions=[0., 0.], duration=1.)
    assert not send(layer, "joints", **joints)["ok"]
    assert not send(layer, "home")["ok"]
    assert not send(layer, "action_batch", actions=[
        dict(op="base_velocity", data=dict(vx=.5, vy=0., wz=0., duration=1.)),
        dict(op="joints", data=joints),
    ])["ok"]
    assert layer.rob.driver._hold is None
    assert send(layer, "gripper", side="left", opening_m=.09, force_n=10.)["ok"]
    assert send(layer, "joints", **joints)["ok"]


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_native_modes_and_cartesian_path_survive_checkpoint(layer, models):
    from roboaide.harness import capture

    restored = make_layer("rby1a", models)
    p, rotation = layer.rob.driver._link_pose("ee_right")
    pose = np.eye(4)
    pose[:3, 3] = p + [.01, 0., .04]
    angle = .2
    c, s = np.cos(angle), np.sin(angle)
    pose[:3, :3] = [[c, -s, 0.], [s, c, 0.], [0., 0., 1.]] @ rotation
    command = dict(
        arm_left=dict(kind="gravity_compensation", on=True, header=dict(control_hold_time=1.)),
        arm_right=dict(kind="cartesian", minimum_time=1.,
                       targets=[dict(ref="base", link="ee_right", T=pose.tolist(), v=.25, w=.5, a=.4)]),
    )
    assert send(layer, "submit", command=command)["ok"]
    restored.restore_state(layer.capture_state())
    capture.graft(restored, capture.save(layer, ("roboaide.robots",)))
    for attr in ("actuator_gainprm", "actuator_biasprm"):
        np.testing.assert_array_equal(getattr(restored.m, attr), getattr(layer.m, attr))
    run(layer, .25)
    run(restored, .25)
    np.testing.assert_array_equal(restored.d.qpos, layer.d.qpos)


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_redundant_estop_release_keeps_posture(layer):
    send(layer, "set_base_height", height=.67, duration=.8)
    run(layer, 1.2)
    assert not layer.rob.estopped()
    reply = send(layer, "estop", pressed=False)
    assert reply["ok"] and reply["applied"]["estop"] is False
    assert layer.rob.driver.robot.height == pytest.approx(.67)


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_encoder_turn_tracks_base_origin(layer):
    i = layer.rob.free_q
    xy = layer.d.qpos[i:i + 2].copy()
    send(layer, "base_velocity", vx=0., vy=0., wz=.5, duration=2.)
    run(layer, 1.5)
    motion = layer.model_state()["base"]["odom"]
    assert motion["vy"] == pytest.approx(-.228 * motion["wz"], abs=.0001)
    run(layer, 2.)
    odom = layer.model_state()["base"]["odom"]
    np.testing.assert_allclose([odom["x"], odom["y"]], layer.d.qpos[i:i + 2] - xy, atol=.02)


@pytest.mark.parametrize("layer", ROBOTS, indirect=True)
def test_invalid_motion_shapes_are_rejected_before_actuation(layer):
    move = dict(side="left", opening_m=.02, force_n=5)
    ok, _ = layer.start("robot", dict(op="gripper", data=move, call_id=""))
    assert not ok
    assert not layer.actions
    for bad in (dict(opening_m=[.02]), dict(force_n=[5]), dict(opening_m=True), dict(force_n="5")):
        assert not send(layer, "gripper", **(move | bad))["ok"]
        with pytest.raises(ValueError):
            layer.rob.gripper(**(move | bad))
    for bad in (dict(duration=True), dict(duration=601), dict(vx=[.1]), dict(wz="1")):
        assert not send(layer, "base_velocity", **(dict(vx=.1, vy=0., wz=0., duration=.5) | bad))["ok"]
    for q in ([[0.] * 7], [False] + [0.] * 6, ["0"] * 7):
        assert not send(layer, "joints", group="arm_left", positions=q, duration=1.)["ok"]
        with pytest.raises(ValueError):
            layer.rob.joints("arm_left", q, 1.)
    run(layer, .3)
    assert layer.model_state()["grippers"]["left"]["opening_m"] > .035


@pytest.mark.parametrize("layer", ROBOTS, indirect=True)
def test_stale_stop_cannot_control_a_new_hand_command(layer):
    send(layer, "gripper", "a", side="left", opening_m=.04, force_n=10.)
    send(layer, "gripper", "b", side="left", opening_m=0., force_n=10.)
    assert layer.actions["a"]["stop_reason"] == "preempted"
    assert not send(layer, "stop", call_id="a")["ok"]
    run(layer, 1.5)
    assert layer.model_state()["grippers"]["left"]["opening_m"] < .003
    assert layer.actions["b"]["execution_status"] == "completed"


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_submit_stop_and_cancel_are_scoped_to_their_commands(layer):
    head = dict(kind="joint_position", position=[.3, .1], minimum_time=1.)
    base = dict(kind="se2_velocity", linear=[.2, 0.], angular=0., header=dict(control_hold_time=2.))
    send(layer, "submit", "head", command=dict(head=head))
    send(layer, "submit", "base", command=dict(base=base))
    assert send(layer, "stop", call_id="head")["ok"]
    assert layer.actions["head"]["finish_codes"] == {"head": "kCanceled"}
    assert not layer.rob.driver.task["base"]["done"]
    send(layer, "submit", "first", command=dict(head=head))
    send(layer, "joints", "second", group="head", positions=[-.2, .1], duration=.5)
    assert layer.actions["first"]["finish_codes"] == {"head": "kPreempted"}
    assert send(layer, "cancel")["ok"]
    assert layer.actions["base"]["finish_codes"] == {"base": "kCanceled"}
    run(layer, .8)
    assert layer.actions["second"]["execution_status"] == "completed"
    assert layer.d.joint("robot/head_0").qpos[0] == pytest.approx(-.2, abs=.005)


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_untimed_mode_keeps_a_stoppable_job(layer):
    command = dict(arm_left=dict(kind="gravity_compensation", on=True))
    ok, _ = layer.start("robot", dict(op="submit", call_id="mode", data=dict(command=command)))
    assert ok
    run(layer, .1)
    assert not layer.busy
    assert layer.result()["execution_status"] == "running"
    assert layer.rob.busy() and layer.rob.driver.mode["arm_left"] == "free"
    assert send(layer, "stop", call_id="mode")["ok"]
    assert layer.rob.driver.mode["arm_left"] == "position"
    assert not layer.rob.busy()


@pytest.mark.parametrize("layer", ["tiago_dual"], indirect=True)
def test_replacing_batch_member_holds_siblings_and_preserves_replacement(layer):
    actions = [dict(op="gripper", data=dict(side=s, opening_m=0., force_n=10.)) for s in ("left", "right")]
    send(layer, "action_batch", "both", actions=actions)
    run(layer, .1)
    before = layer.model_state()["grippers"]["right"]["opening_m"]
    send(layer, "gripper", "left", side="left", opening_m=.02, force_n=10.)
    assert layer.actions["both"]["execution_status"] == "failed"
    assert layer.actions["both.0"]["stop_reason"] == "preempted"
    assert layer.actions["both.1"]["stop_reason"] == "batch_member_failed:both.0"
    run(layer, 1.)
    hands = layer.model_state()["grippers"]
    assert hands["left"]["opening_m"] == pytest.approx(.02, abs=.001)
    assert hands["right"]["opening_m"] == pytest.approx(before, abs=.001)


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_slow_base_waits_for_the_braking_ramp(layer):
    send(layer, "set_base_acceleration", linear=.05, angular=.5)
    send(layer, "base_velocity", "drive", vx=.14, vy=0., wz=0., duration=.1)
    run(layer, 3.)
    assert layer.actions["drive"]["execution_status"] == "running"
    assert layer.rob.driver.base_cmd[0] > .12
    run(layer, 3.)
    assert layer.actions["drive"]["execution_status"] == "completed"
    np.testing.assert_array_equal(layer.rob.driver.base_cmd, 0.)
    assert layer._base_speed()[0] < .02


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_native_timeout_uses_planned_time_and_hold(layer):
    head = dict(kind="joint_position", position=[.2, 0.], velocity_limit=[.005, .05],
                header=dict(control_hold_time=2.))
    reply = send(layer, "submit", command=dict(head=head))
    planned = layer.rob.driver.task["head"]["T"]
    assert planned > 74.
    assert reply["timeout_s"] == pytest.approx(30. + 1.5 * (planned + 2.), abs=.001)


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_zero_interpolation_still_waits_for_the_posture(layer):
    ok, _ = layer.start("robot", dict(op="set_base_height", data=dict(height=.24)))
    assert ok
    run(layer, .05)
    assert layer.busy and layer.rob.busy()
    run(layer, 2.5)
    assert not layer.busy and not layer.rob.busy()
    assert layer.result()["execution_status"] == "completed"
    assert .24 < layer.rob.driver.robot.pelvis_height() < .28


@pytest.mark.parametrize("layer", ["tiago_dual"], indirect=True)
def test_joint_abort_reaches_the_job(layer):
    send(layer, "gripper", side="left", opening_m=.088, force_n=.01)
    send(layer, "joints", "hand", group="hand_left", positions=[0., 0.], duration=.5)
    run(layer, 1.8)
    assert layer.actions["hand"]["execution_status"] == "running"
    run(layer, .8)
    assert layer.actions["hand"]["execution_status"] == "failed"
    assert "aborted" in layer.actions["hand"]["stop_reason"]


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_invalid_native_shapes_and_bounds_are_atomic(layer):
    head = dict(kind="joint_position", position=[.2, .1], minimum_time=3.)
    assert send(layer, "submit", "active", command=dict(head=head))["ok"]
    arm = dict(kind="joint_position", position=[0.] * 7)
    target = dict(link="ee_left", ref="base", T=np.eye(4).tolist(), v=.1, w=.5, a=.1)
    for bad in (dict(arm, minimum_time=True), dict(arm, velocity_limit=[.5, .1]),
                dict(arm, position=[[0.] * 7]), dict(arm, acceleration_limit=0.), dict(arm, velocity_limit=1e-8, position=[1.] * 7),
                dict(arm, unused_limit=1.), dict(kind="cartesian", targets=[dict(target, T=np.eye(4).ravel().tolist())]),
                dict(kind="cartesian", targets=[target], stop_position_error=-1.),
                dict(kind="impedance", link="ee_left", T=np.zeros((4, 4)).tolist(), k_trans=[1.] * 3, k_rot=[1.] * 3, zeta=1.)):
        assert not send(layer, "submit", command=dict(head=head, arm_left=bad))["ok"]
    for bad in (dict(linear=[[0., 0.]]), dict(acc_limit=[[.1, -.1], .1]), dict(angular="1")):
        assert not send(layer, "submit", command=dict(head=head, base=dict(kind="se2_velocity", **bad)))["ok"]
    assert layer.actions["active"]["execution_status"] == "running"
    assert layer.rob.driver.task["head"]["owner"] == "active"
    assert not send(layer, "ft", side="left", raw="false")["ok"]
    assert not send(layer, "tare", side="")["ok"]


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_ik_checks_seeds_and_reports_final_iterate(layer):
    from scipy.spatial.transform import Rotation

    drv = layer.rob.driver
    target = np.eye(4)
    target[:3, 3], target[:3, :3] = drv._link_pose("ee_left")
    names = drv.groups["arm_left"]
    seed = [float(layer.d.qpos[drv.qadr[n]]) for n in names]
    for bad in (dict(q0=[seed[0] + 2 * np.pi] + seed[1:]), dict(q0=seed[:-1]), dict(names=[names[0]] * 2),
                dict(iters=0), dict(iters=1.5), dict(tol=[.001]), dict(tol=[.001, 0.])):
        assert not send(layer, "ik", link="ee_left", T=target.tolist(), **bad)["ok"]
    target[:3, 3] += [.16, 0., .15]
    angles, ep, er = send(layer, "ik", link="ee_left", T=target.tolist(), iters=1)["result"]
    data = mujoco.MjData(layer.m)
    data.qpos[:] = layer.d.qpos
    data.qpos[[drv.qadr[n] for n in names]] = angles
    mujoco.mj_kinematics(layer.m, data)
    p, rotation = drv._link_pose("ee_left", data=data)
    assert ep == pytest.approx(np.linalg.norm(p - target[:3, 3]))
    assert er == pytest.approx(Rotation.from_matrix(rotation @ target[:3, :3].T).magnitude())


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_cartesian_error_limit_stops_on_measured_tracking_error(layer):
    target = np.eye(4)
    target[:3, 3], target[:3, :3] = layer.rob.driver._link_pose("ee_left")
    target[:3, 3] += [.12, 0., -.1]
    cmd = dict(kind="cartesian", minimum_time=.75, stop_position_error=.001,
               targets=[dict(ref="base", link="ee_left", T=target.tolist(), v=.5, w=.8, a=2.)])
    assert send(layer, "submit", "track", command=dict(arm_left=cmd))["ok"]
    run(layer, .8)
    record = layer.actions["track"]
    assert record["execution_status"] == "failed"
    assert record["finish_codes"] == {"arm_left": "kUnexpectedState"}
    assert "tracking limit" in record["stop_reason"]


@pytest.mark.parametrize("name", ROBOTS)
def test_bilateral_grasp_and_release_on_two_thicknesses(name):
    """Only actual contacts with the plates count, independent of motor current."""
    from tests.robot_grasp_check import squeeze

    try:
        interface.source_files(name)
    except FileNotFoundError:
        pytest.skip("robot sources are not installed")

    plates = {"left": .020, "right": .040}
    world = ""
    for i, (side, width) in enumerate(plates.items()):
        half = width / 2
        size = f"{half} .04 .012" if name == "rby1a" else f".04 {half} .012"
        world += (f'<body name="{side}" mocap="true" pos="5 5 {5 + i}">'
                  f'<geom type="box" name="plate_{side}" size="{size}" friction=".6 .005 .0001"/></body>')
    model = interface.build_lineup_empty(name, extra_world=world, settle_s=0)[0]
    layer = make_layer(name, {name: model})
    drv, m, d = layer.rob.driver, layer.m, layer.d

    def open_hands():
        for side in plates:
            send(layer, "gripper", side=side, opening_m=.1, force_n=10.)

    open_hands()
    run(layer, .8)
    for side in plates:
        if name == "g1":
            site = drv.ee[side]
        elif name == "tiago_dual":
            site = drv.ee_site[side]
        else:
            site = drv.site["ee_" + side]
        i = m.body_mocapid[m.body(side).id]
        d.mocap_pos[i] = d.site_xpos[site]
        if name == "g1":
            d.mocap_pos[i] += d.site_xmat[site].reshape(3, 3) @ [0., .006, .018]
        mujoco.mju_mat2Quat(d.mocap_quat[i], d.site_xmat[site])
    mujoco.mj_forward(m, d)

    def load(side):
        return squeeze(m, d, m.geom("plate_" + side).id, name)

    for side in plates:
        assert load(side) == 0.
        send(layer, "gripper", side, side=side, opening_m=0., force_n=10.)
    run(layer, 2.)
    for side, width in plates.items():
        assert layer.actions[side]["execution_status"] == "completed"
        assert load(side) > 1.
        if name != "g1":
            assert layer.model_state()["grippers"][side]["opening_m"] == pytest.approx(width, abs=.002)
    if name == "g1":
        for side in plates:
            ref = [c.q for c in drv.robot.hand_cmd[side].motor_cmd]
            send(layer, "gripper", side=side, opening_m=0., force_n=10.)
            assert [c.q for c in drv.robot.hand_cmd[side].motor_cmd] == ref
        run(layer, .3)
        for side in plates:
            assert load(side) > 1.
    open_hands()
    run(layer, 1.5)
    for side in plates:
        assert load(side) == 0.


@pytest.mark.parametrize("layer", ROBOTS, indirect=True)
def test_driver_takes_control_away_from_old_tool_id(layer):
    send(layer, "gripper", "tool", side="left", opening_m=.04, force_n=10.)
    layer.rob.driver.gripper("left", 0., 10.)
    assert not send(layer, "stop", call_id="tool")["ok"]
    assert layer.actions["tool"]["stop_reason"] == "preempted"
    run(layer, 1.5)
    assert layer.model_state()["grippers"]["left"]["opening_m"] < .003


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_native_driver_cancellation_reaches_tool_jobs(layer):
    send(layer, "base_velocity", "drive", vx=.2, vy=0., wz=0., duration=.5)
    send(layer, "gripper", "hand", side="left", opening_m=0., force_n=10.)
    run(layer, .1)
    before = layer.model_state()["grippers"]["left"]["opening_m"]
    layer.rob.driver.cancel(None)
    run(layer, 1.2)
    for cid in ("drive", "hand"):
        assert layer.actions[cid]["execution_status"] == "failed"
        assert "kCanceled" in layer.actions[cid]["stop_reason"]
    assert layer.model_state()["grippers"]["left"]["opening_m"] >= before - .001


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_direct_dex3_message_is_not_overwritten_by_a_grip_ramp(layer):
    from roboaide.robots.g1.sdk import HandCmd

    send(layer, "gripper", "tool", side="left", opening_m=0., force_n=10.)
    run(layer, .1)
    command = HandCmd()
    layer.rob.driver.dex3["left"].Write(command)
    run(layer, .05)
    assert layer.actions["tool"]["stop_reason"] == "preempted"
    assert all(c.q == 0. for c in command.motor_cmd)


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_later_rate_change_cannot_extend_active_braking(layer):
    move = dict(vx=.2, vy=0., wz=0., duration=.1)
    assert send(layer, "base_velocity", "first", **move)["ok"]
    run(layer, .08)
    assert send(layer, "set_base_acceleration", linear=.001, angular=.1)["ok"]
    run(layer, 1.)
    assert layer.actions["first"]["execution_status"] == "completed"
    np.testing.assert_array_equal(layer.rob.driver.base_cmd, 0.)
    assert not send(layer, "base_velocity", **dict(move, vx=.5))["ok"]
    assert send(layer, "base_velocity", **dict(move, vx=0., duration=0.))["ok"]


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_zero_duration_navigation_reports_a_stop(layer):
    reply = send(layer, "base_velocity", vx=.2, vy=0., wz=.2, duration=0.)
    assert reply["status"] == "clipped"
    assert reply["applied"]["vx"] == reply["applied"]["wz"] == 0.
    np.testing.assert_array_equal(layer.rob.driver.robot.nav, 0.)


@pytest.mark.parametrize("layer", ["g1"], indirect=True)
def test_dex3_force_updates_keep_only_the_live_grasp(layer):
    drv = layer.rob.driver
    r = drv.robot

    def grip(cid, force, opening=0.):
        return send(layer, "gripper", cid, side="left", opening_m=opening, force_n=force)

    def targets():
        return [c.q for c in r.hand_cmd["left"].motor_cmd]

    assert grip("start", 10.)["ok"]
    run(layer, .3)
    first = drv.grip_plan["left"]["t0"]
    pose, cap = targets(), r.hand_cap["left"].copy()
    assert grip("change", 5.)["ok"]
    assert layer.actions["start"]["stop_reason"] == "preempted"
    assert drv.grip_plan["left"]["t0"] == first
    assert targets() == pose
    assert np.all(r.hand_cap["left"] < cap)
    assert grip("restore", 10.)["ok"]
    np.testing.assert_array_equal(r.hand_cap["left"], cap)
    assert targets() == pose

    assert grip("release", 10., .05)["ok"]
    assert drv.grip_plan["left"]["t0"] > first
    assert targets() != pose
    assert grip("off", 0.)["ok"]
    assert drv.grip_plan["left"] is r.hand_cmd["left"] is r.hand_cap["left"] is None
    run(layer, .05)
    assert grip("again", 10.)["ok"]
    assert drv.grip_plan["left"]["t0"] == layer.d.time
    assert send(layer, "stop", call_id="again")["ok"]
    assert drv.grip_plan["left"] is None
    np.testing.assert_array_equal(targets(), layer.d.qpos[r.hand_q["left"]])

    assert grip("last", 10.)["ok"]
    send(layer, "joints", group="hand_left", positions=[0.] * 7, duration=0.)
    assert drv.grip_plan["left"] is None
    assert layer.actions["last"]["stop_reason"] == "preempted"
    assert grip("pre_estop", 10.)["ok"]
    send(layer, "estop", pressed=True)
    assert drv.grip_plan["left"] is r.hand_cmd["left"] is r.hand_cap["left"] is None
    assert not grip("blocked", 10.)["ok"]
    assert send(layer, "estop", pressed=False)["ok"]
    assert drv.grip_plan["left"] is r.hand_cmd["left"] is r.hand_cap["left"] is None
    run(layer, .05)
    assert grip("restart", 10.)["ok"]
    assert drv.grip_plan["left"]["t0"] == layer.d.time


@pytest.mark.parametrize("layer", ["tiago_dual", "stretch3"], indirect=True)
def test_fall_clears_drive_without_issuing_another_motion(layer):
    assert send(layer, "base_velocity", "go", vx=.3, vy=0., wz=0., duration=3.)["ok"]
    run(layer, .3)
    q = layer.rob.free_q
    layer.d.qpos[q+2] = .37
    layer.d.qpos[q+3:q+7] = [np.cos(.32), np.sin(.32), 0., 0.]
    mujoco.mj_forward(layer.m, layer.d)
    run(layer, .03)
    drv = layer.rob.driver
    assert layer.actions["go"]["execution_status"] == "failed"
    if layer.rob.name == "tiago_dual":
        assert drv._hold is None
        np.testing.assert_array_equal(layer.d.ctrl[drv.wheel_act], 0.)
    else:
        assert drv._vel_until is None


@pytest.mark.parametrize("layer", ["rby1a"], indirect=True)
def test_explicit_stop_with_tiny_new_acceleration(layer):
    assert send(layer, "base_velocity", "drive", vx=.4, vy=0., wz=0., duration=3.)["ok"]
    run(layer, .7)
    assert send(layer, "set_base_acceleration", linear=.00001, angular=.1)["ok"]
    assert send(layer, "base_velocity", "brake", vx=0., vy=0., wz=0., duration=0.)["ok"]
    run(layer, 1.)
    np.testing.assert_array_equal(layer.rob.driver.base_cmd, 0.)
