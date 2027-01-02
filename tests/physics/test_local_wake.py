"""An attachment change must wake both sides and their sleeping neighbours."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from robocare.behaviors.core import World
from robocare.harness.backend import MujocoBackend
from robocare.physics import speed


def setup_scene(home, *, settled=True):
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".001"><flag sleep="enable"/></option>
      <worldbody>
        <body name="base" pos="0 0 .8"><freejoint/><geom size=".02" mass=".1"/></body>
        <body name="attached" pos="0 0 .7"><freejoint/><geom size=".02" mass=".1"/></body>
        <body name="remote" pos="1 0 .1"><joint axis="0 0 1"/><geom size=".03"/></body>
      </worldbody>
      <equality>
        <weld name="pin" body1="base" solref=".003 1"/>
        <weld name="link" body1="base" body2="attached" solref=".003 1"/>
      </equality>
    </mujoco>""")
    speed.enable_sleep(model)
    data = mujoco.MjData(model)
    world = World(model, data, [])
    pin = world._writer("equality_active", "pin", "test", "pin")
    link = world._writer("equality_active", "link", "test", "link")
    pin(True)
    link(True)
    mujoco.mj_step(model, data, 500)
    assert not data.ntree_awake
    if settled:
        sim = SimpleNamespace(rooms={"a": world}) if home else world
        MujocoBackend.mark_initial(SimpleNamespace(sim=sim))
    return world, pin, link


@pytest.mark.parametrize("home", [False, True])
def test_release_wakes_the_whole_sleeping_island(home):
    w, pin, _ = setup_scene(home)
    m, d = w.model, w.data
    before = d.xpos.copy()
    pin(False)
    w._do_wake()
    np.testing.assert_array_equal(d.tree_awake, [1, 1, 0])
    assert d.nv_awake == 12
    mujoco.mj_step(m, d, 100)
    np.testing.assert_allclose(d.qvel[[2, 8]], [-0.981, -0.981], atol=1e-6)
    np.testing.assert_allclose(before[1:3, 2] - d.xpos[1:3, 2], 0.049, atol=0.001)
    np.testing.assert_array_equal(d.xpos[3], before[3])
    assert not d.tree_awake[2]


@pytest.mark.parametrize("home", [False, True])
def test_removing_link_releases_only_the_unpinned_part(home):
    w, _, link = setup_scene(home)
    m, d = w.model, w.data
    link(False)
    w._do_wake()
    np.testing.assert_array_equal(d.tree_awake, [1, 1, 0])
    mujoco.mj_step(m, d, 150)
    assert d.xpos[1, 2] == pytest.approx(0.8, abs=1e-4)
    assert d.xpos[2, 2] < 0.6
    assert not d.tree_awake[2]


@pytest.mark.parametrize("order", ["initial", "before", "after"])
def test_global_wake_dominates_local_requests(order):
    w, pin, link = setup_scene(True, settled=order != "initial")
    if order == "before":
        w.wake()
    pin(False)
    link(False)
    if order == "after":
        w.wake()
    w._do_wake()
    assert w.data.ntree_awake == w.model.ntree
    assert not w._wake


def test_two_independent_constraints_in_the_same_pass():
    m = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".001" gravity="0 0 0"><flag sleep="enable"/></option>
      <worldbody>
        <body name="a"><freejoint/><geom size=".02"/></body>
        <body name="b" pos=".2 0 0"><freejoint/><geom size=".02"/></body>
        <body name="c" pos=".4 0 0"><freejoint/><geom size=".02"/></body>
        <body name="d" pos=".6 0 0"><freejoint/><geom size=".02"/></body>
      </worldbody>
      <equality>
        <weld name="join" body1="a" body2="b" active="false"/>
        <weld name="fix" body1="c" active="false"/>
      </equality>
    </mujoco>""")
    d = mujoco.MjData(m)
    world = World(m, d, [])
    join = world._writer("equality_active", "join", "test", "join")
    fix = world._writer("equality_active", "fix", "test", "fix")
    join(False)
    fix(False)
    mujoco.mj_step(m, d, 100)
    assert not d.ntree_awake
    MujocoBackend.mark_initial(SimpleNamespace(sim=world))
    join(True)
    fix(True)
    world._do_wake()
    assert d.nv_awake == 18
    np.testing.assert_array_equal(d.tree_awake, [1, 1, 1, 0])
    d.qfrc_applied[0] = 1.0
    mujoco.mj_step(m, d, 100)
    assert d.qvel[6] > 0.0 and not d.tree_awake[3]


@pytest.mark.parametrize("settled, delta, rests", [(False, 1e-9, False), (True, 1e-9, True), (True, 1e-6, False)])
def test_varying_passive_damping_allows_rest_and_force_still_wakes(settled, delta, rests):
    m = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep=".001"><flag sleep="enable"/></option>
      <worldbody>
        <body><joint name="rocker"/><geom size=".02"/></body>
      </worldbody>
    </mujoco>""")
    d = mujoco.MjData(m)
    w = World(m, d, [])
    write = w._writer("joint_damping", "rocker", "test", "damping")
    if settled:
        MujocoBackend.mark_initial(SimpleNamespace(sim=w))
    for i in range(4 * mujoco.mjMINAWAKE):
        mujoco.mj_step(m, d)
        if not d.tree_awake[0]:
            break
        damping = 0.03 + i * delta
        write(damping)
        assert m.dof_damping[0] == damping
    assert bool(d.tree_awake[0]) != rests
    if rests:
        d.qfrc_applied[0] = 0.03
        mujoco.mj_step(m, d)
        assert d.tree_awake[0] and d.qvel[0] > 0.0


def test_passive_damping_does_not_cancel_an_explicit_wake():
    w, _, _ = setup_scene(True, settled=True)
    write = w._waking("joint_damping", "test", lambda _: None, (2,))
    write(0.3)
    write(0.4)
    assert w._wake is True
    w._do_wake()
    assert w.data.tree_awake[2]


def test_approach_wakes_support_island_before_contact_and_allows_rest_afterwards():
    from robocare.physics import speed

    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option gravity="0 0 0" timestep=".001"><flag sleep="enable"/></option>
          <worldbody>
            <body name="table"><freejoint/><geom size=".01"/></body>
            <body name="load" pos="0 0 .04"><freejoint/><geom size=".01"/></body>
            <body name="far" pos="2 0 0"><freejoint/><geom size=".01"/></body>
            <body name="finger" pos="1 0 0" mocap="true"><geom size=".01"/></body>
          </worldbody>
          <equality><weld body1="table" body2="load"/></equality>
        </mujoco>""")
    d = mujoco.MjData(m)
    check = speed.approach_guard(m, [m.body("load").id], [m.body("finger").id])
    mujoco.mj_step(m, d, 100)
    check(d)
    assert not any(d.tree_awake)
    d.mocap_pos[0] = [0.05, 0, 0.04]
    mujoco.mj_forward(m, d)
    assert d.ncon == 0
    for _ in range(40):
        check(d)
        mujoco.mj_step(m, d)
        np.testing.assert_array_equal(d.tree_awake, [1, 1, 0])
    d.mocap_pos[0] = [1, 0, 0]
    for _ in range(40):
        check(d)
        mujoco.mj_step(m, d)
    assert not any(d.tree_awake)


@pytest.mark.parametrize("kind", ["body_collide", "equality_active"])
@pytest.mark.parametrize("primed", [False, True])
def test_first_release_of_sleeping_support(kind, primed):
    weld = kind == "equality_active"
    active = '<equality><weld body1="tray" name="hold"/></equality>' if weld else ""
    model = mujoco.MjModel.from_xml_string(f"""
        <mujoco><option integrator="discrete" timestep=".001"><flag sleep="enable"/></option>
          <worldbody>
            <body name="tray" pos="0 0 .3">{"<freejoint/>" if weld else ""}
              <geom type="box" size=".08 .08 .01" mass=".25"/></body>
            <body name="load" pos="0 0 .33"><freejoint/><geom type="box" size=".02 .02 .02" mass=".1"/></body>
            <body name="remote" pos="2 0 1"><joint/><geom size=".05"/></body>
          </worldbody>{active}
        </mujoco>
    """)
    data = mujoco.MjData(model)
    world = World(model, data, [])
    write = world.writer(kind, "hold" if weld else "tray", "test")
    world.advance(500)
    assert not data.ntree_awake
    z = data.body("load").xipos[2]
    if primed:
        write(True)
        assert not world._wake  # writing the existing value is free
        MujocoBackend.mark_initial(SimpleNamespace(sim=world))
    write(False)
    world.advance()
    assert data.tree_awake[model.body_treeid[model.body("load").id]]
    if weld:
        assert not data.tree_awake[-1]
    world.advance(100)
    assert z - data.body("load").xipos[2] == pytest.approx(0.049, abs=0.001)


def test_coupled_dial_ignores_roundoff_but_accumulates_slow_motion():
    from robocare.behaviors.devices import CoupledJoints

    dial = CoupledJoints("dial", dict(deadband_frac=0.0, stiffness=80.0))
    dial.l0, dial.l1, dial.f0, dial.f1 = 0.0, 1.0, 0.0, 0.066
    dial.s["follower_target"] = 0.033

    def move(fraction):
        return dial.step(dict(leader=fraction, follower=0.033), 0.001)

    assert move(0.5 + 1e-12) is None
    assert move(0.5 + 9e-10) is None
    assert dial.s["follower_target"] == 0.033
    assert move(0.5 + 1.1e-9) == dict(follower_spring=(80.0, (0.5 + 1.1e-9) * 0.066))
    assert move(1 - 1e-12)
    assert move(1) == dict(follower_spring=(80.0, 0.066))
    assert move(1) is None
    assert move(1e-12)
    assert move(0) == dict(follower_spring=(80.0, 0.0))

    dial.p["stiffness"] = 10000.0
    assert move(1e-10)  # The load change exceeds 1e-8 even for this tiny displacement.
