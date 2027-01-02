"""Local device subscriptions must preserve ordering, clock edges and recovery."""

from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from benchmark.home import bindings as behaviors
from benchmark.objects.appliances import Dishwasher
from benchmark.objects.fridge import FridgeFreezer
from benchmark.objects.hardware import S04RailDamper
from benchmark.objects.indicators import CircuitIndicator
from benchmark.objects.lounge.intercom import Intercom
from benchmark.objects.microwave import MicrowaveOven
from robocare.behaviors.core import World
from robocare.behaviors.devices import Lamp, Television
from robocare.behaviors.events import watch_poses
from robocare.behaviors.library.kitchen_aids import DialScale
from tests.behaviors.test_receiver_demand import room


def build(*rows):
    template = '<body name="{0}"><joint name="{0}" type="slide" range="0 1"/><geom size=".01"/></body>'
    names = ("a", "b", "door", "drawer", "dial", "load", "motor")
    bodies = "".join(template.format(n) for n in names)
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><option timestep=".001"/><worldbody>' + bodies + "</worldbody></mujoco>"
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    buttons = [dict(name=k, type="SpringReturnButton", bind=dict(joint=k)) for k in ("a", "b")]
    return World(m, d, buttons + list(rows), frames={"oven": {"body": "world"}})


def advance(w, n=1, home=False):
    for _ in range(n):
        w.data.time += w.dt
        if home:
            behaviors.step({"room": w})
        else:
            w.step()


@pytest.mark.parametrize("home", [False, True])
def test_idle_scalar_inputs_detect_device_edits_without_motion(home):
    w = build(dict(name="catch", type="Latch", bind={"door": "door"}))
    button, latch = w.behaviors["a"], w.behaviors["catch"]
    w.data.joint("a").qpos[0] = 0.3
    advance(w, 5, home)
    button.rest = 0.1
    latch.s["open_frac"] = 0.8
    advance(w, 1, home)
    assert button.s["travel_frac"] == (0.3 - 0.1) / 0.9
    assert latch.s["open_frac"] == 0.0
    advance(w, 3, home)
    button.p.update(press_frac=0.1, release_frac=0.05)
    latch.p = dict(latch.p, open_tol=-0.1)
    advance(w, 1, home)
    assert button.s["pressed"] and button.s["last_press_time"] == w.data.time
    assert latch.s["open"] and latch.s["open_count"] == 1
    advance(w, 10, home)
    assert button.s["held_s"] == pytest.approx(10 * w.dt)


@pytest.mark.parametrize("home", [False, True])
def test_stationary_cap_observes_replaced_state_and_new_threshold(home):
    w = build(dict(name="cap", type="SealedCap", bind=dict(turn="dial", friction="dial", damping="dial")))
    cap = w.behaviors["cap"]
    w.data.joint("dial").qpos[0] = 0.15
    advance(w, 5, home)
    assert cap.s["tight_now"]
    angle = cap.s["turn_deg"]
    cap.s.update(turn_deg=-1.0)
    advance(w, 5, home)
    assert cap.s["turn_deg"] == angle
    cap.p["loosen"] = 0.1
    advance(w, 1, home)
    assert cap.s["loosen_count"] == 1
    assert cap.s["pop_time"] == round(w.data.time, 3)
    advance(w, 4, home)
    cap.s = dict(cap.s, turn_deg=-1.0)
    advance(w, 1, home)
    assert cap.s["turn_deg"] == angle and cap.s["loosen_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_idle_button_keeps_signed_input_and_custom_clock(home):
    w = build()
    button = w.behaviors["a"]
    button._readers[1] = ("t", lambda: w.data.time + 0.25)
    advance(w, 4, home)
    w.data.joint("a").qpos[0] = -0.0
    advance(w, 3, home)
    assert np.signbit(button._inp["joint"])
    assert button._inp["t"] == w.data.time + 0.25


@pytest.mark.parametrize("home", [False, True])
def test_meter_samples_hand_pose_and_reasserts_zero_force(home):
    w = build(
        dict(
            name="gauge",
            type="GripDyno",
            bind=dict(
                pointer="a",
                peak="b",
                squeeze="load",
                span="dial",
                release="drawer",
                grip="oven",
                hands={"user": "door"},
                force="load",
            ),
        )
    )
    meter = w.behaviors["gauge"]
    i = int(w.model.jnt_dofadr[w.model.joint("load").id])
    advance(w, 3, home)
    assert not meter._ready()
    for force in (5.0, -0.0):
        w.data.qfrc_applied[i] = force
        advance(w, 1, home)
        assert w.data.qfrc_applied[i] == 0.0 and not np.signbit(w.data.qfrc_applied[i])
    pos = w.data.xpos[w.model.body("door").id]
    pos[0] = 1.0
    advance(w, 3, home)
    assert not w.command("gauge", "squeeze")["ok"]
    pos[0] = 0.0
    advance(w, 3, home)
    assert w.command("gauge", "squeeze")["ok"]
    assert meter.s["_sq"][0] == w.data.time
    advance(w, 2, home)
    assert w.data.qfrc_applied[i] > 0.0


@pytest.mark.parametrize("home", [False, True])
def test_cutter_wakes_on_contact_free_device_edge(home):
    w = build(
        dict(
            name="cutter",
            type="PressCutter",
            bind=dict(blade="drawer", seat="oven", items={"egg": "load"}, done={"egg": "a.pressed"}),
        )
    )
    cutter = w.behaviors["cutter"]
    advance(w, 3, home)
    assert not cutter._ready()
    w.data.joint("a").qpos[0] = 0.99
    advance(w, 1, home)
    assert cutter.s["cut_log"] == [[round(w.data.time, 3), "egg"]]
    advance(w, 3, home)
    assert cutter.s["cut_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_seated_lid_observes_both_frames_and_thresholds(home):
    w = build(dict(name="lid", type="SeatedLid", every_s=0.001, bind=dict(lid="load", seat="door")))
    lid = w.behaviors["lid"]
    advance(w, 3, home)
    assert lid.s["seated"] and not lid._ready()
    w.data.body("load").xpos[0] = 0.025
    advance(w, 3, home)
    assert not lid.s["seated"] and lid.s["remove_count"] == 1
    w.data.body("door").xpos[0] = 0.015
    advance(w, 1, home)
    assert not lid.s["seated"] and lid.s["distance"] == pytest.approx(0.01)
    lid.p["tol"] = 0.012
    advance(w, 2, home)
    assert lid.s["seated"] and lid.s["replace_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_replacing_idle_button_logic_after_binding_keeps_the_callback_live(home):
    w = build()
    advance(w, 4, home)
    button = w.behaviors["a"]
    seen = []
    original = button.step

    def sample(inp, dt):
        seen.append(inp["t"])
        return original(inp, dt)

    button.step = sample
    advance(w, 4, home)
    assert len(seen) == 4 and seen[-1] == w.data.time


@pytest.mark.parametrize("home", [False, True])
def test_rebond_retests_a_stationary_closed_blade(home):
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001"/><worldbody>
          <body name="part"><freejoint/><geom size=".01"/></body>
          <body name="blade"><joint name="trigger"/><geom size=".01"/></body>
        </worldbody><equality><weld name="bond" body1="part"/></equality></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(
        m,
        d,
        [
            dict(
                name="egg",
                type="BondBreak",
                bind=dict(trigger="trigger", welds=["bond"]),
                params=dict(trigger_below=0.1),
            )
        ],
    )
    advance(w, 4, home)
    egg = w.behaviors["egg"]
    assert egg.s["broken"] and not egg._ready()
    assert w.command("egg", "rebond")["ok"]
    assert d.eq_active[0]
    advance(w, 1, home)
    assert not d.eq_active[0] and egg.s["break_count"] == 2
    assert egg.s["break_time"] == round(d.time, 4)


@pytest.mark.parametrize("home", [False, True])
def test_reacher_sees_contact_after_idle_and_a_lock_edge(home):
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001" gravity="0 0 0"><flag sleep="enable"/></option>
          <worldbody>
            <body name="magnet"><geom size=".01"/></body>
            <body name="key" pos=".04 0 0"><joint name="slide" type="slide" axis="1 0 0"/>
              <geom size=".01" mass=".1"/></body>
            <body pos="0 0 1"><joint name="fold" range="0 1"/><geom size=".01"/></body>
          </worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(
        m,
        d,
        [
            dict(name="switch", type="SpringReturnButton", bind=dict(joint="fold")),
            dict(
                name="arm",
                type="Reacher",
                params=dict(ferrous=["key"]),
                bind=dict(
                    trigger="fold",
                    jaw_a="fold",
                    jaw_b="fold",
                    fold="fold",
                    sleeve="fold",
                    fold_lock="switch.pressed",
                    magnet_touch=[["magnet", "key"]],
                ),
            ),
        ],
    )
    arm = w.behaviors["arm"]
    assert arm._ready is not None
    for _ in range(80):
        mujoco.mj_step(m, d)
        advance(w, 1, home)
    assert not any(d.tree_awake) and not arm.s["magnet_on"]
    d.joint("fold").qpos[0] = 0.98
    advance(w, 1, home)
    assert arm.s["locked"]
    d.joint("slide").qpos[0] = -0.0205
    mujoco.mj_step(m, d)
    advance(w, 1, home)
    assert arm.s["magnet_item"] == "key"
    d.joint("slide").qpos[0] = 0.0
    mujoco.mj_step(m, d)
    advance(w, 1, home)
    assert not arm.s["magnet_on"]


@pytest.mark.parametrize("home", [False, True])
def test_meter_tracks_motion_between_control_samples_and_after_restore(home):
    w = build(
        dict(
            name="oxygen",
            type="OxygenConcentrator",
            bind=dict(switch="a.pressed", knob="dial", ball="load", lift="load"),
            params=dict(slow=5, heat_node=None),
        )
    )
    meter = w.behaviors["oxygen"]
    advance(w, 1, home)
    w.data.joint("a").qpos[0] = 0.99
    w.data.joint("dial").qpos[0] = 0.9
    w.data.joint("load").qpos[0] = 0.004
    advance(w, 3, home)
    assert not meter.s["running"] and meter.s["ball_mm"] == 4.0
    saved = w.capture_state()
    for _ in range(2):
        advance(w, 1, home)
        assert meter.s["running"] and meter.s["flow_lpm"] > 0
        assert w.data.joint("load").qfrc_applied[0] > 0
        w.restore_state(saved)


@pytest.mark.parametrize("home", [False, True])
def test_suction_seal_keeps_leaking_at_fixed_pose(home):
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001"/><worldbody>
          <body name="cup"><joint name="lever" type="slide" range="0 2"/><geom size=".01"/></body>
        </worldbody><actuator><motor name="hold" joint="lever"/></actuator></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    params = dict(surface_specs={"wall": dict(half=[1.0, 1.0], kind="tile")}, kinds={"tile": [1.0, 0.5]})
    w = World(
        m,
        d,
        [
            dict(
                name="seal",
                type="SuctionCup",
                params=params,
                bind=dict(lever="lever", cup="face", surfaces={"wall": "world"}, suction="hold"),
            )
        ],
        frames={"face": dict(body="cup", quat=[0.0, 1.0, 0.0, 0.0])},
    )
    cup = w.behaviors["seal"]
    d.qpos[0] = 1.9
    advance(w, 3, home)
    assert not cup._ready()
    d.qpos[0] = 0.0
    advance(w, 1, home)
    start = d.ctrl[0]
    advance(w, 3, home)
    assert 0.0 < d.ctrl[0] < start
    d.xpos[m.body("cup").id, 2] += 0.1
    advance(w, 1, home)
    assert d.ctrl[0] == 0.0 and cup.s["fail_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_two_switches_and_plate_follow_live_ports_in_order(home):
    w = build(
        dict(name="lamp", type=Lamp.__name__, bind={"switch": ["a.pressed", "b.pressed"]}),
        dict(name="plate", type=CircuitIndicator.__name__, bind={"live": "lamp.lit"}),
    )
    lamp = w.behaviors["lamp"]
    with patch.object(Lamp, "step", wraps=lamp.step) as run:
        advance(w, 100, home)
        assert run.call_count == 1
        saved = w.capture_state()
        for key, lit in [("a", True), ("b", False)]:
            w.data.joint(key).qpos[0] = 0.99
            advance(w, 10, home)
            assert lamp.s["lit"] is lit
            assert w.visual_state["emission:plate.led"][0] == float(lit)
        assert run.call_count == 3
        w.restore_state(saved)
        advance(w, 10, home)
        assert not lamp.s["lit"]
        assert run.call_count == 4


def test_only_paired_receivers_consume_pulse():
    w = room()
    tv = w.behaviors["tv"]
    advance(w, 10)
    with patch.object(Television, "step", autospec=True, side_effect=Television.step) as invoke:
        w.fields["signal"].emit("unrelated", "power")
        advance(w, 3)
        invoke.assert_not_called()
        w.fields["signal"].emit("tv", "power")
        advance(w)
        assert tv.s["on"]
        advance(w)
        assert not tv.s["on"]
        advance(w, 5)
        assert tv.s["command_count"] == 1


def test_fridge_sleep_does_not_delay_alarm_or_light():
    w = build(
        dict(
            name="f",
            type=FridgeFreezer.__name__,
            bind=dict(doors=["door"], drawers=["drawer"]),
            params={"alarm_s": 0.123},
        )
    )
    fridge = w.behaviors["f"]
    with patch.object(FridgeFreezer, "step", wraps=fridge.step) as run:
        advance(w, 200)
        assert run.call_count == 1
        w.data.joint("door").qpos[0] = 0.2
        advance(w)
        assert fridge.s["light"]
        advance(w, 121)
        assert not fridge.s["alarm"]
        advance(w)
        assert fridge.s["alarm"] and fridge.s["display"] == "DOOR"
        assert fridge.s["fridge_c"] == pytest.approx(22 - 18 * (1 - 0.001 / 900) ** 123)
        assert run.call_count == 4
        advance(w, 105)
        assert len(w.fields["sound"].events()) == 1
        w.data.joint("door").qpos[0] = 0
        advance(w)
        assert not fridge.s["alarm"] and not fridge.s["light"]


def test_intercom_uses_command_time_and_independent_deadlines():
    w = build(
        dict(
            name="phone",
            type=Intercom.__name__,
            bind=dict(talk="a.press_count", unlock="b.press_count", monitor="a.press_count"),
            params=dict(ring_s=0.15, unlock_s=0.05),
        )
    )
    advance(w, 210)
    w.command("phone", "ring")
    s = w.behaviors["phone"].s
    assert s["_ring_until"] == pytest.approx(0.36)
    w.data.joint("b").qpos[0] = 0.99
    advance(w)
    assert s["unlocked"] and s["ringing"]
    advance(w, 51)
    assert not s["unlocked"] and s["ringing"]
    advance(w, 100)
    assert not s["ringing"]


def test_cavity_senses_uncommanded_load_and_running_turntable():
    w = build(
        dict(
            name="mw",
            type=MicrowaveOven.__name__,
            bind=dict(
                door_open="a.pressed",
                start="b.pressed",
                stop="a.pressed",
                dial="dial",
                cavity="oven",
                items=["load"],
                turntable="motor",
            ),
            params=dict(metal=["load"]),
        )
    )
    mw = w.behaviors["mw"]
    with patch.object(MicrowaveOven, "step", wraps=mw.step) as run:
        advance(w, 100)
        assert run.call_count == 1 and mw.s["metal_inside"]
        w.data.body("load").xpos[0] = 1.0
        advance(w)
        assert not mw.s["metal_inside"]
        w.data.joint("dial").qpos[0] = 0.2
        w.data.joint("b").qpos[0] = 0.99
        advance(w)
        assert mw.s["running"]
        before = mw.s["seconds_remaining"]
        advance(w, 5)
        assert mw.s["seconds_remaining"] == pytest.approx(before - 0.005)
        w.data.body("load").xpos[0] = 0.0
        advance(w)
        assert mw.s["metal_fault"] and not mw.s["running"]
        assert w.data.qfrc_applied[-1] == 0.0


def test_loaded_dishwasher_stops_on_time_and_door_opens_immediately():
    w = build(
        dict(
            name="wash",
            type=Dishwasher.__name__,
            bind=dict(door="door", power="a.pressed", start="b.pressed", tub="oven", items=["load"]),
            params={"program_s": 0.1},
        )
    )
    s = w.behaviors["wash"].s
    advance(w)
    w.data.joint("a").qpos[0] = w.data.joint("b").qpos[0] = 0.99
    advance(w, 10)
    assert s["state"] == "running"
    w.data.joint("door").qpos[0] = 0.2
    w.data.joint("b").qpos[0] = 0.0
    advance(w)
    assert s["state"] == "paused"
    w.data.joint("door").qpos[0] = 0.0
    w.data.joint("b").qpos[0] = 0.99
    advance(w, 90)
    assert s["state"] == "done" and s["clean"] == ["load"]


def test_rail_reapplies_damping_when_another_writer_resets_it():
    w = build(dict(name="rail", type=S04RailDamper.__name__, bind=dict(joint="door", on="a.pressed", damping="door")))
    advance(w)
    old = w.model.dof_damping[2]
    w.model.dof_damping[2] = 0
    advance(w)
    assert old > 0 and w.model.dof_damping[2] == old


def test_scale_responds_to_tare_after_idle():
    w = build(dict(name="scale", type=DialScale.__name__, bind=dict(pointer="load", dial="dial")))
    w.data.joint("load").qpos[0] = 0.3
    advance(w, 100)
    s = w.behaviors["scale"].s
    assert s["grams"] > 0
    w.data.joint("dial").qpos[0] = 0.3
    advance(w, 10)
    assert s["grams"] == 0 and s["tared"]


def test_pose_watch_catches_same_tick_edits_and_keeps_array_alive():
    data = np.zeros(16)
    track = watch_poses([data[:3], data[4:13]])
    assert track() and not track()
    data[5] = -0.0
    assert track() and not track()
    data[4] = np.nextafter(0.0, 1.0)
    assert track()
    data[3] = 1.0
    assert not track()


def test_oven_keeps_heating_in_stationary_home():
    w = build(dict(name="oven", type="BuiltinOven", bind=dict(func="dial", temp="load", door="door", cavity="oven")))
    oven = w.behaviors["oven"]
    assert oven._ready and behaviors._resolve_trees(w, oven) is None
    w.data.joint("dial").qpos[0] = np.pi
    advance(w, 1, True)
    before = oven.s["cavity_c"]
    advance(w, 50, True)
    assert oven.s["heating"] and oven.s["cavity_c"] > before
    w.data.joint("door").qpos[0] = 0.3
    advance(w, 1, True)
    assert not oven.s["heating"]


def test_hob_command_and_pan_can_independently_wake_it():
    w = build(
        dict(
            name="hob",
            type="InductionHob",
            bind=dict(zones=["oven"] * 4, pans=["load"]),
            params=dict(magnetic=["load"]),
        )
    )
    s = w.behaviors["hob"].s
    advance(w, 10)
    w.command("hob", "set", zone=1, level=8)
    advance(w)
    assert s["active"][1]
    w.data.body("load").xpos[0] = 1
    advance(w)
    assert s["no_pan"][1]
    w.command("hob", "off")
    advance(w)
    assert not any(s["no_pan"]) and not any(s["active"])


def test_detent_velocity_alone_wakes_sensor():
    w = build(dict(name="detent", type="DetentIndex", bind=dict(joint="dial", vel="dial")))
    advance(w, 20)
    s = w.behaviors["detent"].s
    assert s["seated"]
    w.data.joint("dial").qvel[0] = 1.0
    advance(w)
    assert not s["seated"] and s["clicks"] == 0


def test_frame_read_returns_fresh_arrays_and_observes_same_tick_edit():
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="table"><geom size=".1"/></body></worldbody></mujoco>'
    )
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    world = World(m, d, [], frames={"rim": {"body": "table", "pos": [1.0, 0.0, 0.0]}})
    read, body = world._frame("rim", "test")
    p, r = read()
    p[:] = r[:] = 123
    p, r = read()
    np.testing.assert_array_equal(p, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(r, np.eye(3))
    d.xpos[body, 1] = 2.0
    d.xmat[body] = [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    p, r = read()
    np.testing.assert_array_equal(p, [0.0, 3.0, 0.0])
    np.testing.assert_array_equal(r, d.xmat[body].reshape(3, 3))


def test_mass_sync_detects_equal_volume_replacement():
    from robocare.behaviors.fields import LiquidField

    field = LiquidField({"density": {"light": 500.0, "heavy": 1000.0}}, None)
    liquid = dict(V=0.25, mix={"light": 0.25})
    field.s["c"]["cup"] = liquid
    field._mb["body"] = dict(names=["cup"], key=((0.25, 0.125),))
    with patch.object(field, "_mass_apply") as apply:
        field.sync_mass(wake=False)
        apply.assert_not_called()
        liquid["mix"] = {"heavy": 0.25}
        field.sync_mass(wake=False)
        apply.assert_called_once_with("body")


@pytest.mark.parametrize("home", [False, True])
def test_stationary_pin_and_key_wake_on_adjustment(home):
    w = build(
        dict(name="pin", type="PinLatch", bind=dict(slide="drawer", pin="load")),
        dict(
            name="lock",
            type="KeyCylinder",
            bind=dict(cyl="motor", limit="motor", keyway="oven", keys={"test": "dial"}, door="door"),
            params=dict(right="test"),
        ),
    )
    pin, lock = (w.behaviors[name] for name in ("pin", "lock"))
    assert pin._ready is not None and lock._ready is not None
    advance(w, 16, home)
    assert not lock.s["inserted"]
    assert pin.s["pin_engaged"]
    w.data.joint("drawer").qpos[0] = pin.p["pitch"]
    w.data.body("dial").xpos[2] = lock.p["depth"]
    advance(w, 4, home)
    assert pin.s["height_idx"] == 1 and pin.s["adjust_count"] == 1
    assert lock.s["inserted"]
    w.data.joint("load").qpos[0] = 1.0
    w.data.body("dial").xpos[2] = 0.0
    advance(w, 4, home)
    assert not lock.s["inserted"]
    assert not pin.s["pin_engaged"]


@pytest.mark.parametrize("home", [False, True])
def test_idle_telephone_keeps_ringing_deadline_and_remote_hangup(home):
    w = build(dict(name="phone", type="Telephone", bind=dict(hook="door", keys={"d1": "dial"})))
    phone = w.behaviors["phone"]
    assert phone._ready is not None
    w.data.joint("door").qpos[0] = phone.h1
    advance(w, 32, home)
    assert not phone.s["off_hook"]
    assert w.command("phone", "incoming", caller="Alice", ring_s=0.01)["ok"]
    advance(w, 4, home)
    assert phone.s["ringing"]
    advance(w, 8, home)
    assert not phone.s["ringing"] and phone.s["missed_calls"] == 1
    advance(w, 20, home)
    assert w.command("phone", "incoming", caller="Bob")["ok"]
    advance(w, 4, home)
    incoming = phone.s["_lcd"]
    assert w.command("phone", "remote_hangup")["ok"]
    advance(w, 4, home)
    assert phone.s["missed_calls"] == 2 and phone.s["_lcd"] != incoming


@pytest.mark.parametrize("home", [False, True])
def test_dormant_thermometer_tracks_targets_and_finishes_timers(home):
    w = build(
        dict(
            name="meter",
            type="AimThermometer",
            every_s=0.001,
            bind=dict(trigger="load", probe="door", targets={"person": "dial"}),
            params=dict(values={"person": 37.0}, measure_s=0.003, hold_s=0.003, lcd_images=False),
        )
    )
    meter = w.behaviors["meter"]
    advance(w, 3, home)
    assert not meter.s["aim_ok"]
    w.data.body("dial").xpos[2] = 0.02
    w.data.body("dial").xmat[:] = np.diag([1.0, -1.0, -1.0]).ravel()
    advance(w, 1, home)
    assert meter.s["aim_ok"]
    w.data.joint("load").qpos[0] = 0.8
    advance(w, 1, home)
    assert meter.s["measuring"]
    advance(w, 5, home)
    assert meter.s["reading_count"] == 1 and meter.s["on"]
    advance(w, 4, home)
    assert not meter.s["on"]
    assert meter.s["pull_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_thermometer_notices_occlusion_with_stationary_target(home):
    distance = [-1.0]
    hits = []
    original = World._reader

    def sample():
        hits.append(distance[0])
        return distance[0]

    def reader(world, kind, target, who):
        if kind == "mesh_ray_distance":
            return sample, {}
        return original(world, kind, target, who)

    with patch.object(World, "_reader", reader):
        w = build(
            dict(
                name="meter",
                type="AimThermometer",
                every_s=0.001,
                bind=dict(
                    trigger="load", probe="door", targets={"person": "dial"}, covers={"person": ["dial", "drawer"]}
                ),
                params=dict(values={"person": 37.0}, lcd_images=False),
            )
        )
    meter = w.behaviors["meter"]
    advance(w, 3, home)
    assert not hits and not meter.s["aim_ok"]
    dial = w.data.body("dial")
    dial.xpos[2] = 0.02
    dial.xmat[:] = np.diag([1.0, -1.0, -1.0]).ravel()
    advance(w, 1, home)
    assert meter.s["aim_ok"]
    distance[0] = 0.001
    advance(w, 2, home)
    assert not meter.s["aim_ok"]
    distance[0] = -1.0
    advance(w, 1, home)
    assert meter.s["aim_ok"] and hits == [-1.0, 0.001, 0.001, -1.0]
    dial.xpos[2] = 1.0
    advance(w, 3, home)
    assert not meter.s["aim_ok"] and len(hits) == 4


@pytest.mark.parametrize("home", [False, True])
@pytest.mark.parametrize("selftest", [0.0, 0.002])
def test_pressure_monitor_observes_the_arm_until_measurement_finishes(home, selftest):
    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001"/><worldbody>
          <body name="plug"><freejoint/><geom size=".01"/></body>
          <body name="cuff" quat="1 0 1 0">
            <joint name="angle" type="slide" range="0 1"/>
            <joint name="start" type="slide" range="0 1" axis="1 0 0"/>
            <joint name="mem" type="slide" range="0 1" axis="0 1 0"/>
            <geom size=".01" contype="0" conaffinity="0"/>
          </body>
          <body name="arm" quat="1 0 1 0"/>
        </worldbody><equality><weld name="link" body1="plug"/></equality></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    w = World(
        m,
        d,
        [
            dict(
                name="bp",
                type="BPMonitor",
                every_s=0.001,
                params=dict(images=False, selftest_s=selftest, e2_s=0.003),
                bind=dict(
                    start="start",
                    mem="mem",
                    cuff_open="angle",
                    cuff="cuff",
                    arms={"patient": "arm"},
                    plug="plug",
                    socket="world",
                    plug_force="link",
                    plug_capture="link",
                    plug_weld="link",
                ),
            )
        ],
    )
    monitor = w.behaviors["bp"]
    angle = d.joint("angle").qpos
    angle[0] = np.deg2rad(4.996)
    advance(w, 1, home)
    assert not monitor.s["cuff_on_arm"]
    angle[0] = np.deg2rad(4.994)
    advance(w, 1, home)
    assert monitor.s["who"] == "patient"
    angle[0] = 0.4
    d.joint("start").qpos[0] = 1.0
    advance(w, 3, home)
    assert monitor.s["phase"] == "inflate"
    saved = w.capture_state()
    advance(w, 4, home)
    assert monitor.s["error"] == "E2"
    w.restore_state(saved)
    d.body("arm").xpos[1] += 0.1
    advance(w, 4, home)
    assert monitor.s["error"] == "E3"


def test_pressure_monitor_switches_ports_on_both_plug_edges():
    from robocare.behaviors.library.vital_signs import BPMonitor

    monitor = object.__new__(BPMonitor)
    monitor.s = {"plugged": True}
    select = monitor._sample_ports([(k, None) for k in ("socket", "plug", "plug_force", "arms", "t")])
    for attached, key in ((True, "plug_force"), (False, "plug"), (True, "plug_force")):
        monitor.s = dict(plugged=attached)
        assert [role for role, _ in select()] == ["socket", key, "arms", "t"]


@pytest.mark.parametrize("home", [False, True])
def test_appliance_preserves_repeating_sound_and_stop_edges(home):
    w = build(
        dict(
            name="fan",
            type="OnOffAppliance",
            every_s=0.001,
            bind=dict(button="a.press_count"),
            params=dict(sound_running="hum", sound_period_s=0.003, sound_on="start"),
        )
    )
    fan = w.behaviors["fan"]
    advance(w, 5, home)
    assert not fan.s["running"]
    w.data.joint("a").qpos[0] = 0.95
    advance(w, 1, home)
    assert fan.s["running"]
    before = fan.s["_next"]
    advance(w, 3, home)
    assert fan.s["_next"] == pytest.approx(before + 0.003)
    w.data.joint("a").qpos[0] = 0.0
    advance(w, 1, home)
    w.data.joint("a").qpos[0] = 0.95
    advance(w, 1, home)
    assert not fan.s["running"]
    assert fan.s["_next"] == -1.0


def test_cover_query_only_for_valid_thermometer_geometry():
    w = build(
        dict(
            name="meter",
            type="AimThermometer",
            bind=dict(trigger="load", probe="door", targets={"person": "dial"}),
            params=dict(values={"person": 37.0}, lcd_images=False),
        )
    )
    meter = w.behaviors["meter"]
    target = np.array([2.0, 0.0, 0.03])
    inp = dict(
        probe=(np.zeros(3), np.eye(3)),
        targets={"person": (target, np.diag([1.0, -1.0, -1.0]))},
        covers={"person": 0.001},
    )
    assert not meter._needs_cover(inp)
    target[0] = 0.0
    assert meter._needs_cover(inp)
    assert meter._aim(inp)[2] == "covered"


@pytest.mark.parametrize("home", [False, True])
def test_pail_timer_and_linkage_survive_stationary_pedal(home):
    from benchmark.objects.nursery.diaper_pail import S06DiaperPail

    w = build(dict(name="pail", type=S06DiaperPail.__name__, bind=dict(lid="door", pedal="dial", bin="oven")))
    pail = w.behaviors["pail"]
    advance(w, 32, home)
    assert not pail._ready()
    w.data.joint("door").qpos[0] = 1.8
    w.data.joint("dial").qpos[0] = np.deg2rad(25)
    advance(w, 37 * 8, home)
    assert pail.s["linked"] and pail.s["open_s"] == pytest.approx(0.296)
    advance(w, 8, home)
    assert not pail.s["linked"] and pail.s["open_s"] == pytest.approx(0.304)
    w.data.joint("door").qpos[0] = w.data.joint("dial").qpos[0] = 0.0
    advance(w, 16, home)
    assert pail.s["linked"] and pail.s["open_s"] == 0 and not pail._ready()


@pytest.mark.parametrize("home", [False, True])
def test_idle_display_command_and_refresh_deadline(home):
    w = build(
        dict(name="meter", type="Display", params=dict(measure_s=0.09)),
        dict(name="clock", type="Display", params=dict(period_s=0.19)),
    )
    meter, clock = w.behaviors["meter"], w.behaviors["clock"]
    advance(w, 150, home)
    assert not meter._ready() and not clock._ready()
    for name in ("meter", "clock"):
        assert w.command(name, "set", value=12.0)["ok"]
    assert w.command("meter", "measure")["ok"]
    advance(w, 50, home)
    assert meter.s["measuring"] and meter.s["text"] == "---" and clock.s["value"] == 0.0
    advance(w, 50, home)
    assert meter.s["reading_count"] == 1 and meter.s["last_reading_time"] == pytest.approx(0.25)
    assert meter.s["value"] == clock.s["value"] == 12.0
    advance(w, 100, home)
    assert meter.s["reading_count"] == 1 and not meter._ready() and not clock._ready()


@pytest.mark.parametrize("home", [False, True])
def test_dry_devices_wake_on_commands_and_field_transfers(home):
    from robocare.behaviors.library.entry_and_porch import UmbrellaState
    from robocare.behaviors.library.jar_and_egg_tools import BrewValve

    w = build(
        dict(name="umbrella", type=UmbrellaState.__name__, bind=dict(runner="door", rib="dial")),
        dict(name="top", type="LiquidContainer", bind=dict(opening="oven")),
        dict(name="bottom", type="LiquidContainer", bind=dict(opening="oven")),
        dict(
            name="tap",
            type=BrewValve.__name__,
            bind=dict(valve="drawer", outlet="oven"),
            params=dict(source="top", sink="bottom"),
        ),
    )
    umbrella, tap = w.behaviors["umbrella"], w.behaviors["tap"]
    advance(w, 30, home)
    assert not umbrella._ready() and not tap._ready()
    amount = w.command("umbrella", "soak")["water_l"]
    w.fields["liquid"].add("top", 0.05, 80.0)
    advance(w, 20, home)
    assert 0.0 < umbrella.s["water_l"] < amount
    assert tap.s["upper_ml"] == pytest.approx(50.0)
    w.data.joint("drawer").qpos[0] = 0.003
    advance(w, 20, home)
    assert tap.s["flowing"] and tap.s["lower_ml"] > 0
    w.command("umbrella", "dry")
    advance(w, 10, home)
    assert not umbrella._ready()


def test_quiet_liquid_pass_preserves_boiling_tilt_and_same_tick_transfer():
    from robocare import acceleration
    from robocare.behaviors.fields import HeatField, LiquidField

    def run():
        liquid = LiquidField({}, None)
        liquid.heat = HeatField({}, None)
        for name in ("source", "target"):
            liquid.add_container(name, 1.0, 0.05, 0.14, volume_l=0.25)
            liquid.set_pose(name, [0.0, 0.0, 0.4], [0.0, 0.0, 1.0])
        liquid.heat.s["boiled"]["target"] = 240.0
        liquid._advance_containers(0.01, 0.1)
        liquid._advance_containers(0.01, 0.1)
        events = []

        def catch(pos, liters, temp_c, source):
            events.append((source, liters))
            liquid.add("target", liters, temp_c)

        liquid.stream = catch
        liquid.set_pose("source", [0.0, 0.0, 0.5], [1.0, 0.0, 0.0])
        liquid._advance_containers(0.01, 0.1)
        liquid.set_closed("source", True)
        liquid._advance_containers(0.01, 0.1)
        assert events and not liquid.s["c"]["source"]["pouring"]
        assert liquid.heat.s["boiled"]["target"] == 0.0
        return events, liquid.s, liquid.heat.s

    active = run()
    with acceleration.fast_devices(False):
        assert active == run()


def test_offset_cavities_preserve_inertia_and_principal_axes():
    from robocare import acceleration

    m = mujoco.MjModel.from_xml_string("""
        <mujoco><option timestep=".001"/>
          <worldbody><body name="pair"><freejoint/><geom type="box" size=".08 .04 .03" mass=".2"/></body></worldbody>
        </mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    rows = [
        dict(name=n, type="LiquidContainer", params=dict(volume_l=v), bind=dict(opening=n))
        for n, v in (("a", 0.22), ("b", 0.15))
    ]
    w = World(
        m,
        d,
        rows,
        frames={
            "a": dict(body="pair", pos=[0.06, 0.01, 0.03]),
            "b": dict(body="pair", pos=[-0.04, 0.03, 0.05], quat=[0.8, 0.0, 0.6, 0.0]),
        },
    )
    field = w.fields["liquid"]
    arrays = m.body_mass, m.body_ipos, m.body_iquat, m.body_inertia
    for n in ("a", "b", "a"):
        field.remove(n, 0.04)
        field.sync_mass(wake=False)
        actual = [x.tobytes() for x in arrays]
        with acceleration.fast_devices(False):
            field.sync_mass(force=True, wake=False)
        assert actual == [x.tobytes() for x in arrays]


def test_stock_vessel_keeps_pose_across_reads_and_refreshes_on_motion():
    import numpy as np

    from robocare import acceleration

    pytest.importorskip("robocare.physics._accelerated")
    with acceleration.fast_devices(True):
        m = mujoco.MjModel.from_xml_string("""
            <mujoco><option timestep=".001"/>
              <worldbody><body name="cup"><freejoint/><geom size=".05" mass=".2"/></body></worldbody>
            </mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        row = dict(name="cup", type="LiquidContainer", params=dict(volume_l=0.1), bind=dict(opening="rim"))
        w = World(m, d, [row], frames={"rim": dict(body="cup", pos=[0.01, 0.0, 0.03])})
        cup = w.behaviors["cup"]
        read = dict(cup._readers)["opening"]
        for _ in range(20):
            w.step()
        old, _ = cup._inp["opening"]
        expected = old.copy()
        read()[0][0] = -42.0
        assert np.array_equal(read()[0], expected)
        d.qpos[0] += 0.2
        mujoco.mj_forward(m, d)
        for _ in range(10):
            w.step()
        assert np.array_equal(old, expected)
        assert np.array_equal(cup._inp["opening"][0], read()[0])
        assert cup._inp["opening"][0][0] == pytest.approx(0.21)
