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
from roboaide.behaviors.core import World
from roboaide.behaviors.devices import Lamp, Television
from roboaide.behaviors.events import watch_poses
from roboaide.behaviors.library.kitchen_aids import DialScale
from tests.test_receiver_demand import room


def build(*rows):
    template = '<body name="{0}"><joint name="{0}" type="slide" range="0 1"/><geom size=".01"/></body>'
    names = ('a', 'b', 'door', 'drawer', 'dial', 'load', 'motor')
    bodies = ''.join(template.format(n) for n in names)
    m = mujoco.MjModel.from_xml_string('<mujoco><option timestep=".001"/><worldbody>' + bodies + '</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    buttons = [dict(name=k, type="SpringReturnButton", bind=dict(joint=k)) for k in ('a', 'b')]
    return World(m, d, buttons + list(rows), frames={'oven': {'body': 'world'}})


def advance(w, n=1, home=False):
    for _ in range(n):
        w.data.time += w.dt
        if home:
            behaviors.step({'room': w})
        else:
            w.step()


@pytest.mark.parametrize("home", [False, True])
def test_idle_scalar_inputs_detect_device_edits_without_motion(home):
    w = build(dict(name="catch", type="Latch", bind={"door": "door"}))
    button, latch = w.behaviors["a"], w.behaviors["catch"]
    w.data.joint("a").qpos[0] = .3
    advance(w, 5, home)
    button.rest = .1
    latch.s["open_frac"] = .8
    advance(w, 1, home)
    assert button.s["travel_frac"] == (.3 - .1) / .9
    assert latch.s["open_frac"] == 0.
    advance(w, 3, home)
    button.p.update(press_frac=.1, release_frac=.05)
    latch.p = dict(latch.p, open_tol=-.1)
    advance(w, 1, home)
    assert button.s["pressed"] and button.s["last_press_time"] == w.data.time
    assert latch.s["open"] and latch.s["open_count"] == 1
    advance(w, 10, home)
    assert button.s["held_s"] == pytest.approx(10 * w.dt)


@pytest.mark.parametrize("home", [False, True])
def test_stationary_cap_observes_replaced_state_and_new_threshold(home):
    w = build(dict(name="cap", type="SealedCap", bind=dict(turn="dial", friction="dial", damping="dial")))
    cap = w.behaviors["cap"]
    w.data.joint("dial").qpos[0] = .15
    advance(w, 5, home)
    assert cap.s["tight_now"]
    angle = cap.s["turn_deg"]
    cap.s.update(turn_deg=-1.)
    advance(w, 5, home)
    assert cap.s["turn_deg"] == angle
    cap.p["loosen"] = .1
    advance(w, 1, home)
    assert cap.s["loosen_count"] == 1
    assert cap.s["pop_time"] == round(w.data.time, 3)
    advance(w, 4, home)
    cap.s = dict(cap.s, turn_deg=-1.)
    advance(w, 1, home)
    assert cap.s["turn_deg"] == angle and cap.s["loosen_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_idle_button_keeps_signed_input_and_custom_clock(home):
    w = build()
    button = w.behaviors["a"]
    button._readers[1] = ("t", lambda: w.data.time + .25)
    advance(w, 4, home)
    w.data.joint("a").qpos[0] = -0.
    advance(w, 3, home)
    assert np.signbit(button._inp["joint"])
    assert button._inp["t"] == w.data.time + .25


@pytest.mark.parametrize("home", [False, True])
def test_meter_samples_hand_pose_and_reasserts_zero_force(home):
    w = build(dict(name="gauge", type="GripDyno", bind=dict(
        pointer="a", peak="b", squeeze="load", span="dial", release="drawer",
        grip="oven", hands={"user": "door"}, force="load")))
    meter = w.behaviors["gauge"]
    i = int(w.model.jnt_dofadr[w.model.joint("load").id])
    advance(w, 3, home)
    assert not meter._ready()
    for force in (5., -0.):
        w.data.qfrc_applied[i] = force
        advance(w, 1, home)
        assert w.data.qfrc_applied[i] == 0. and not np.signbit(w.data.qfrc_applied[i])
    pos = w.data.xpos[w.model.body("door").id]
    pos[0] = 1.
    advance(w, 3, home)
    assert not w.command("gauge", "squeeze")["ok"]
    pos[0] = 0.
    advance(w, 3, home)
    assert w.command("gauge", "squeeze")["ok"]
    assert meter.s["_sq"][0] == w.data.time
    advance(w, 2, home)
    assert w.data.qfrc_applied[i] > 0.


@pytest.mark.parametrize("home", [False, True])
def test_cutter_wakes_on_contact_free_device_edge(home):
    w = build(dict(name="cutter", type="PressCutter", bind=dict(
        blade="drawer", seat="oven", items={"egg": "load"}, done={"egg": "a.pressed"})))
    cutter = w.behaviors["cutter"]
    advance(w, 3, home)
    assert not cutter._ready()
    w.data.joint("a").qpos[0] = .99
    advance(w, 1, home)
    assert cutter.s["cut_log"] == [[round(w.data.time, 3), "egg"]]
    advance(w, 3, home)
    assert cutter.s["cut_count"] == 1


@pytest.mark.parametrize("home", [False, True])
def test_seated_lid_observes_both_frames_and_thresholds(home):
    w = build(dict(name="lid", type="SeatedLid", every_s=.001, bind=dict(lid="load", seat="door")))
    lid = w.behaviors["lid"]
    advance(w, 3, home)
    assert lid.s["seated"] and not lid._ready()
    w.data.body("load").xpos[0] = .025
    advance(w, 3, home)
    assert not lid.s["seated"] and lid.s["remove_count"] == 1
    w.data.body("door").xpos[0] = .015
    advance(w, 1, home)
    assert not lid.s["seated"] and lid.s["distance"] == pytest.approx(.01)
    lid.p["tol"] = .012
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
    w = World(m, d, [dict(name="egg", type="BondBreak", bind=dict(trigger="trigger", welds=["bond"]),
                          params=dict(trigger_below=.1))])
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
    w = World(m, d, [
        dict(name="switch", type="SpringReturnButton", bind=dict(joint="fold")),
        dict(name="arm", type="Reacher", params=dict(ferrous=["key"]),
             bind=dict(trigger="fold", jaw_a="fold", jaw_b="fold", fold="fold", sleeve="fold",
                       fold_lock="switch.pressed", magnet_touch=[["magnet", "key"]]))])
    arm = w.behaviors["arm"]
    assert arm._ready is not None
    for _ in range(80):
        mujoco.mj_step(m, d)
        advance(w, 1, home)
    assert not any(d.tree_awake) and not arm.s["magnet_on"]
    d.joint("fold").qpos[0] = .98
    advance(w, 1, home)
    assert arm.s["locked"]
    d.joint("slide").qpos[0] = -.0205
    mujoco.mj_step(m, d)
    advance(w, 1, home)
    assert arm.s["magnet_item"] == "key"
    d.joint("slide").qpos[0] = 0.
    mujoco.mj_step(m, d)
    advance(w, 1, home)
    assert not arm.s["magnet_on"]


@pytest.mark.parametrize("home", [False, True])
def test_meter_tracks_motion_between_control_samples_and_after_restore(home):
    w = build(dict(name="oxygen", type="OxygenConcentrator",
                   bind=dict(switch="a.pressed", knob="dial", ball="load", lift="load"),
                   params=dict(slow=5, heat_node=None)))
    meter = w.behaviors["oxygen"]
    advance(w, 1, home)
    w.data.joint("a").qpos[0] = .99
    w.data.joint("dial").qpos[0] = .9
    w.data.joint("load").qpos[0] = .004
    advance(w, 3, home)
    assert not meter.s["running"] and meter.s["ball_mm"] == 4.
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
    params = dict(surface_specs={"wall": dict(half=[1., 1.], kind="tile")}, kinds={"tile": [1., .5]})
    w = World(m, d, [dict(name="seal", type="SuctionCup", params=params, bind=dict(
        lever="lever", cup="face", surfaces={"wall": "world"}, suction="hold"))],
        frames={"face": dict(body="cup", quat=[0., 1., 0., 0.])})
    cup = w.behaviors["seal"]
    d.qpos[0] = 1.9
    advance(w, 3, home)
    assert not cup._ready()
    d.qpos[0] = 0.
    advance(w, 1, home)
    start = d.ctrl[0]
    advance(w, 3, home)
    assert 0. < d.ctrl[0] < start
    d.xpos[m.body("cup").id, 2] += .1
    advance(w, 1, home)
    assert d.ctrl[0] == 0. and cup.s["fail_count"] == 1


@pytest.mark.parametrize('home', [False, True])
def test_two_switches_and_plate_follow_live_ports_in_order(home):
    w = build(dict(name='lamp', type=Lamp.__name__, bind={'switch': ['a.pressed', 'b.pressed']}),
              dict(name='plate', type=CircuitIndicator.__name__, bind={'live': 'lamp.lit'}))
    lamp = w.behaviors['lamp']
    with patch.object(Lamp, 'step', wraps=lamp.step) as run:
        advance(w, 100, home)
        assert run.call_count == 1
        saved = w.capture_state()
        for key, lit in [('a', True), ('b', False)]:
            w.data.joint(key).qpos[0] = .99
            advance(w, 10, home)
            assert lamp.s['lit'] is lit
            assert w.visual_state['emission:plate.led'][0] == float(lit)
        assert run.call_count == 3
        w.restore_state(saved)
        advance(w, 10, home)
        assert not lamp.s['lit']
        assert run.call_count == 4


def test_only_paired_receivers_consume_pulse():
    w = room()
    tv = w.behaviors['tv']
    advance(w, 10)
    with patch.object(Television, 'step', autospec=True, side_effect=Television.step) as invoke:
        w.fields['signal'].emit('unrelated', 'power')
        advance(w, 3)
        invoke.assert_not_called()
        w.fields['signal'].emit('tv', 'power')
        advance(w)
        assert tv.s['on']
        advance(w)
        assert not tv.s['on']
        advance(w, 5)
        assert tv.s['command_count'] == 1


def test_fridge_sleep_does_not_delay_alarm_or_light():
    w = build(dict(name='f', type=FridgeFreezer.__name__, bind=dict(doors=['door'], drawers=['drawer']),
                   params={'alarm_s': .123}))
    fridge = w.behaviors['f']
    with patch.object(FridgeFreezer, 'step', wraps=fridge.step) as run:
        advance(w, 200)
        assert run.call_count == 1
        w.data.joint('door').qpos[0] = .2
        advance(w)
        assert fridge.s['light']
        advance(w, 121)
        assert not fridge.s['alarm']
        advance(w)
        assert fridge.s['alarm'] and fridge.s['display'] == 'DOOR'
        assert fridge.s['fridge_c'] == pytest.approx(22 - 18 * (1 - .001/900)**123)
        assert run.call_count == 4
        advance(w, 105)
        assert len(w.fields['sound'].events()) == 1
        w.data.joint('door').qpos[0] = 0
        advance(w)
        assert not fridge.s['alarm'] and not fridge.s['light']


def test_intercom_uses_command_time_and_independent_deadlines():
    w = build(dict(name='phone', type=Intercom.__name__, bind=dict(
        talk='a.press_count', unlock='b.press_count', monitor='a.press_count'), params=dict(ring_s=.15, unlock_s=.05)))
    advance(w, 210)
    w.command('phone', 'ring')
    s = w.behaviors['phone'].s
    assert s['_ring_until'] == pytest.approx(.36)
    w.data.joint('b').qpos[0] = .99
    advance(w)
    assert s['unlocked'] and s['ringing']
    advance(w, 51)
    assert not s['unlocked'] and s['ringing']
    advance(w, 100)
    assert not s['ringing']


def test_cavity_senses_uncommanded_load_and_running_turntable():
    w = build(dict(name='mw', type=MicrowaveOven.__name__, bind=dict(
        door_open='a.pressed', start='b.pressed', stop='a.pressed', dial='dial', cavity='oven',
        items=['load'], turntable='motor'), params=dict(metal=['load'])))
    mw = w.behaviors['mw']
    with patch.object(MicrowaveOven, 'step', wraps=mw.step) as run:
        advance(w, 100)
        assert run.call_count == 1 and mw.s['metal_inside']
        w.data.body('load').xpos[0] = 1.
        advance(w)
        assert not mw.s['metal_inside']
        w.data.joint('dial').qpos[0] = .2
        w.data.joint('b').qpos[0] = .99
        advance(w)
        assert mw.s['running']
        before = mw.s['seconds_remaining']
        advance(w, 5)
        assert mw.s['seconds_remaining'] == pytest.approx(before - .005)
        w.data.body('load').xpos[0] = 0.
        advance(w)
        assert mw.s['metal_fault'] and not mw.s['running']
        assert w.data.qfrc_applied[-1] == 0.


def test_loaded_dishwasher_stops_on_time_and_door_opens_immediately():
    w = build(dict(name='wash', type=Dishwasher.__name__, bind=dict(
        door='door', power='a.pressed', start='b.pressed', tub='oven', items=['load']), params={'program_s': .1}))
    s = w.behaviors['wash'].s
    advance(w)
    w.data.joint('a').qpos[0] = w.data.joint('b').qpos[0] = .99
    advance(w, 10)
    assert s['state'] == 'running'
    w.data.joint('door').qpos[0] = .2
    w.data.joint('b').qpos[0] = 0.
    advance(w)
    assert s['state'] == 'paused'
    w.data.joint('door').qpos[0] = 0.
    w.data.joint('b').qpos[0] = .99
    advance(w, 90)
    assert s['state'] == 'done' and s['clean'] == ['load']


def test_rail_reapplies_damping_when_another_writer_resets_it():
    w = build(dict(name='rail', type=S04RailDamper.__name__,
                   bind=dict(joint='door', on='a.pressed', damping='door')))
    advance(w)
    old = w.model.dof_damping[2]
    w.model.dof_damping[2] = 0
    advance(w)
    assert old > 0 and w.model.dof_damping[2] == old


def test_scale_responds_to_tare_after_idle():
    w = build(dict(name='scale', type=DialScale.__name__, bind=dict(pointer='load', dial='dial')))
    w.data.joint('load').qpos[0] = .3
    advance(w, 100)
    s = w.behaviors['scale'].s
    assert s['grams'] > 0
    w.data.joint('dial').qpos[0] = .3
    advance(w, 10)
    assert s['grams'] == 0 and s['tared']


def test_pose_watch_catches_same_tick_edits_and_keeps_array_alive():
    data = np.zeros(16)
    track = watch_poses([data[:3], data[4:13]])
    assert track() and not track()
    data[5] = -0.
    assert track() and not track()
    data[4] = np.nextafter(0., 1.)
    assert track()
    data[3] = 1.
    assert not track()


def test_oven_keeps_heating_in_stationary_home():
    w = build(dict(name='oven', type='BuiltinOven', bind=dict(func='dial', temp='load', door='door', cavity='oven')))
    oven = w.behaviors['oven']
    assert oven._ready and behaviors._resolve_trees(w, oven) is None
    w.data.joint('dial').qpos[0] = np.pi
    advance(w, 1, True)
    before = oven.s['cavity_c']
    advance(w, 50, True)
    assert oven.s['heating'] and oven.s['cavity_c'] > before
    w.data.joint('door').qpos[0] = .3
    advance(w, 1, True)
    assert not oven.s['heating']


def test_hob_command_and_pan_can_independently_wake_it():
    w = build(dict(name='hob', type='InductionHob', bind=dict(zones=['oven'] * 4, pans=['load']),
                   params=dict(magnetic=['load'])))
    s = w.behaviors['hob'].s
    advance(w, 10)
    w.command('hob', 'set', zone=1, level=8)
    advance(w)
    assert s['active'][1]
    w.data.body('load').xpos[0] = 1
    advance(w)
    assert s['no_pan'][1]
    w.command('hob', 'off')
    advance(w)
    assert not any(s['no_pan']) and not any(s['active'])


def test_detent_velocity_alone_wakes_sensor():
    w = build(dict(name='detent', type='DetentIndex', bind=dict(joint='dial', vel='dial')))
    advance(w, 20)
    s = w.behaviors['detent'].s
    assert s['seated']
    w.data.joint('dial').qvel[0] = 1.
    advance(w)
    assert not s['seated'] and s['clicks'] == 0
