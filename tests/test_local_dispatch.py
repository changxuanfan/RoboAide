"""Local device subscriptions must preserve ordering, clock edges and recovery."""
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from benchmark.home import behaviors
from benchmark.s02.devices.appliances import Dishwasher
from benchmark.s02.devices.fridge import FridgeFreezer
from benchmark.s02.devices.indicators import CircuitIndicator
from benchmark.s02.devices.microwave import MicrowaveOven
from benchmark.s03.devices.intercom import Intercom
from benchmark.s04.devices.hardware import S04RailDamper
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
