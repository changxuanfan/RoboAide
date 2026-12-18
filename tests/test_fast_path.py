"""Offline sidecar integrity, optional dispatch equivalence, same-step effects."""
import io
import json
import tempfile
import unittest
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from roboaide import acceleration
from roboaide.harness import contact_events

try:
    from roboaide.physics import _accelerated
except ImportError:
    _accelerated = None


class IntervalTests(unittest.TestCase):
    def test_direct_person_intervals_and_snapshot(self):
        events = []
        log = SimpleNamespace(event=events.append)
        b = SimpleNamespace(_cap=np.array([False, True, False], bool), _rob=np.array([True, False, False], bool),
                            _mcap=np.array([-1, -1, 0]), _cap_part={1: 'arm'}, _mcap_part={2: 'hand'},
                            members=[SimpleNamespace(name='guest')], model=None, data=None)
        probe = contact_events.PersonContacts(b)
        table = SimpleNamespace(geom=np.array([[0, 1], [1, 0], [0, 2], [-1, 2], [0, 1]]),
                                active=np.array([1, 1, 1, 1, 0]), normal=[2., 3., 1., 200., 400.].__getitem__)
        with patch('roboaide.physics.contacts.table', return_value=table):
            state = {'steps': 10}
            probe.sample(b, state, log)
            state = deepcopy(state)
            state['steps'] += 1
            table.active[2] = 0
            table.normal = [1., 8.].__getitem__
            probe.sample(b, state, log)
            probe.update(state, log, {})
        self.assertEqual([e['person'] for e in events], ['guest', 'resident'])
        self.assertEqual(events[0]['last_step'], 10)
        self.assertEqual(events[1], dict(src='physics', type='direct_contact', person='resident', part='arm',
                                         first_step=10, last_step=11, peak_n=9., peak_step=11))

    def test_sparse_and_corrupt(self):
        record = {'steps': 5}
        stream = io.BytesIO()
        events = contact_events.Intervals(stream)
        events.emit(dict(format='roboaide-direct-contact-v1'))
        for force in [None, 2., 5., None, 1.]:
            events.update({} if force is None else {('resident', 'hand'): force})
        events.finish(record)
        data = stream.getvalue()
        rows = list(map(json.loads, data.splitlines()))
        self.assertEqual(rows[1:3], [['resident', 'hand', 2, 3, 5., 3], ['resident', 'hand', 5, 5, 1., 5]])
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            (root / 'recording.json').write_text(json.dumps(record))
            path = root / 'contacts.jsonl'
            path.write_bytes(data)
            self.assertEqual(contact_events.review(root)['intervals'], 2)
            for broken in (data[:-1], data.replace(b'5.0', b'4.0'), data + data):
                path.write_bytes(broken)
                with self.assertRaises(ValueError):
                    contact_events.review(root)

    def test_contact_peak_uses_current_forces_and_all_rows(self):
        from unittest.mock import patch

        cap = SimpleNamespace(_rob=np.array([True, False, False]), _cap_part={1: 'palm'},
                              _mcap_part={}, dt=.001)
        stream = io.BytesIO()
        ev = contact_events.ContactEvents(stream, cap)
        geom = np.array([[0, 1], [1, 0], [0, 0], [0, 2], [-1, 0]])
        forces = [-2., 1., 0., 0., 0.]
        table = SimpleNamespace(n=len(geom), geom=geom, body=np.array([[1, 3], [3, 1], [1, 1], [1, 5], [-1, 1]]),
                                normal=forces.__getitem__)
        cap.data = cap.model = None
        with patch('roboaide.physics.contacts.table', return_value=table):
            ev.sample(cap)
            forces[0] = 5.
            ev.sample(cap)
            table.n = 0
            ev.sample(cap)
        ev.finish({'steps': 3})
        self.assertCountEqual(list(map(json.loads, stream.getvalue().splitlines()))[1:-1],
                              [['resident', 'palm', 1, 2, 6., 2], ['body', 5, 1, 2, None, None]])

    def test_diagnostics_scope_resets_on_error(self):
        from unittest.mock import Mock, patch

        from roboaide.resident.contact_force import Recorder, direct_capture

        recorder = Recorder.__new__(Recorder)
        recorder.d = object()
        recorder.m = object()
        recorder._account = Mock()
        with patch('roboaide.resident.contact_force.contacts.table', return_value=SimpleNamespace(n=0)) as sync:
            with self.assertRaisesRegex(ValueError, 'test'):
                with direct_capture(recorder.d):
                    recorder.step()
                    recorder._account.assert_not_called()
                    raise ValueError('test')
            recorder.step()
            recorder._account.assert_called_once()
            self.assertEqual(sync.call_count, 2)

    def test_no_force_data_loss(self):
        ev = contact_events.Intervals(io.BytesIO())
        with self.assertRaises(ValueError):
            ev.update({('person', 'arm'): float('nan')})
        with self.assertRaises(ValueError):
            ev.finish({'steps': 0})


class DeviceDemandTests(unittest.TestCase):
    def test_force_releases_before_detached_geometry_is_needed(self):
        import mujoco

        from roboaide.behaviors import World, devices  # noqa: F401

        class Force(World):
            def _eqforce(self, e):
                return (60., 0., 0.)

        for kind, state, frame, ports in [
            ('Hanging', 'hanging', 'loop', dict(loop='lid', hooks=['seat'])),
            ('DetachableLid', 'attached', 'lid', dict(lid='lid', seat='seat')),
        ]:
            with self.subTest(kind=kind):
                m = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".001"/><worldbody>
                    <body name="seat"><geom size=".1"/></body>
                    <body name="lid"><freejoint/><geom size=".1"/></body>
                    </worldbody><equality><weld name="hold" body1="seat" body2="lid"/></equality></mujoco>''')
                d = mujoco.MjData(m)
                mujoco.mj_forward(m, d)
                w = Force(m, d, [dict(name='item', type=kind, every_s=.001, params=dict(hold_s=.002),
                                      bind=dict(weld='hold', force='hold', **ports))])
                b = w.behaviors['item']
                w.step()
                self.assertTrue(b.s[state])
                self.assertIsNone(b._inp[frame])
                snap = w.capture_state()
                for _ in range(2):
                    w.restore_state(snap)
                    w.step()
                    self.assertFalse(b.s[state])
                    self.assertFalse(d.eq_active[0])
                    d.qpos[0] = .4
                    mujoco.mj_forward(m, d)
                    w.step()
                    self.assertEqual(b._inp[frame][0][0], .4)
                    self.assertTrue(b.s['_away'])

    def test_thermometer_checks_cover_at_range_boundary(self):
        import mujoco

        from roboaide.behaviors import World, devices  # noqa: F401

        class Rays(World):
            def _reader(self, kind, target, who):
                if kind == 'mesh_ray_distance':
                    return read, {}
                return super()._reader(kind, target, who)

        read = unittest.mock.Mock(return_value=.02)
        m = mujoco.MjModel.from_xml_string('''<mujoco><option timestep=".001"/><worldbody>
            <body name="probe"><joint name="trigger" type="slide" range="0 .01"/><geom size=".01"/></body>
            <body name="target" quat="0 1 0 0"><freejoint/><geom size=".01"/></body></worldbody></mujoco>''')
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        w = Rays(m, d, [dict(name='t', type='AimThermometer', every_s=.001,
                            bind=dict(trigger='trigger', probe='probe', targets={'a': 'target'}, covers={'a': ['target', 'target']}),
                            params=dict(values={'a': 37.}, lcd_images=False))])
        for z, ray, expected in [(1., .02, False), (.05, .02, False), (.05, -1., True), (.051, -1., False)]:
            d.qpos[3] = z
            mujoco.mj_forward(m, d)
            read.return_value = ray
            w.step()
            self.assertEqual(w.behaviors['t'].s['aim_ok'], expected)
        self.assertEqual(read.call_count, 2)


class OutletTests(unittest.TestCase):
    def test_ordered_hits_and_serial_fallbacks(self):
        import mujoco

        from roboaide.behaviors.devices import FanHeater

        heater = FanHeater('fan', {'hot_range': 1.})
        heater.offs = [(0., 0.), (.1, 0.), (.2, 0.)]
        heater.rays = [(0., 0., 1.), (1., 0., 0.)]
        heater.ex, heater.d = 0, object()
        flags = SimpleNamespace(bvactive=False)
        heater.m = SimpleNamespace(ngeom=20000, geom_type=np.zeros(20000, np.int32), vis=SimpleNamespace(global_=flags),
                                   geom_bodyid=np.arange(4), body=lambda i: SimpleNamespace(name=str(i)))

        def ray(m, d, origin, direction, group, static, excluded, gid):
            i = 3 if direction[0] else round(origin[0] * 10)
            gid[0] = i
            return [.5, .5, -1., .1][i]

        with patch('roboaide.physics.speed.worker_count', return_value=4) as workers, patch.object(mujoco, 'mj_ray', ray):
            expected = (.5, '0', {'0': .5, '1': .5, '3': .1})
            self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)
            with patch('concurrent.futures.ThreadPoolExecutor', side_effect=AssertionError('serial')):
                flags.bvactive = True
                self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)
                flags.bvactive = False
                heater.m.geom_type[8] = int(mujoco.mjtGeom.mjGEOM_SDF)
                self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)
                heater.m.geom_type[8] = 0
                workers.return_value = 1
                self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)


@unittest.skipUnless(_accelerated, 'Build optional dispatch first')
class DispatchTests(unittest.TestCase):
    def test_scoped(self):
        initial = acceleration.current()
        with acceleration.fast_devices():
            self.assertIs(acceleration.current(), _accelerated)
            with acceleration.fast_devices(False):
                self.assertIsNone(acceleration.current())
        self.assertIs(acceleration.current(), initial)

    def test_flex_rows_and_self_contacts(self):
        g = np.array([[-1, 0], [1, 2], [2, 0], [0, 2], [0, 0], [-1, -1]])
        robot = np.array([1, 0, 0], 'u1')
        resident = np.array([0, 0, 1], 'u1')
        self.assertEqual(_accelerated.robot_sides(g, robot), [1, 5, 6, 8, 9])
        self.assertEqual(_accelerated.touch_rows(g, robot, resident), [(2, 2), (3, 2)])

    def test_recorded_joint_writes(self):
        ref = np.zeros(10000)
        pos = ref.copy()
        recorded = np.zeros(len(ref), 'u1')
        recorded[-1] = 1
        pos[0] = np.nan
        self.assertFalse(_accelerated.recorded_change(pos, ref, recorded))
        for value in (-0., np.nextafter(0., 1.), np.nan, 1.):
            pos[-1] = value
            self.assertEqual(_accelerated.recorded_change(pos, ref, recorded), value != 0.)
        with self.assertRaises(ValueError):
            _accelerated.recorded_change(pos, ref[:-1], recorded)

    def test_room_plan_preserves_hold_release_and_writes(self):
        events = []
        cs = SimpleNamespace(_scope=True, _held=True)
        device = SimpleNamespace(_qtrees={'hold': (1,)}, step=lambda inp, dt: {'hold': 2.} if w.k == 1 else {})
        def write(value):
            self.assertFalse(cs._held)
            self.assertTrue(cs._scope)
            events.append(value)
        w = SimpleNamespace(_order=[(device, 1, [], {'hold': write}, {})],
                            data=SimpleNamespace(qpos=np.zeros(1), tree_awake=np.ones(2)),
                            dt=.001, _hold_ended=lambda b, out: events.append(out))
        plan = _accelerated.Plan(w, None)
        for w.k in (1, 2):
            plan.run(w, None, cs)
        self.assertEqual(events, [2., {'hold': 2.}, {}])

    def test_rocker_and_dial_writes_across_thresholds(self):
        from roboaide.behaviors.devices import BistableRocker, StopDetent

        q = np.zeros(1)
        switch = BistableRocker('rocker', {})
        switch.mid, switch.half, switch.k = 0., 1., 2.
        switch.base_damping, switch.stop_damping = .0123, .233
        switch._bind = {'damping': 'd'}
        switch.s.update(_hi=False, _armed=False, toggle_count=0)
        dial = StopDetent('dial', {})
        dial.stops, dial.gap, dial.k = [-1., 0., 1.], 1., 2.
        dial.s.update(index=1, settled=True, change_count=0)
        refs = deepcopy([switch, dial])
        writes = []
        readers = [('joint', partial(q.item, 0)), ('t', lambda: w.data.time)]
        writers = {k: lambda v, k=k: writes.append((k, v)) for k in ('damping', 'spring')}
        w = SimpleNamespace(data=SimpleNamespace(qpos=q, time=0., tree_awake=np.ones(1)), dt=.001,
                            _order=[(b, 1, readers, writers, {}) for b in [switch, dial]])
        gates = [(None, {})] * 2
        plan = _accelerated.Plan(w, gates)
        cs = SimpleNamespace(_scope=True, _held=False)
        for w.k, x in enumerate([-1., -1., -.96, -.95, -.54, -.12, .10, .11, .54, .55, .96, 1., .9, -.1, -.11, -1.]):
            q[0], w.data.time = x, w.k * .001
            inp = {'joint': x, 't': w.data.time}
            expected = [item for b in refs for item in (b.step(inp, .001) or {}).items()]
            writes.clear()
            plan.run(w, gates, cs)
            self.assertEqual(writes, expected)
            for ref, (b, *_, values) in zip(refs, w._order):
                self.assertEqual(ref.s, b.s)
                self.assertEqual(inp, values)

    def test_ordered_activity(self):
        from roboaide.behaviors.devices import Latch, SpringReturnButton

        def fixture():
            data = SimpleNamespace(qpos=np.zeros(2), time=0., tree_awake=np.ones(1))
            button = SpringReturnButton('press', {})
            button.s.update(pressed=False, held_s=0., press_count=0, travel_frac=0., last_press_time=-1.)
            button.rest, button.end = .0, 1.
            latch = Latch('latch', dict(magnet_torque=2.0, magnet_range=.1))
            latch.closed, latch.far, latch.dir, latch.bolt = 0., 1., 1., False
            latch.s.update(_mag=False, latched=False, open=False, open_count=0, open_frac=0.)
            writes = []
            def writer(value):
                data.qpos[0] = .95
                writes.append(value)
            rows = [(latch, 1, [('door', partial(data.qpos.item, 1))], {'door_spring': writer}, {}),
                    (button, 1, [('joint', partial(data.qpos.item, 0)), ('t', lambda: data.time)], {}, {}),
                    (SimpleNamespace(step=lambda inp, dt: writes.append(('period', dt))), 4, [], {}, {})]
            return SimpleNamespace(data=data, _order=rows, dt=.001), writes
        original, original_writes = fixture()
        candidate, writes = fixture()
        gates = [(None, {})] * 3
        plan = _accelerated.Plan(candidate, gates)
        self.assertEqual(plan.stats()[:3], [1, 1, 1])
        cs = SimpleNamespace(_scope=True, _held=False)
        for k in range(1, 1001):
            for w in (original, candidate):
                w.k = k
                w.data.time = k * w.dt
                w.data.qpos[:] = [(.0, -.0, .3, .6, .95, .95, .4, .2)[k % 8], (k // 19 % 3)*.05]
                if k == 333:
                    for beh, *_ in w._order[:2]:
                        beh.s = beh.s.copy()
            for beh, every, readers, writers, inp in original._order:
                if k % every == 0:
                    for name, read in readers:
                        inp[name] = read()
                    for name, value in (beh.step(inp, original.dt*every) or {}).items():
                        writers[name](value)
            plan.run(candidate, gates, cs)
            self.assertEqual(writes, original_writes)
            for a, b in zip(original._order[:2], candidate._order[:2]):
                self.assertEqual(repr(a[0].s), repr(b[0].s))
                self.assertEqual(repr(a[-1]), repr(b[-1]))
