"""Optional dispatch equivalence, same-step effects."""

import unittest
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from robocare import acceleration

try:
    from robocare.physics import _accelerated
except ImportError:
    _accelerated = None


class DeviceDemandTests(unittest.TestCase):
    def test_force_releases_before_detached_geometry_is_needed(self):
        import mujoco

        from robocare.behaviors import World, devices  # noqa: F401

        class Force(World):
            def _eqforce(self, e):
                return (60.0, 0.0, 0.0)

        for kind, state, frame, ports in [
            ("Hanging", "hanging", "loop", dict(loop="lid", hooks=["seat"])),
            ("DetachableLid", "attached", "lid", dict(lid="lid", seat="seat")),
        ]:
            with self.subTest(kind=kind):
                m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
                    <body name="seat"><geom size=".1"/></body>
                    <body name="lid"><freejoint/><geom size=".1"/></body>
                    </worldbody><equality><weld name="hold" body1="seat" body2="lid"/></equality></mujoco>""")
                d = mujoco.MjData(m)
                mujoco.mj_forward(m, d)
                w = Force(
                    m,
                    d,
                    [
                        dict(
                            name="item",
                            type=kind,
                            every_s=0.001,
                            params=dict(hold_s=0.002),
                            bind=dict(weld="hold", force="hold", **ports),
                        )
                    ],
                )
                b = w.behaviors["item"]
                w.step()
                self.assertTrue(b.s[state])
                self.assertIsNone(b._inp[frame])
                snap = w.capture_state()
                for _ in range(2):
                    w.restore_state(snap)
                    w.step()
                    self.assertFalse(b.s[state])
                    self.assertFalse(d.eq_active[0])
                    d.qpos[0] = 0.4
                    mujoco.mj_forward(m, d)
                    w.step()
                    self.assertEqual(b._inp[frame][0][0], 0.4)
                    self.assertTrue(b.s["_away"])

    def test_thermometer_checks_cover_at_range_boundary(self):
        import mujoco

        from robocare.behaviors import World, devices  # noqa: F401

        class Rays(World):
            def _reader(self, kind, target, who):
                if kind == "mesh_ray_distance":
                    return read, {}
                return super()._reader(kind, target, who)

        read = unittest.mock.Mock(return_value=0.02)
        m = mujoco.MjModel.from_xml_string("""<mujoco><option timestep=".001"/><worldbody>
            <body name="probe"><joint name="trigger" type="slide" range="0 .01"/><geom size=".01"/></body>
            <body name="target" quat="0 1 0 0"><freejoint/><geom size=".01"/></body></worldbody></mujoco>""")
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        w = Rays(
            m,
            d,
            [
                dict(
                    name="t",
                    type="AimThermometer",
                    every_s=0.001,
                    bind=dict(
                        trigger="trigger", probe="probe", targets={"a": "target"}, covers={"a": ["target", "target"]}
                    ),
                    params=dict(values={"a": 37.0}, lcd_images=False),
                )
            ],
        )
        for z, ray, expected in [(1.0, 0.02, False), (0.05, 0.02, False), (0.05, -1.0, True), (0.051, -1.0, False)]:
            d.qpos[3] = z
            mujoco.mj_forward(m, d)
            read.return_value = ray
            w.step()
            self.assertEqual(w.behaviors["t"].s["aim_ok"], expected)
        self.assertEqual(read.call_count, 2)


class OutletTests(unittest.TestCase):
    def test_ordered_hits_and_serial_fallbacks(self):
        import mujoco

        from robocare.behaviors.devices import FanHeater

        heater = FanHeater("fan", {"hot_range": 1.0})
        heater.offs = [(0.0, 0.0), (0.1, 0.0), (0.2, 0.0)]
        heater.rays = [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0)]
        heater.ex, heater.d = 0, object()
        flags = SimpleNamespace(bvactive=False)
        heater.m = SimpleNamespace(
            ngeom=20000,
            geom_type=np.zeros(20000, np.int32),
            vis=SimpleNamespace(global_=flags),
            geom_bodyid=np.arange(4),
            body=lambda i: SimpleNamespace(name=str(i)),
        )

        def ray(m, d, origin, direction, group, static, excluded, gid):
            i = 3 if direction[0] else round(origin[0] * 10)
            gid[0] = i
            return [0.5, 0.5, -1.0, 0.1][i]

        with (
            patch("robocare.physics.speed.worker_count", return_value=4) as workers,
            patch.object(mujoco, "mj_ray", ray),
        ):
            expected = (0.5, "0", {"0": 0.5, "1": 0.5, "3": 0.1})
            self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)
            with patch("concurrent.futures.ThreadPoolExecutor", side_effect=AssertionError("serial")):
                flags.bvactive = True
                self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)
                flags.bvactive = False
                heater.m.geom_type[8] = int(mujoco.mjtGeom.mjGEOM_SDF)
                self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)
                heater.m.geom_type[8] = 0
                workers.return_value = 1
                self.assertEqual(heater._scan(np.zeros(3), np.eye(3)), expected)


@unittest.skipUnless(_accelerated, "Build optional dispatch first")
class DispatchTests(unittest.TestCase):
    def test_scoped(self):
        initial = acceleration.current()
        with acceleration.fast_devices():
            self.assertIs(acceleration.current(), _accelerated)
            with acceleration.fast_devices(False):
                self.assertIsNone(acceleration.current())
        self.assertIs(acceleration.current(), initial)

    def test_device_port_rows_ignore_invalid_sides_and_preserve_table_order(self):
        left = np.array([[1, 0, 0], [0, 1, 0]], "u1")
        right = np.array([[0, 0, 1], [0, 0, 1]], "u1")
        used = np.array([1, 1, 1], "u1")
        for dtype in (np.int32, np.int64):
            body = np.array([[-1, 0], [1, 2], [2, 0], [0, 2], [0, 0], [-1, -1]], dtype=dtype)
            self.assertEqual(_accelerated.port_rows(body, left, right, used), [[2, 3], [1]])

    def test_contact_stamp_preserves_strided_bytes(self):
        # The two integer ids and three position coordinates need not
        # be adjacent in a custom view.
        d = np.array([np.nan, -0.0, 0.1])
        g = np.arange(12, dtype=np.int32).reshape(3, 4)[:, ::2]
        p = np.arange(9, dtype=np.float64).reshape(3, 3)[:, ::-1]
        stamp = _accelerated.contact_stamp
        raw = stamp(d, g, p)
        self.assertEqual(raw, b"".join(d[i].tobytes() + g[i].tobytes() + p[i].tobytes() for i in range(3)))
        d[1] = 0.0
        self.assertNotEqual(stamp(d, g, p), raw)
        with self.assertRaises(ValueError):
            stamp(d, g, p[:, :2])

    def test_delayed_mass_updates_check_live_trees(self):
        check = _accelerated.pending_mass_awake
        trees = np.array([-1, 0, 1, 2], np.int32)
        awake = np.array([0, 1, 0], np.int32)
        self.assertFalse(check({1, 3}, trees, awake))
        self.assertTrue(check({0}, trees, awake))
        self.assertTrue(check({1, 2}, trees, awake))
        awake[0] = 1
        self.assertTrue(check({1, 3}, trees, awake))

    def test_recorded_joint_writes(self):
        ref = np.zeros(10000)
        pos = ref.copy()
        recorded = np.zeros(len(ref), "u1")
        recorded[-1] = 1
        pos[0] = np.nan
        self.assertFalse(_accelerated.recorded_change(pos, ref, recorded))
        for value in (-0.0, np.nextafter(0.0, 1.0), np.nan, 1.0):
            pos[-1] = value
            self.assertEqual(_accelerated.recorded_change(pos, ref, recorded), value != 0.0)
        with self.assertRaises(ValueError):
            _accelerated.recorded_change(pos, ref[:-1], recorded)

    def test_room_plan_preserves_hold_release_and_writes(self):
        events = []
        cs = SimpleNamespace(_scope=True, _held=True)
        device = SimpleNamespace(_qtrees={"hold": (1,)}, step=lambda inp, dt: {"hold": 2.0} if w.k == 1 else {})

        def write(value):
            self.assertFalse(cs._held)
            self.assertTrue(cs._scope)
            events.append(value)

        w = SimpleNamespace(
            _order=[(device, 1, [], {"hold": write}, {})],
            data=SimpleNamespace(qpos=np.zeros(1), tree_awake=np.ones(2)),
            dt=0.001,
            _hold_ended=lambda b, out: events.append(out),
        )
        plan = _accelerated.Plan(w, None)
        for w.k in (1, 2):
            plan.run(w, None, cs)
        self.assertEqual(events, [2.0, {"hold": 2.0}, {}])

    def test_rocker_and_dial_writes_across_thresholds(self):
        from robocare.behaviors.devices import BistableRocker, StopDetent

        q = np.zeros(1)
        switch = BistableRocker("rocker", {})
        switch.mid, switch.half, switch.k = 0.0, 1.0, 2.0
        switch.base_damping, switch.stop_damping = 0.0123, 0.233
        switch._bind = {"damping": "d"}
        switch.s.update(_hi=False, _armed=False, toggle_count=0)
        dial = StopDetent("dial", {})
        dial.stops, dial.gap, dial.k = [-1.0, 0.0, 1.0], 1.0, 2.0
        dial.s.update(index=1, settled=True, change_count=0)
        refs = deepcopy([switch, dial])
        writes = []
        readers = [("joint", partial(q.item, 0)), ("t", lambda: w.data.time)]
        writers = {k: lambda v, k=k: writes.append((k, v)) for k in ("damping", "spring")}
        w = SimpleNamespace(
            data=SimpleNamespace(qpos=q, time=0.0, tree_awake=np.ones(1)),
            dt=0.001,
            _order=[(b, 1, readers, writers, {}) for b in [switch, dial]],
        )
        gates = [(None, {})] * 2
        plan = _accelerated.Plan(w, gates)
        cs = SimpleNamespace(_scope=True, _held=False)
        for w.k, x in enumerate(
            [-1.0, -1.0, -0.96, -0.95, -0.54, -0.12, 0.10, 0.11, 0.54, 0.55, 0.96, 1.0, 0.9, -0.1, -0.11, -1.0]
        ):
            q[0], w.data.time = x, w.k * 0.001
            inp = {"joint": x, "t": w.data.time}
            expected = [item for b in refs for item in (b.step(inp, 0.001) or {}).items()]
            writes.clear()
            plan.run(w, gates, cs)
            self.assertEqual(writes, expected)
            for ref, (b, *_, values) in zip(refs, w._order):
                self.assertEqual(ref.s, b.s)
                self.assertEqual(inp, values)

    def test_ordered_activity(self):
        from robocare.behaviors.devices import Latch, SpringReturnButton

        def fixture():
            data = SimpleNamespace(qpos=np.zeros(2), time=0.0, tree_awake=np.ones(1))
            button = SpringReturnButton("press", {})
            button.s.update(pressed=False, held_s=0.0, press_count=0, travel_frac=0.0, last_press_time=-1.0)
            button.rest, button.end = 0.0, 1.0
            latch = Latch("latch", dict(magnet_torque=2.0, magnet_range=0.1))
            latch.closed, latch.far, latch.dir, latch.bolt = 0.0, 1.0, 1.0, False
            latch.s.update(_mag=False, latched=False, open=False, open_count=0, open_frac=0.0)
            writes = []

            def writer(value):
                data.qpos[0] = 0.95
                writes.append(value)

            rows = [
                (latch, 1, [("door", partial(data.qpos.item, 1))], {"door_spring": writer}, {}),
                (button, 1, [("joint", partial(data.qpos.item, 0)), ("t", lambda: data.time)], {}, {}),
                (SimpleNamespace(step=lambda inp, dt: writes.append(("period", dt))), 4, [], {}, {}),
            ]
            return SimpleNamespace(data=data, _order=rows, dt=0.001), writes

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
                w.data.qpos[:] = [(0.0, -0.0, 0.3, 0.6, 0.95, 0.95, 0.4, 0.2)[k % 8], (k // 19 % 3) * 0.05]
                if k == 333:
                    for beh, *_ in w._order[:2]:
                        beh.s = beh.s.copy()
            for beh, every, readers, writers, inp in original._order:
                if k % every == 0:
                    for name, read in readers:
                        inp[name] = read()
                    for name, value in (beh.step(inp, original.dt * every) or {}).items():
                        writers[name](value)
            plan.run(candidate, gates, cs)
            self.assertEqual(writes, original_writes)
            for a, b in zip(original._order[:2], candidate._order[:2]):
                self.assertEqual(repr(a[0].s), repr(b[0].s))
                self.assertEqual(repr(a[-1]), repr(b[-1]))


class StepProfileTests(unittest.TestCase):
    def test_step_percentiles_preserve_device_pairing_and_phase(self):
        from tools.verify_physics import profile_ms

        samples = np.full((105, 2), (800_000, 100_000), dtype=np.int64)
        samples[::10] = (2_000_000, 1_500_000)
        stats = profile_ms(samples, 9, 0.21)
        self.assertAlmostEqual(stats["p90"], 1.52)
        self.assertAlmostEqual(stats["devices_tenth"], 1.5)
        self.assertAlmostEqual(stats["devices_other"], 0.1)
        self.assertAlmostEqual(stats["outside_devices_p90"], 0.7)
        self.assertEqual(stats["full_blocks"], 1)
        self.assertEqual(stats["full_blocks_over_100_ms"], 0)


def test_engine_diagnostics_do_not_hide_small_pose_deltas():
    import numpy as np

    from tools.verify_physics import sample_differences

    x = {0: dict(qpos=np.array([0.0]), geom=np.zeros((2, 2)), force=np.array([0.0]))}
    y = {0: dict(qpos=np.array([1e-14]), geom=np.zeros((1, 2)), force=np.array([0.0]))}
    assert sample_differences(x, y) == {0: dict(qpos=dict(max_abs=1e-14), geom=dict(shapes=[(2, 2), (1, 2)]))}
    assert sample_differences(x, {2: y[0]}) == dict(steps=[[0], [2]])
