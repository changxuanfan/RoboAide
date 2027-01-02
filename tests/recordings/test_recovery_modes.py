"""Production and Debug share a single wall-clock recovery file."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from robocare.harness import capture, config, records, runner, server
from robocare.harness.episode import Episode
from robocare.harness.timing import START_COPY, START_FILE, TaskClock
from tests.recordings.test_record_episode import World, forbidden, task


def test_lazy_hand_tables_survive_repeated_restarts():
    class Driver:
        def __init__(self):
            self.gap = {}
            self.live = np.frombuffer(bytearray(16), dtype=np.float64)

    driver = Driver()
    grid = np.linspace(0, 1, 16)
    grid.setflags(write=False)
    driver.gap["left"] = grid, grid, np.arange(16)
    for _ in range(3):
        fresh = Driver()
        live = fresh.live
        capture.graft(fresh, capture.save(driver, ()))
        a, b, values = fresh.gap["left"]
        assert fresh.live is live
        assert a is b and not a.flags.writeable
        np.testing.assert_array_equal(a, grid)
        np.testing.assert_array_equal(values, np.arange(16))
        driver = fresh


class RecoveryModes(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.m = dict(scene=dict(id="s02"), formal=True, debug=False)
        self.manifest = self.root / records.MANIFEST
        self.manifest.write_text(json.dumps(self.m))

    def partial_run(self):
        TaskClock(180, self.root).handoff()
        log = records.EpisodeRecords(self.root)
        try:
            log.note("start")
            log.frame(0.0, lambda: [0.0], lambda: {"light": True}, force=True)
            log.call(dict(call=1, tool="wait", args=dict(seconds=0.01), response={"result": {}}, state_hash="example"))
            log.commit()
            size = log.motion.size
            log.note("model_session", id="preserved", keep=True)
            log.event(dict(type="partial"))
            log.frame(0.1, lambda: [0.1], lambda: {"light": False})
        finally:
            log.close()
        return size

    def test_production_keeps_completed_calls_and_existing_motion(self):
        self.enterContext(patch.object(records, "read_checkpoint", side_effect=forbidden))
        size = self.partial_run()
        with (self.root / records.LOG).open("ab") as f:
            f.write(b"torn")
        cp = records.EpisodeRecords.rewind(self.root)
        self.assertEqual((cp["which"], cp["finished_after"]), ("opening", 1))
        log = records.EpisodeRecords(self.root)
        self.addCleanup(log.close)
        ep = Mock(log=log, s=dict(calls=0), sim_time=lambda: 0.01)
        ep.catch_up.return_value = []
        server.start_episode(ep, self.m, True)
        ep.begin.assert_called_once()
        ep.restore.assert_not_called()
        self.assertEqual([r["call"] for r in ep.catch_up.call_args.args[0]], [1])
        self.assertEqual(log._visual, {"light": True})
        self.assertEqual(log.motion.size, size)
        log.call(dict(call=2, tool="run_code"))
        log.commit()
        self.assertEqual([r["motion_bytes"] for r in records.records(self.root, "call")], [size, size])
        self.assertEqual([r["what"] for r in records.records(self.root, "note")], ["start", "model_session", "resume"])
        self.assertFalse(list(records.records(self.root, "event")))
        self.assertFalse(list(self.root.glob("checkpoint*")))

    def test_corrupt_motion_prevents_rewind(self):
        self.partial_run()
        path = self.root / records.MOTION
        raw = path.read_bytes()
        path.write_bytes(b"!" + raw[1:])
        before = (self.root / records.LOG).read_bytes()
        with self.assertRaises(records.RunModeError):
            records.EpisodeRecords.rewind(self.root)
        self.assertEqual((self.root / records.LOG).read_bytes(), before)

    def test_mismatched_physics_does_not_continue(self):
        self.partial_run()
        records.EpisodeRecords.rewind(self.root)
        log = records.EpisodeRecords(self.root)
        self.addCleanup(log.close)
        ep = Mock(log=log, s=dict(calls=0))
        ep.catch_up.return_value = [(1, "expected", "changed")]
        with self.assertRaisesRegex(records.RunModeError, "call 1"):
            server.start_episode(ep, self.m, True)
        self.assertEqual(len(list(records.records(self.root, "call"))), 1)

    def test_recovery_never_executes_agent_python(self):
        ep = Episode(task(), World(), records.EpisodeRecords(self.root))
        self.addCleanup(ep.log.close)
        response = dict(result=dict(ok=True, exit_code=0, stdout="first execution"))
        row = dict(
            call=1,
            tool="run_code",
            args=dict(code="raise Exception()"),
            key="same",
            response=response,
            state_hash=ep.b.state_hash(),
        )
        with patch("robocare.harness.run_code.run_code", side_effect=forbidden):
            self.assertEqual(ep.catch_up([row]), [])
            self.assertEqual(ep.robot_call("run_code", row["args"], key="same"), response)
        self.assertEqual(ep.s["calls"], 1)
        self.assertEqual(list(records.read_log(self.root)), [dict(k="note", what="handoff", keep=True)])

    def test_debug_is_explicit_and_forbidden_in_formal_runs(self):
        raw = dict(name="demo", select={}, models={"model": dict(harness="codex", model="mock")})

        def check(dev):
            return config.validate(dict(raw, dev=dev), ["demo"], ["tiago_dual"])

        for dev in ({}, {"images": "mujoco"}, {"debug": False}):
            self.assertFalse(config.debug_mode(check(dev)))
        for dev in ({"debug": True}, {"depth_archive": "raw"}, {"depth_archive": "quantized"}):
            cfg = check(dev)
            self.assertTrue(config.debug_mode(cfg))
            self.assertFalse(cfg["formal"])
        for dev in ({"debug": 1}, {"debug": False, "depth_archive": "raw"}):
            with self.assertRaises(config.ConfigError):
                check(dev)
        for flags in (dict(formal=True), dict(capture_only=True), dict(retention="minimal")):
            with self.assertRaises(records.RunModeError):
                records.debug_mode(dict(debug=True, **flags))

    def test_long_replay_has_time_to_finish_before_agent_reconnect(self):
        log = records.EpisodeRecords(self.root)
        log.call(dict(wall_s=3600.0))
        log.close()
        self.assertEqual(runner._server_wait(self.root, self.m, False), 1800.0)
        self.assertGreater(runner._server_wait(self.root, self.m, True), 3600.0)
        self.assertGreater(runner._server_wait(self.root, dict(debug=True, formal=False), True), 3600.0)

    def writer(self, debug=False, overrides=None):
        self.m.update(formal=not debug, debug=debug)
        self.manifest.write_text(json.dumps(self.m))
        log = records.EpisodeRecords(self.root)
        self.addCleanup(log.close)
        log.note("start")
        log.frame(0.0, lambda: [0.0], force=True)
        ep = Episode(task(), World(), log, debug=debug, overrides=overrides)
        ep.clock.handoff()
        ep.capture = Mock(side_effect=lambda: dict(cur_call=ep.cur_call, episode=dict(steps=ep.s["steps"])))
        ep._cp_at = 10.0
        return ep

    def boundary(self, ep, call, steps, now):
        ep.cur_call = call
        ep.s["steps"] = steps
        ep.b.t = steps * 0.001
        ep.last_hash = str(steps)
        ep.log.frame(ep.b.t, lambda: [ep.b.t])
        ep.log.call(dict(call=call, steps=steps, state_hash=ep.last_hash, tool="wait"))
        ep.log.commit()
        with patch("robocare.harness.episode.time.monotonic", return_value=now):
            ep._checkpoint()

    def test_action_snapshots_only_replace_the_recovery_file(self):
        ep = self.writer(overrides={"checkpoint_every_s": 0})
        self.boundary(ep, 1, 50, 10.0)
        cp = self.root / records.RESUME
        first = cp.read_bytes()
        prefix = [(self.root / name, (self.root / name).read_bytes()) for name in (records.MOTION, records.LOG)]
        self.boundary(ep, 2, 50, 10.0)
        self.assertEqual(first, cp.read_bytes())
        self.boundary(ep, 3, 100, 10.0)
        self.assertNotEqual(first, cp.read_bytes())
        self.assertEqual(records.recovery_point(self.root, self.m)["state"]["cur_call"], 3)
        for path, data in prefix:
            self.assertTrue(path.read_bytes().startswith(data))
            self.assertGreater(path.stat().st_size, len(data))
        self.assertEqual(ep.capture.call_count, 2)
        self.assertEqual(
            {p.name for p in self.root.iterdir()} & set(records.RECOVERY_FILES),
            {records.RESUME, START_FILE, START_COPY},
        )

    def test_invalid_snapshot_intervals(self):
        for interval in (-1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "checkpoint_every_s"):
                Episode(task(), World(), overrides={"checkpoint_every_s": interval})

    def test_production_wall_time(self):
        self.run_schedule(False)

    def test_debug_wall_time(self):
        self.run_schedule(True)

    def run_schedule(self, debug):
        ep = self.writer(debug)
        path = self.root / records.RESUME
        self.boundary(ep, 1, 500000, 309.99)
        self.assertFalse(path.exists())
        self.boundary(ep, 2, 500001, 310.0)
        before = path.read_bytes()
        self.assertEqual(records.recovery_point(self.root, self.m)["state"]["cur_call"], 2)
        self.boundary(ep, 3, 500001, 610.0)
        self.assertEqual(path.read_bytes(), before)
        self.boundary(ep, 4, 500002, 611.0)
        self.assertNotEqual(before, path.read_bytes())
        self.assertEqual(ep.capture.call_count, 2)
        self.assertEqual(
            {p.name for p in self.root.iterdir()} & set(records.RECOVERY_FILES),
            {records.RESUME, START_FILE, START_COPY},
        )
        self.boundary(ep, 5, 500003, 612.0)
        ep.log.close()
        point = records.EpisodeRecords.rewind(self.root)
        self.assertEqual((point["which"], point["state"]["cur_call"], point["finished_after"]), ("latest", 4, 1))
        records.write_result(self.root, dict(state="finished", recording={"review": "video"}))
        records.finish(self.root)
        self.assertFalse(path.exists())

    def test_torn_or_foreign_resume_falls_back_to_log(self):
        ep = self.writer()
        self.boundary(ep, 1, 10, 310.0)
        ep.log.close()
        path = self.root / records.RESUME
        self.assertEqual(records.recovery_point(self.root, dict(self.m, run_id="other"))["which"], "opening")
        path.write_bytes(path.read_bytes()[:-1])
        cp = records.EpisodeRecords.rewind(self.root)
        self.assertEqual((cp["which"], cp["finished_after"]), ("opening", 1))
        self.assertEqual(len(list(records.records(self.root, "call"))), 1)

    def test_failed_replace_keeps_last_verified_snapshot(self):
        ep = self.writer()
        self.boundary(ep, 1, 100, 310.0)
        path = self.root / records.RESUME
        first = path.read_bytes()
        with patch("robocare.harness.records.os.replace", side_effect=OSError("full")):
            self.boundary(ep, 2, 200, 620.0)
        self.assertEqual(first, path.read_bytes())
        self.assertFalse((self.root / "resume.bin.tmp").exists())
        ep.log.close()
        self.assertEqual(records.EpisodeRecords.rewind(self.root)["finished_after"], 1)

    def test_replay_and_terminal_calls_never_save(self):
        ep = self.writer()
        ep._replaying = True
        self.boundary(ep, 1, 100, 310.0)
        ep._replaying = False
        ep.s["over"] = "done"
        self.boundary(ep, 2, 200, 610.0)
        ep.capture.assert_not_called()

    def test_failed_restore_uses_fresh_scene(self):
        ep = self.writer()
        self.boundary(ep, 1, 100, 310.0)
        self.boundary(ep, 2, 200, 320.0)
        ep.log.close()
        log = records.EpisodeRecords(self.root)
        self.addCleanup(log.close)
        broken = Mock(log=log, last_hash="mismatch")
        broken.matches_state.return_value = False
        fresh = Mock(log=log, s={"calls": 0}, sim_time=lambda: 0.0)
        fresh.catch_up.return_value = []
        with patch.object(runner, "build_episode", return_value=fresh):
            self.assertIs(server.start_episode(broken, self.m, True), fresh)
        broken.catch_up.assert_not_called()
        self.assertEqual([row["call"] for row in fresh.catch_up.call_args.args[0]], [1, 2])

    def test_mocap_rotation_hash_and_unversioned_journals(self):
        import numpy as np

        from robocare.harness.backend import MujocoBackend

        world = World()
        world.data.qvel = np.zeros(1)
        world.data.time = 0.0
        world.data.mocap_pos = np.zeros((1, 3))
        world.data.mocap_quat = np.array([[1.0, 0.0, 0.0, 0.0]])
        world.sleep = False
        world.state_hash = MujocoBackend.state_hash.__get__(world)
        old, current = world.state_hash(legacy=True), world.state_hash()
        ep = Episode(task(), world)
        world.data.mocap_quat[0] = [0, 1, 0, 0]
        ep.last_hash = world.state_hash()
        self.assertFalse(ep.matches_state(current))
        self.assertTrue(ep.matches_state(old))
        world.data.qpos[0] += 1
        ep.last_hash = world.state_hash()
        self.assertFalse(ep.matches_state(old))

    def test_sleeping_contact_and_controller_feedback_survive_fresh_scene(self):
        from types import SimpleNamespace

        import mujoco
        import numpy as np

        from robocare.behaviors.core import World as BehaviorWorld
        from robocare.harness.backend import MujocoBackend
        from robocare.physics import contacts

        def build():
            model = mujoco.MjModel.from_xml_string("""
                <mujoco>
                  <option timestep=".001"/>
                  <worldbody>
                    <geom type="plane" size="2 2 .1"/>
                    <body name="box" pos="0 0 .05"><freejoint/><geom type="sphere" size=".05"/></body>
                    <body name="robot_arm" pos="1 0 1">
                      <joint name="j" axis="0 1 0"/>
                      <geom type="sphere" size=".05" pos=".2 0 0"/>
                    </body>
                  </worldbody>
                  <actuator><motor joint="j"/></actuator>
                </mujoco>""")
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            sim = BehaviorWorld(model, data, [])
            resident = SimpleNamespace(set_robot_geoms=lambda _: None)
            backend = MujocoBackend("test", model, data, sim, resident, None)
            backend.attach_robot(
                SimpleNamespace(geoms=lambda: [], capture_state=lambda: {}, restore_state=lambda _: None)
            )
            backend.enable_sleep()
            mujoco.mj_forward(model, data)
            backend.prepare_recovery()
            return backend

        def step(b):
            b.data.ctrl[0] = b.data.qfrc_bias[-1] + 0.01
            mujoco.mj_step(b.model, b.data)
            contacts.Contacts.of(b.model, b.data).update()

        # The source may have stepped while the restore target has no native plan yet.
        b = build()
        b.sim.step()
        for _ in range(500):
            step(b)
        self.assertTrue(np.any(b.data.tree_asleep >= 0))
        before = b.state_hash()
        with patch.object(mujoco, "mj_forward", side_effect=forbidden):
            snap = b.capture()
        self.assertEqual(before, b.state_hash())
        replay = build()
        replay.restore(snap)
        self.assertEqual(before, replay.state_hash())
        for key in ("qfrc_bias", "cdof", "cinert", "crb", "M", "qLD", "qLDiagInv"):
            np.testing.assert_array_equal(getattr(b.data, key), getattr(replay.data, key), err_msg=key)
        for _ in range(10):
            step(b)
            step(replay)
            self.assertEqual(b.state_hash(), replay.state_hash())


class TerminalRecovery(unittest.TestCase):
    def test_interruption_after_last_call_before_receipt(self):
        for terminal in ("done", "agent_crash"):
            with self.subTest(terminal=terminal), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                manifest = dict(
                    scene=dict(id="s02"),
                    debug=False,
                    review="video",
                    retention="minimal",
                    task=dict(id=task().id),
                    randomization=dict(episode=0),
                )
                (folder / records.MANIFEST).write_text(json.dumps(manifest))
                log = records.EpisodeRecords(folder)
                try:
                    ep = Episode(task(), World(), log)
                    log.note("start")
                    ep.begin()
                    ep.robot_call("robot", {})
                    with patch.object(records, "write_result", side_effect=OSError("interrupted")):
                        with self.assertRaisesRegex(OSError, "interrupted"):
                            if terminal == "done":
                                ep.robot_call("done", {"outcome": "completed"})
                            else:
                                ep.external_end(terminal)
                finally:
                    log.close()
                expected = (folder / records.MOTION).read_bytes()
                self.assertFalse((folder / records.RESULT).exists())
                records.EpisodeRecords.rewind(folder)
                log = records.EpisodeRecords(folder)
                try:
                    resumed = server.start_episode(Episode(task(), World(), log), manifest, True)
                    self.assertEqual(resumed.s["over"], terminal)
                finally:
                    log.close()
                self.assertEqual((folder / records.MOTION).read_bytes(), expected)
                self.assertTrue((folder / records.RESULT).exists())
                records.finish(folder)
                from robocare.harness import review

                self.assertEqual(review.inspect(folder)["terminated"], terminal)
                self.assertEqual(len(list(records.records(folder, "call"))), 2)

    def test_snapshot_carries_timing_totals_across_processes(self):
        b = World()
        ep = Episode(task(), b)
        ep.begin()
        self.assertEqual(ep._performance()["steps_per_s"], 0.0)
        ep.robot_call("robot", {})
        ep.wall.update(step=0.18, loop=0.25)
        ep.cameras.wall.extend([1.5, 0.7])
        expected = ep._performance()
        snapshot = ep.capture()
        ep.cameras.wall.append(0.8)
        target = World()
        target.t = b.t
        replay = Episode(task(), target)
        replay.begin()
        started = replay.clock.start
        with patch.object(target, "restore", create=True) as restore:
            replay.restore(snapshot)
            restore.assert_called_once_with(snapshot["backend"])
        self.assertEqual(replay.clock.start, started)
        self.assertEqual(replay._performance(), expected)
        replay.wall["loop"] += 0.1
        replay.wall["step"] += 0.08
        replay.s["steps"] += 50
        replay.cameras.wall.append(0.9)
        perf = replay._performance()
        self.assertEqual(perf["images"]["n"], 3)
        self.assertEqual(perf["images"]["rest_mean_s"], 0.8)
        self.assertEqual(perf["wall_loop_s"], 0.35)
        self.assertEqual(perf["step_ms"], round(260 / perf["steps"], 4))
