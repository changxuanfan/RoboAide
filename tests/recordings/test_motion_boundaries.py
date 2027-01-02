"""Recovery boundaries, committed observations and final transport receipts."""

import json
import time
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import pytest

from robocare.harness import media, records, review, runner, server
from robocare.harness.episode import Episode
from tests.recordings.test_record_episode import World, task
from tests.recordings.test_recording_integrity import live, stop


class IdleWorld(World):
    """Idle and action poses must differ even if their timestamps coincide."""

    def step(self):
        super().step()
        active = hasattr(self.robot, "received")
        self.sim.visual_state["lamp"] = active
        if active:
            self.data.qpos[0] *= 10

    def capture(self):
        return self.t, self.data.qpos.copy(), self.sim.visual_state.copy()

    def restore(self, data):
        self.t, qpos, self.sim.visual_state = data
        self.data.qpos[:] = qpos


@pytest.mark.parametrize("mode", ["normal", "torn", "rejected"])
@pytest.mark.parametrize("finish", ["immediate", "action", "expired"])
def test_resume_committed_idle_suffix(tmp_path, mode, finish):
    ep = live(tmp_path, world=IdleWorld())
    ep.continuous = True
    for _ in range(99):
        ep.idle_step()
    ep._cp_at -= 301
    ep.idle_step()
    ep.log.close()
    m = records.online_manifest(tmp_path)
    point = records.recovery_point(tmp_path, m)
    assert point["which"] == "latest"
    charged = point["state"]["episode"]["model_s"]
    if mode == "torn":
        path = tmp_path / records.RESUME
        path.write_bytes(path.read_bytes()[:-1])
    records.EpisodeRecords.rewind(tmp_path)
    log = records.EpisodeRecords(tmp_path)

    def build(*args, **kwargs):
        episode = Episode(task(), IdleWorld(), log)
        episode.continuous = True
        return episode

    first = build()
    if mode == "rejected":
        first.start_info = {"assets_digest": "different"}
    try:
        now = time.monotonic() + (first.clock.limit if finish == "expired" else 0)
        with patch.object(runner, "build_episode", side_effect=build), patch("time.monotonic", return_value=now):
            current = server.start_episode(first, m, True)
            assert current.s["steps"] == 100 and current.s["model_s"] == charged
            assert current._step_us.total() == (100 if mode == "normal" else 0)
            if finish == "expired":
                assert current.expire() and current.s["over"] == "timeout"
            else:
                if finish == "action":
                    current.robot_call("robot", {})
                current.robot_call("done", {"outcome": "completed"})
    finally:
        log.close()
    records.finish(tmp_path)
    assert review.inspect(tmp_path)["verified"]
    immediate = finish != "action"
    times = [0.0, 0.05, 0.1] + ([] if immediate else [0.123])
    frames = list(records.read_motion(tmp_path)[1])
    assert [t for t, _ in frames] == times
    assert [x[0] for t, x in frames] == pytest.approx([0.0, 0.05, 0.1] + ([] if immediate else [1.23]))
    visual = list(records.records(tmp_path, "visual"))
    assert [r["state"].get("lamp") for r in visual] == [None, False] + ([] if immediate else [True])


def test_failed_idle_replay_preserves_history(tmp_path):
    ep = live(tmp_path, world=IdleWorld())
    ep.continuous = True
    for _ in range(50):
        ep.idle_step()
    ep.log.idle(ep.cur_call, ep.s["steps"], "mismatch")
    ep.log.close()
    before = {name: (tmp_path / name).read_bytes() for name in (records.LOG, records.MOTION)}
    records.EpisodeRecords.rewind(tmp_path)
    log = records.EpisodeRecords(tmp_path)
    try:
        first = Episode(task(), IdleWorld(), log)
        first.continuous = True
        with pytest.raises(records.RunModeError, match="idle boundary"):
            server.start_episode(first, records.online_manifest(tmp_path), True)
    finally:
        log.close()
    assert all((tmp_path / name).read_bytes() == data for name, data in before.items())


def test_wait_uses_integer_steps_and_replays_legacy_endpoint(tmp_path):
    class AccumulatedClock(World):
        t = 300.72

        def step(self):
            self.t += 0.001

    ep = live(tmp_path, world=AccumulatedClock())
    ep.robot_call("wait", {"seconds": 60.0})
    ep.robot_call("done", {"outcome": "completed"})
    ep.log.close()
    assert ep.s["steps"] == 60_000
    row = next(records.records(tmp_path, "call"))
    records.finish(tmp_path)
    assert review.inspect(tmp_path)["motion"]["frames"] == 1201
    # The former 1 ns tolerance made this wait advance an extra millisecond.
    replay = Episode(task(), AccumulatedClock())
    replay.begin()
    assert replay.catch_up([dict(row, steps=60_001, state_hash="0:360.721")]) == []
    assert replay.s["steps"] == 60_001


@pytest.mark.parametrize("kind", ["missing", "duplicate", "visual", "sound", "out_of_order"])
def test_invalid_timeline_stops_before_projection(tmp_path, kind):
    ep = live(tmp_path)
    if kind == "duplicate":
        ep.log.note("start")
    if kind == "visual":
        ep.log.put("visual", {"t": 0.025, "change": {"text:display": "early"}})
    if kind in ("sound", "out_of_order"):
        ep.log.event(dict(type="sound", kind="bell", t=90.0 if kind == "sound" else 0.09))
        ep.log.event(dict(type="sound", kind="chime", t=0.05))
    stop(ep)
    path = tmp_path / records.LOG
    if kind == "missing":
        path.write_bytes(b"".join(path.read_bytes().splitlines(keepends=True)[1:]))
    original = path.read_bytes()
    with pytest.raises(records.RunModeError):
        records.finish(tmp_path)
    assert path.read_bytes() == original
    assert (tmp_path / "workspace").is_dir()


def _observations(folder):
    ep = live(folder, True)
    ep.cameras.images.render = lambda *_: b"original"
    for key in ["first", "second"]:
        response = ep.robot_call("look", {"cameras": ["head"]}, key=key)
        assert response["result"]["ok"]
    stop(ep)


def test_complete_camera_receipt_line_missing(tmp_path):
    _observations(tmp_path)
    log = tmp_path / records.LOG
    lines = log.read_bytes().splitlines(keepends=True)
    log.write_bytes(b"".join(line for line in lines if b'"camera_file":"0002_head.jpg"' not in line))
    with pytest.raises(records.SealError, match="camera"):
        records.finish(tmp_path)
    assert (tmp_path / media._STAGE / "0002_head.jpg").read_bytes() == b"original"


@pytest.mark.parametrize("fault", ["zip", "inventory", "both"])
def test_camera_inventory_survives_projection(tmp_path, fault):
    _observations(tmp_path)
    write = records.write_result

    def interrupt(folder, receipt):
        if "files" in receipt:
            raise OSError("interrupted after projection")
        write(folder, receipt)

    with patch.object(records, "write_result", side_effect=interrupt):
        with pytest.raises(OSError):
            records.finish(tmp_path)
    assert not list(records.records(tmp_path, "image"))
    stage = tmp_path / media._STAGE
    pending = stage / "committed.json"
    if fault == "inventory":
        pending.write_text(json.dumps(json.loads(pending.read_bytes())[:1]))
    else:
        (tmp_path / media.ARCHIVE).unlink()
        if fault == "both":
            pending.unlink()
    if fault == "zip":
        records.finish(tmp_path)
        with ZipFile(tmp_path / media.ARCHIVE) as archive:
            assert len(json.loads(archive.read("index.json"))) == 2
        assert "pending_cameras" not in records.read_result(tmp_path)
        assert not stage.exists()
    else:
        with pytest.raises(records.SealError, match="camera"):
            records.finish(tmp_path)
        assert (stage / "0002_head.jpg").read_bytes() == b"original"
        assert (tmp_path / "workspace").exists()


@pytest.mark.parametrize("member", [records.MOTION, records.LOG, media.ARCHIVE])
def test_seal_does_not_replace_archive_with_changed_recording(tmp_path, member):
    folder = tmp_path / "episode"
    _observations(folder)
    records.finish(folder)
    archive = Path(records.seal(folder))
    original = archive.read_bytes()
    path = folder / member
    if member == media.ARCHIVE:
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(records.SealError):
        records.seal(folder)
    assert archive.read_bytes() == original
    assert review.inspect(archive)["verified"]


def test_nonfinite_delta_must_not_reuse_previous_value(tmp_path):
    writer = records.MotionWriter(tmp_path / records.MOTION, 1)
    try:
        writer.add(0.0, [0.0])
        with pytest.raises(records.RunModeError, match="Nonfinite"):
            writer.add(0.05, [float("nan")])
    finally:
        writer.close()


def test_identical_but_previously_corrupted_copy_fails_verification(tmp_path):
    folder = tmp_path / "episode"
    ep = live(folder)
    stop(ep)
    records.finish(folder)
    path = folder / records.MOTION
    path.write_bytes(path.read_bytes()[:-1])
    archive = tmp_path / "old.tar"
    records._write_tar(folder, archive)
    assert not records.check_sealed(folder, archive)


def test_opening_replay_refuses_changed_scene(tmp_path):
    ep = live(tmp_path)
    ep.robot_call("robot", {})
    ep.log.close()
    records.EpisodeRecords.rewind(tmp_path)
    log = records.EpisodeRecords(tmp_path)
    try:
        fresh = Episode(task(), World(), log)
        fresh.start_info = dict(model_fingerprint="replaced", assets_digest="changed", randomization={})
        with pytest.raises(records.RunModeError, match="recorded opening"):
            server.start_episode(fresh, dict(records.online_manifest(tmp_path), runtime={}), True)
    finally:
        log.close()


@pytest.mark.parametrize("later_call", [True, False])
def test_replay_idle_after_an_action_and_before_an_optional_call(tmp_path, later_call):
    ep = live(tmp_path)
    ep.continuous = True
    ep.robot_call("robot", {})
    for _ in range(60):
        ep.idle_step()
    ep.log.idle(ep.cur_call, ep.s["steps"], ep.b.state_hash(), model_s=ep.s["model_s"])
    if later_call:
        for _ in range(40):
            ep.idle_step()
        ep.robot_call("report", {"quantity": "temp", "value": 22})
    expected = ep.s["steps"]
    ep.log.close()
    records.EpisodeRecords.rewind(tmp_path)
    log = records.EpisodeRecords(tmp_path)
    try:
        fresh = Episode(task(), World(), log)
        fresh.continuous = True
        server.start_episode(fresh, records.online_manifest(tmp_path), True)
        assert fresh.s["steps"] == expected
        fresh.robot_call("done", {"outcome": "completed"})
    finally:
        log.close()
    records.finish(tmp_path)
    assert review.inspect(tmp_path)["motion"]["last_s"] == expected / 1000


@pytest.mark.parametrize("external", [False, True])
def test_review_accounts_for_continuous_steps(tmp_path, external):
    ep = live(tmp_path)
    ep.continuous = True
    path = tmp_path / records.MANIFEST
    path.write_text(json.dumps(dict(records.online_manifest(tmp_path), clock="continuous")))
    for _ in range(5):
        ep.idle_step()
    # Model waits five steps, calls a tool with seven overlapping steps,
    # then spends three more steps outside a call.
    original = ep._advance

    def advance(*args, **kwargs):
        ep._blocked_steps = 7
        return original(*args, **kwargs)

    with patch.object(ep, "_advance", side_effect=advance):
        ep.robot_call("wait", {"seconds": 0.1})
    for _ in range(3):
        ep.idle_step()
    if external:
        ep.external_end("stopped")
    else:
        ep.robot_call("done", {"outcome": "completed"})
    ep.log.close()
    records.finish(tmp_path)
    timing = review.inspect(tmp_path)["timing"]
    assert timing["sim_steps"] == 108
    assert timing["steps"] == dict(between_calls=8, blocking_work=7, other_in_call=93, unclassified=0)


@pytest.mark.parametrize("debug", [False, True])
@pytest.mark.parametrize("tool", ["look", "robot"])
@pytest.mark.parametrize("completed", [0, 1, 2, 3])
def test_recover_terminal_camera_group(tmp_path, tool, completed, debug):
    """A committed timeout can precede result.json, even halfway through a group."""

    def world():
        b = IdleWorld()
        b.reg.cameras.update(left=b.reg.cameras["head"], right=b.reg.cameras["head"])
        return b

    ep = live(tmp_path, debug=debug, world=world())
    ep.continuous = True
    ep.cameras.images.freeze = lambda *_: (ep.b.t, lambda i: b"image")
    ep.robot_call("look", {"cameras": ["head"]})
    if tool == "robot":
        ep._cp_every = 0
        ep.robot_call("wait", {"seconds": 0.1})
        assert (tmp_path / records.RESUME).is_file()

    def capture(work, *, camera):
        assert camera
        if ep.cameras.n == 2 + completed:
            # Deadline during an exposure. Only earlier images have timing rows.
            ep.clock.start -= ep.clock.limit
            ep._advance(0.001)
            ep._blocked_steps += 1
        elif completed == 3 and ep.cameras.n == 4:
            # All three images completed just before the response deadline check.
            ep.clock.start -= ep.clock.limit
        return work()

    with (
        patch.object(ep, "during", side_effect=capture),
        patch.object(records, "write_result", side_effect=OSError("interrupted")),
        pytest.raises(OSError, match="interrupted"),
    ):
        ep.robot_call(tool, {"cameras": ["head", "left", "right"]})
    ep.log.close()
    assert ep.s["over"] == "timeout"
    assert ep.cameras.n == 1 + min(completed + 1, 3)
    assert len(ep.cameras.wall) == 1 + completed

    records.EpisodeRecords.rewind(tmp_path)
    current = Episode(task(), world(), records.EpisodeRecords(tmp_path), debug=debug)
    current.continuous = True
    try:
        resumed = server.start_episode(current, records.online_manifest(tmp_path), True)
        assert resumed.cameras.n == ep.cameras.n
        assert resumed.cameras.wall == ep.cameras.wall
    finally:
        current.log.close()
    records.finish(tmp_path)
    assert review.inspect(tmp_path)["terminated"] == "timeout"
    if debug:
        with ZipFile(tmp_path / media.ARCHIVE) as archive:
            assert archive.namelist() == ["0001_head.jpg", "index.json"]
    else:
        assert not (tmp_path / media.ARCHIVE).exists()
