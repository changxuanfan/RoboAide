"""Recording integrity across gaps, interrupted commits and Debug camera archives."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import mujoco
import pytest

from robocare.harness import media, review, runner, server
from robocare.harness import records as r
from robocare.harness.episode import Episode
from robocare.harness.timing import STEP_WALL_US
from tests.recordings.test_record_episode import World, task


def live(path, debug=False, world=None):
    path.mkdir(exist_ok=True)
    (path / "workspace").mkdir()
    m = dict(
        scene=dict(id="s02", options=dict(render_cache=str(path / "render-cache"))),
        debug=debug,
        formal=False,
        retention="minimal",
        review="video",
        task=dict(id=task().id),
        randomization=dict(episode=0),
    )
    (path / r.MANIFEST).write_text(json.dumps(m))
    ep = Episode(task(), world or World(), r.EpisodeRecords(path), debug=debug)
    ep.log.note("start")
    ep.begin()
    return ep


def stop(ep):
    ep.robot_call("robot", {})
    ep.robot_call("done", {"outcome": "completed"})
    ep.log.close()


@pytest.mark.parametrize("cut", ["log", "motion"])
def test_cleanup_requires_complete_terminal(tmp_path, cut):
    ep = live(tmp_path)
    stop(ep)
    if cut == "log":
        f = tmp_path / r.LOG
        f.write_bytes(b"".join(f.read_bytes().splitlines(keepends=True)[:-1]))
    else:
        f = tmp_path / r.MOTION
        with f.open("rb") as src:
            last_good = list(r._frames(src))[-2][2]
        os.truncate(f, last_good)
    with pytest.raises((r.SealError, r.RunModeError)):
        r.finish(tmp_path)
    assert (tmp_path / "workspace").is_dir()


def test_crash_note_cannot_discard_committed_log(tmp_path):
    ep = live(tmp_path)
    ep.robot_call("robot", {})
    ep.robot_call("report", {"quantity": "temp", "value": 22})
    ep.log.close()
    f = tmp_path / r.LOG
    bad = f.read_bytes().replace(b'"tool":"robot"', b'"tool":"roBot"', 1)
    assert bad != f.read_bytes()
    f.write_bytes(bad)
    try:
        r.append_note(tmp_path, "crash", who="simulation", returncode=-9)
        r.EpisodeRecords.rewind(tmp_path)
    except r.RunModeError:
        assert f.read_bytes() == bad
        return
    pytest.fail("accepted corrupted committed journal")


# The second case is a 42.677 s idle gap observed after a long G1 run.
@pytest.mark.parametrize("start_time, steps", [(300.72, 60_000), (825.184, 42_677)])
def test_continuous_gap_replays_exact_steps(tmp_path, start_time, steps):
    import mujoco

    class MJClockWorld(World):
        def __init__(self):
            super().__init__()
            self.m = mujoco.MjModel.from_xml_string(
                '<mujoco><option timestep=".001"/><worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody></mujoco>'
            )
            self.d = mujoco.MjData(self.m)
            self.t = self.d.time = start_time

        def step(self):
            mujoco.mj_step(self.m, self.d)
            self.t = self.d.time

    ep = live(tmp_path, world=MJClockWorld())
    ep.continuous = True
    for _ in range(steps):
        ep.idle_step()
    ep.robot_call("report", {"quantity": "temp", "value": 22})
    ep.log.close()
    rows = list(r.records(tmp_path, "call"))
    assert rows[0]["control_step"] == rows[0]["steps"] == steps
    target = Episode(task(), MJClockWorld())
    target.continuous = True
    target.begin()
    bad = target.catch_up(rows)
    assert not bad and target.s["steps"] == ep.s["steps"]


def test_debug_retry_bound_to_original(tmp_path):
    ep = live(tmp_path, True)
    media.capture(ep.log, "images/0001_head.jpg", b"known test image bytes", 0.0)
    stop(ep)
    with patch.object(r, "write_result", side_effect=OSError("power loss before receipt")):
        with pytest.raises(OSError):
            r.finish(tmp_path)
    assert (tmp_path / media.ARCHIVE).exists()
    (tmp_path / media.ARCHIVE).unlink()
    try:
        r.finish(tmp_path)
    except (r.SealError, r.RunModeError):
        assert (tmp_path / media._STAGE).exists()
        return
    assert (tmp_path / media.ARCHIVE).exists()


def test_tool_error_private_paths(tmp_path):
    ep = live(tmp_path)
    ep.log.call(
        dict(
            call=1,
            counted=True,
            calls=1,
            steps=0,
            over=None,
            tool="run_code",
            args={"code": "pass"},
            response=dict(
                result=dict(ok=False, exit_code=1, stderr="FileNotFoundError: /var/tmp/ws-fakeid/private.py")
            ),
        )
    )
    ep.s["calls"] = 1
    stop(ep)
    r.finish(tmp_path)
    tar = r.seal(tmp_path)
    assert review.inspect(tar)["verified"]
    assert "/var/tmp/ws-fakeid" not in json.dumps(list(r.read_log(tar)))


@pytest.mark.parametrize("mode", ["raw", "quantized"])
@pytest.mark.parametrize("fault", ["missing", "corrupted", "none"])
def test_debug_retry_mixed_frames(tmp_path, mode, fault):
    from zipfile import ZipFile

    import numpy as np

    from robocare.harness import depth_archive

    ep = live(tmp_path, True)
    manifest = r.online_manifest(tmp_path)
    manifest["depth_archive"] = mode
    (tmp_path / r.MANIFEST).write_text(json.dumps(manifest))
    media.capture(ep.log, "images/0001_head.jpg", b"known image bytes", 0.0)
    z = np.array([[1.0, float("nan"), 0.51, 2.1]], dtype="<f4")
    media.depth(ep.log, "images/depth_0001_head.npy", z, 0.0)
    stage = tmp_path / media._STAGE
    raw_depth = (stage / "depth_0001_head.npy").read_bytes()
    (stage / "0002_head.jpg").write_bytes(b"left over from interrupted call")
    stop(ep)
    with patch.object(r, "write_result", side_effect=OSError("before receipt")):
        with pytest.raises(OSError):
            r.finish(tmp_path)
    zip_path = tmp_path / media.ARCHIVE
    original = zip_path.read_bytes()
    assert stage.is_dir() and (tmp_path / "workspace").is_dir() and "files" not in r.read_result(tmp_path)
    if fault == "missing":
        zip_path.unlink()
    elif fault == "corrupted":
        zip_path.write_bytes(original[:-37])
    r.finish(tmp_path)
    assert zip_path.read_bytes() == original
    assert not stage.exists() and not (tmp_path / "workspace").exists()
    assert set(p.name for p in tmp_path.iterdir()) == set(r.CORE_FILES) | {media.ARCHIVE}
    with ZipFile(zip_path) as zf:
        assert not zf.testzip()
        ext = "npy" if mode == "raw" else "rad"
        depth = "depth_0001_head." + ext
        assert zf.namelist() == ["0001_head.jpg", depth, "index.json"]
        data = zf.read(depth)
        if ext == "npy":
            assert data == raw_depth
        else:
            assert depth_archive.verify(raw_depth, data, 100) == 100
    tar = r.seal(tmp_path, depth_archive=mode)
    assert r.check_sealed(tmp_path, tar, depth_archive=mode)
    assert review.inspect(tar)["debug"]


def test_keep_stage_if_retry_source_changed(tmp_path):
    ep = live(tmp_path, True)
    media.capture(ep.log, "images/0001_head.jpg", b"known", 0.0)
    stop(ep)
    with patch.object(r, "write_result", side_effect=OSError("before receipt")):
        with pytest.raises(OSError):
            r.finish(tmp_path)
    (tmp_path / media.ARCHIVE).unlink()
    (tmp_path / media._STAGE / "0001_head.jpg").write_bytes(b"changed")
    with pytest.raises(r.SealError):
        r.finish(tmp_path)
    assert (tmp_path / media._STAGE).exists() and (tmp_path / "workspace").exists()


def test_debug_cleanup_after_receipt(tmp_path):
    ep = live(tmp_path, True)
    media.capture(ep.log, "images/0001_head.jpg", b"known", 0.0)
    stop(ep)
    with patch.object(media, "cleanup", side_effect=OSError("before cleanup")):
        with pytest.raises(OSError):
            r.finish(tmp_path)
    assert "files" in r.read_result(tmp_path) and (tmp_path / "workspace").exists()
    assert (tmp_path / media._STAGE).exists()
    with patch.object(media, "archive", side_effect=AssertionError("refinalized")):
        r.finish(tmp_path)
    assert (tmp_path / media.ARCHIVE).exists() and not (tmp_path / media._STAGE).exists()
    assert not (tmp_path / "workspace").exists()


def test_retry_uncommitted_camera_never_archived(tmp_path):
    ep = live(tmp_path, True)
    ep.robot_call("robot", {})
    media.capture(ep.log, "images/0001_head.jpg", b"never delivered", 0.123)
    ep.log.close()
    r.EpisodeRecords.rewind(tmp_path)
    resumed = server.start_episode(
        Episode(task(), World(), r.EpisodeRecords(tmp_path), debug=True), r.online_manifest(tmp_path), True
    )
    resumed.robot_call("done", {"outcome": "completed"})
    resumed.log.close()
    r.finish(tmp_path)
    assert not (tmp_path / media.ARCHIVE).exists()
    assert not (tmp_path / media._STAGE).exists()
    assert review.inspect(tmp_path)["debug"]


def test_unbound_camera_zip_rejected(tmp_path):
    ep = live(tmp_path, True)
    stop(ep)
    (tmp_path / media.ARCHIVE).write_bytes(b"not from this episode")
    with pytest.raises(r.SealError):
        r.finish(tmp_path)
    assert (tmp_path / "workspace").is_dir()


def test_token_markers_and_diagnostics(tmp_path):
    ep = live(tmp_path)
    marker = "sk-proj-" + "synthetic_" * 4
    ep.log.call(
        dict(
            call=1,
            counted=True,
            calls=1,
            steps=0,
            over=None,
            tool="run_code",
            args={"code": "# " + marker},
            response=dict(result=dict(ok=False, exit_code=1, stderr="ValueError: " + marker)),
        )
    )
    ep.s["calls"] = 1
    stop(ep)
    r.finish(tmp_path)
    tar = r.seal(tmp_path)
    assert marker not in json.dumps(list(r.read_log(tar)))


def test_invalid_control_gap_blocks_cleanup(tmp_path):
    ep = live(tmp_path)
    ep.log.call(
        dict(
            call=1,
            counted=True,
            calls=1,
            steps=0,
            over=None,
            tool="report",
            args={},
            control_step=0,
            blocked_steps=100,
            response={},
        )
    )
    ep.s["calls"] = 1
    stop(ep)
    with pytest.raises(r.RunModeError):
        r.finish(tmp_path)
    assert (tmp_path / "workspace").is_dir()


def test_corrupt_batch_before_first_seal(tmp_path):
    from tests.recordings.test_depth_batch import DepthBatch

    fixture = DepthBatch()
    fixture.setUp()
    try:

        def fake(folder, **kw):
            mock_task = task()
            mock_task.id = "demo"
            recorder = r.EpisodeRecords(folder)
            ep = Episode(mock_task, World(), recorder)
            ep.continuous = True
            ep.step_wall_us = STEP_WALL_US
            recorder.note("start", assets_digest="example", model_fingerprint="test", randomization={})
            ep.begin()
            stop(ep)
            f = Path(folder, r.MOTION)
            with f.open("rb") as src:
                end = list(r._frames(src))[-2][2]
            os.truncate(f, end)

        fixture.launch.side_effect = fake
        out = fixture.execute(fixture.setting(profile="standard"))
        assert out["sealed"] == 0 and (fixture.original / "workspace").is_dir()
        assert not fixture.tar.exists() and not fixture.index.exists()
    finally:
        fixture.doCleanups()


def test_terminal_camera_not_delivered(tmp_path):
    from unittest.mock import Mock

    ep = live(tmp_path, True)
    ep.b.robot.abort = Mock()
    ep.cameras.images.render = Mock(return_value=b"not delivered")
    ep.clock.expired = Mock(side_effect=lambda: ep.s["steps"] >= 50)
    result = ep.robot_call("robot", {"cameras": ["head"]})
    assert result["finished"] and "images" not in result["result"]
    ep.log.close()
    r.finish(tmp_path)
    assert not (tmp_path / media.ARCHIVE).exists()


def test_review_handles_interrupted_finalization(tmp_path):
    ep = live(tmp_path)
    stop(ep)
    with pytest.raises(r.RunModeError):
        review.inspect(tmp_path)


def test_incomplete_camera_call_preserves_only_previous_observations(tmp_path):
    from zipfile import ZipFile

    ep = live(tmp_path, True)
    media.capture(ep.log, "images/0001_head.jpg", b"first", 0.0)
    ep.robot_call("robot", {})
    media.capture(ep.log, "images/0002_head.jpg", b"partial", 0.123)
    ep.external_end("timeout")
    ep.log.close()
    r.finish(tmp_path)
    with ZipFile(tmp_path / media.ARCHIVE) as zf:
        assert zf.namelist() == ["0001_head.jpg", "index.json"]
        assert zf.read("0001_head.jpg") == b"first"


def test_archive_recovery_rejects_incomplete_tar_even_with_current_hashes(tmp_path):
    import hashlib

    from tests.recordings.test_depth_batch import DepthBatch

    fixture = DepthBatch()
    fixture.setUp()
    try:
        cfg = fixture.setting(profile="standard")

        def fake(folder, **kw):
            mock_task = task()
            mock_task.id = "demo"
            recorder = r.EpisodeRecords(folder)
            ep = Episode(mock_task, World(), recorder)
            ep.continuous = True
            ep.step_wall_us = STEP_WALL_US
            recorder.note("start", assets_digest="example", model_fingerprint="test", randomization={})
            ep.begin()
            stop(ep)

        fixture.launch.side_effect = fake
        from robocare.harness import batch, config

        fixture.folder.mkdir()
        config.freeze(cfg, fixture.folder, release="test")
        fixture.index.mkdir()
        with pytest.raises(OSError):
            batch._run_pending(cfg, str(fixture.root), str(fixture.folder), [fixture.ep], {}, None, lambda _: None)
        fixture.index.rmdir()
        path = fixture.original / r.MOTION
        with path.open("rb") as src:
            end = list(r._frames(src))[-2][2]
        os.truncate(path, end)
        # Simulate a legacy archive where every kept member matches its checksum
        # but a whole final pose was absent before sealing.
        result = r.read_result(fixture.original)
        result["files"][r.MOTION] = dict(bytes=end, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        r.write_result(fixture.original, result)
        with pytest.raises(r.SealError, match="Missing terminal frame"):
            r.seal(fixture.original)
        # Construct the old malformed tar without using the current seal gate.
        r._write_tar(fixture.original, fixture.tar)
        assert r.check_sealed(fixture.original, fixture.tar)
        with pytest.raises(r.SealError):
            fixture.execute(cfg)
        assert (fixture.original / "workspace").is_dir() and not fixture.index.exists()
    finally:
        fixture.doCleanups()


def test_rewind_rejects_missing_calls_before_truncating(tmp_path):
    ep = live(tmp_path)
    ep.robot_call("robot", {})
    ep.robot_call("report", {"quantity": "temp", "value": 21})
    ep.log.close()
    log = tmp_path / r.LOG
    truncated = (
        b"".join(line for line in log.read_bytes().splitlines(keepends=True) if b'"tool":"robot"' not in line)
        + b"partial"
    )
    log.write_bytes(truncated)
    with pytest.raises(r.RunModeError, match="Out-of-order"):
        r.EpisodeRecords.rewind(tmp_path)
    assert log.read_bytes() == truncated


def test_recovery_retains_image_timing(tmp_path):
    ep = live(tmp_path, debug=True)
    ep.cameras.images.render = lambda *_: b"frame"
    ep.robot_call("look", {"cameras": ["head"]}, key="a")
    ep.log.close()
    r.EpisodeRecords.rewind(tmp_path)
    current = Episode(task(), World(), r.EpisodeRecords(tmp_path), debug=True)
    resumed = server.start_episode(current, r.online_manifest(tmp_path), True)
    assert resumed.cameras.wall == ep.cameras.wall
    assert resumed.cameras.n == len(resumed.cameras.wall) == 1
    resumed.log.close()


@pytest.mark.parametrize("value", [-100, 8])
def test_review_rejects_forged_model_time(tmp_path, value):
    ep = live(tmp_path)
    ep.s["model_s"] = 12.5
    stop(ep)
    r.finish(tmp_path)
    result = r.read_result(tmp_path)
    result["recording"]["efficiency"]["model_time_s"] = value
    r.write_result(tmp_path, result)
    with pytest.raises(r.RunModeError):
        review.inspect(tmp_path)


def test_workspace_link_failure_preserves_files(tmp_path):
    from robocare.harness.run_code import neutral_workspace

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    state = workspace / "agent.json"
    state.write_text("{}")
    with patch("os.symlink", side_effect=OSError("full")), pytest.raises(OSError, match="full"):
        neutral_workspace(workspace)
    assert state.read_text() == "{}"


@pytest.mark.parametrize("fault", ["crc", "length", "header", "nonfinite", "indices", "repeat", "delta_first"])
def test_corrupt_motion_preserves_later_frames(tmp_path, fault):
    import struct

    path = tmp_path / "sample.bin"
    writer = r.MotionWriter(path, 2)
    writer.add(0.0, [0.0, 0.0])
    writer.close()
    key = r._frame(1, struct.pack("<dff", 0.1, 1.0, 2.0))
    bad = {
        "crc": key[:-1] + bytes([key[-1] ^ 1]),
        "length": key[:5] + struct.pack("<I", 9999) + key[9:],
        "header": b"oops" + key[4:],
        "nonfinite": r._frame(1, struct.pack("<dff", 0.1, float("nan"), 2.0)),
        "indices": r._frame(2, struct.pack("<dIIIff", 0.1, 2, 1, 1, 1.0, 2.0)),
        "repeat": r._frame(1, struct.pack("<dff", 0.0, 1.0, 2.0)),
        "delta_first": r._frame(2, struct.pack("<dI", 0.1, 0)),
    }[fault]
    prefix = path.read_bytes()
    if fault == "delta_first":
        prefix = prefix[: len(prefix) - len(key)]
    data = prefix + bad + r._frame(1, struct.pack("<dff", 0.2, 3.0, 4.0))
    path.write_bytes(data)
    with pytest.raises(r.RunModeError):
        r.MotionWriter(path, 2)
    assert path.read_bytes() == data


def test_repair_every_interruption_of_a_delta_append(tmp_path):
    import struct

    path = tmp_path / "sample.bin"
    writer = r.MotionWriter(path, 2)
    writer.add(0.0, [1.0, 2.0])
    writer.close()
    prefix = path.read_bytes()
    delta = r._frame(2, struct.pack("<dIIf", 0.05, 1, 0, 3.0))
    for cut in range(len(delta)):
        path.write_bytes(prefix + delta[:cut])
        writer = r.MotionWriter(path, 2)
        assert writer.repaired == cut
        writer.add(0.05, [3.0, 2.0])
        writer.close()
        assert path.read_bytes() == prefix + delta


@pytest.mark.parametrize(
    "section,key,bad",
    [
        ("perf", "step_ms", -500.0),
        ("perf", "step_ms", 9000.0),
        ("perf", "wall_step_s", True),
        ("efficiency", "sim_time_s", 600.0),
        ("efficiency", "elapsed_s", -1.0),
        ("efficiency", "elapsed_s", 123.0),
        (None, "images_taken", 4000),
    ],
)
def test_receipt_must_match_recording(tmp_path, section, key, bad):
    ep = live(tmp_path)
    stop(ep)
    r.finish(tmp_path)
    assert review.inspect(tmp_path)["verified"]
    result = r.read_result(tmp_path)
    fields = result["recording"]
    (fields[section] if section else fields)[key] = bad
    (tmp_path / r.RESULT).write_text(json.dumps(result))
    with pytest.raises(r.RunModeError):
        review.inspect(tmp_path)
    with pytest.raises(r.SealError):
        r.seal(tmp_path)


def test_timing_bounds_include_rounding_and_partial_live_sample(tmp_path):
    ep = live(tmp_path)
    ep.robot_call("wait", {"seconds": 0.2})
    # A snapshot retained only the first 100 samples. The 90th and 99th ranks
    # imply at least nine 1 ms and two 3 ms samples, rounded to the nearest us.
    ep.wall.update(loop=0.016, step=0.015)
    ep._step_us.clear()
    ep._step_us.update({0: 89, 1000: 9, 3000: 2})
    ep.robot_call("done", {"outcome": "completed"})
    ep.log.close()
    r.finish(tmp_path)
    assert review.inspect(tmp_path)["verified"]
    for key, value in (("wall_loop_s", 0), ("p90_ms", 1.2), ("p99_ms", 3.5)):
        result = r.read_result(tmp_path)
        perf = result["recording"]["perf"]
        (perf if key == "wall_loop_s" else perf["live_steps"])[key] = value
        with (
            patch.object(review.records, "read_result", return_value=result),
            pytest.raises(r.RunModeError, match="exceed"),
        ):
            review.inspect(tmp_path)


@pytest.mark.parametrize("tool,total", [("codex", 100), ("claude_code", 160), ("chat", 100), ("anthropic", 160)])
def test_compact_usage_is_numeric_and_provider_aware(tool, total):
    from robocare.harness import record_io, retention

    row = dict(
        k="note",
        what="model_tool",
        tool=tool,
        session="private",
        usage=dict(input=100, cached_input=50, cache_write=10, private="private", output=-100, requests=True),
    )
    note = retention.project(row, None)
    assert "private" not in str(note)
    assert note["usage"] == dict(input=100, cached_input=50, cache_write=10)
    assert record_io.usage_summary(note)["cache_hit_rate"] == 50 / total
    assert record_io.usage_summary({}) is None


@pytest.mark.parametrize("said,kept", [("model_refusal", "model_refusal"), ("I saw a key: abc", None), ("", None)])
def test_recording_keeps_only_known_stop_codes(tmp_path, said, kept):
    ep = live(tmp_path)
    ep.robot_call("robot", {})
    ep.external_end("agent_stopped", said)
    ep.log.close()
    r.finish(tmp_path)
    info = review.inspect(tmp_path)
    assert (info["terminated"], info["stop_detail"]) == ("agent_stopped", kept)
    assert "key: abc" not in "".join(json.dumps(row) for row in r.records(tmp_path, "call"))


def test_model_fingerprint_ignores_the_sign_of_zero():
    model = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><body><freejoint/><geom size='0.1'/></body></worldbody></mujoco>"
    )
    before = runner.fingerprint(model)
    model.body_pos[1] = -0.0
    assert runner.fingerprint(model) == before
    model.body_pos[1, 0] = 1e-9
    assert runner.fingerprint(model) != before
