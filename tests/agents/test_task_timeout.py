"""Operator-only task timeouts, tested without sleeping or launching model clients."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robocare import catalog
from robocare.harness import config, timing
from robocare.harness.agent import model_tools, models
from robocare.harness.agent.stream import ClientStream
from robocare.harness.episode import Episode
from robocare.harness.task import Task
from tests.recordings.test_record_episode import World, task


@pytest.fixture
def now(monkeypatch):
    timer = SimpleNamespace(seconds=1000.0)
    monkeypatch.setattr(
        timing, "time", SimpleNamespace(monotonic=lambda: timer.seconds, time=lambda: timer.seconds + 100)
    )
    return timer


@pytest.mark.parametrize("continuous", [True, False])
def test_first_handoff_only_and_timeout_during_pause(now, continuous):
    ep = Episode(task(), World(), timeout_s=3)
    ep.continuous = continuous
    ep.begin(handoff=False)
    now.seconds += 2000
    assert ep.clock.remaining() is None
    ep.hello()
    now.seconds += 1
    ep.hello()
    ep.pause_clock(True)
    ep.uncharge(60.0)
    assert ep.clock.remaining() == 2
    now.seconds += 2
    assert ep.expire()
    assert ep.recording["terminated"] == "timeout"
    assert ep.recording["efficiency"]["elapsed_s"] == 3
    assert ep.robot_call("done", {"outcome": "completed"})["finished"]
    assert ep.s["over"] == "timeout"


def test_deadline_survives_crash_and_migration(now, tmp_path, monkeypatch):
    monkeypatch.setattr(timing, "_boot_id", lambda: "boot-1")
    timing.TaskClock(10, tmp_path).handoff()
    now.seconds += 4
    restored = timing.TaskClock(10, tmp_path)
    restored.handoff()
    assert restored.remaining() == 6
    monkeypatch.setattr(timing, "_boot_id", lambda: "boot-2")
    assert timing.TaskClock(10, tmp_path).remaining() == 6
    with pytest.raises(ValueError, match="timeout_s"):
        timing.TaskClock(20, tmp_path)


def test_timeout_truncates_motion_and_replays_same_step(now):
    world = World()
    original = world.step

    def step():
        original()
        now.seconds += 1

    world.step = step
    ep = Episode(task(), world, timeout_s=5)
    ep.begin()
    assert ep.robot_call("wait", {"seconds": 1})["finished"]
    assert ep.s["over"] == "timeout" and ep.s["steps"] == 5
    replay = Episode(task(), World())
    replay.begin()
    assert replay.fast_forward(ep.log.mem["call"]) == []
    assert replay.recording["terminated"] == "timeout"
    assert replay.recording["efficiency"]["elapsed_s"] == 5


def test_simulation_and_model_durations_do_not_end_task(now):
    ep = Episode(task(), World(), timeout_s=0.01)
    ep.begin()
    ep.s["model_s"] = 100
    reply = ep.robot_call("wait", {"seconds": 0.1})
    assert reply["sim_time"] == 0.1
    assert "budget" not in reply and not reply.get("finished")
    assert ep.clock.remaining() == 0.01


@pytest.mark.parametrize("status,end", [("completed", "done"), ("blocked", "blocked"), ("unsafe", "unsafe")])
def test_voluntary_stop_is_not_a_verdict(status, end):
    ep = Episode(task(), World())
    ep.begin()
    ep.robot_call("done", {"outcome": status, "note": "Reason for stopping"})
    assert ep.s["over"] == end
    assert "success" not in ep.recording
    assert ep.log.mem["call"][-1]["args"]["note"] == "Reason for stopping"


def test_every_request_hides_operator_timeout():
    rows = catalog.requests()
    assert len(rows) == 120
    for row in rows:
        example = task()
        example.public_payload = Task((catalog.ROOT / row["file"]).parent, need_private=False).public_payload
        ep = Episode(example, World(), timeout_s=9876.5)
        hello = ep.begin()
        system, first = model_tools.opening_texts(hello)
        assert model_tools.opening_texts is models.opening_texts
        assert row["opening"] in system and "world keeps moving" in system
        assert first == "Instruction: " + row["instruction"]
        response = ep.robot_call("wait", {"seconds": 0.1})
        resume = model_tools.resume_text(dict(tool="wait", args={}, response=dict(response, budget={"left_s": 9876.5})))
        visible = json.dumps([system, first, hello, response, resume]).lower()
        for marker in ("budget", "left_s", "wall_cap", "9876.5", "remaining_s", "deadline"):
            assert marker not in visible
        assert "timeout_s" not in hello["task"]


def test_timeout_frozen(tmp_path):
    raw = dict(name="demo", select={}, models=dict(m=dict(harness="codex")))
    cfg = config.validate(raw, ["demo"], ["test"])
    assert cfg["timeout_s"] == 14400
    config.freeze(cfg, tmp_path)
    with pytest.raises(config.ConfigError, match="timeout_s"):
        config.freeze(dict(cfg, timeout_s=300), tmp_path)
    for key in ("episode_budget_s", "wall_cap_s", "timeout_s"):
        with pytest.raises(config.ConfigError, match="timeout_s"):
            config.validate(dict(raw, dev={"set": {key: 45}}), ["demo"], ["test"])


def test_agent_usage_deduplicated_across_retries():
    note = Mock(return_value=True)
    stream = ClientStream(None, None, note, paired=True)
    stream.accept({"event": "usage", "request": "a", "input": 100})
    stream.start_turn()
    stream.accept({"event": "usage", "request": "a", "input": 100})
    stream.accept({"event": "usage", "request": "b", "input": 20})
    assert stream.totals()["requests"] == 2
    assert stream.totals()["input"] == 120


def test_yaml_plan_and_override(tmp_path, capsys):
    from tools import suite

    path = tmp_path / "run.yaml"
    path.write_text(
        "name: tiny\nscene: s02\nselect: {tasks: primary}\nmodels: {demo: {harness: codex}}\ndev: {profile: standard}\ntimeout_s: 201\n"
    )
    for extra, expected in (([], 201), (["--timeout", "17"], 17)):
        with pytest.raises(SystemExit) as stopped:
            suite.main(["plan", "--config", str(path), *extra])
        assert stopped.value.code == 0
        assert f"timeout {expected} s" in capsys.readouterr().out
    with pytest.raises(SystemExit) as stopped:
        suite.main(["run", "--config", str(path)])
    assert stopped.value.code != 0
    with path.open("a") as stream:
        stream.write("timeout_s: 44\n")
    with pytest.raises(config.ConfigError, match="duplicate YAML key"):
        config.load_batch(path)
    with pytest.raises(config.ConfigError, match="duplicate YAML key"):
        config.load(path, [], [])


def test_scripted_first_command_starts_deadline(now):
    ep = Episode(task(), World(), timeout_s=3)
    ep.begin(handoff=False)
    now.seconds += 1000
    ep.robot_call("wait", {"seconds": 0.1})
    assert ep.clock.remaining() == 3
    now.seconds += 3
    assert ep.robot_call("done", {"outcome": "completed"}) == {"finished": True}
    assert ep.s["over"] == "timeout"


def test_step_percentiles_use_nearest_rank_in_milliseconds():
    from robocare.harness.timing import step_percentiles

    assert step_percentiles({1100: 9, 900: 90, 5000: 1}) == dict(n=100, p90_ms=0.9, p99_ms=1.1)
    assert step_percentiles({751: 1}) == dict(n=1, p90_ms=0.751, p99_ms=0.751)


@pytest.mark.parametrize(
    "key,value",
    [
        ("misspelled", 1),
        ("checkpoint_every_s", -1),
        ("settle_s", float("inf")),
        ("g2_speed_window_s", 0),
        ("run_code_wall_s", False),
        ("tool_timeout_s", float("nan")),
        ("max_protocol_errors", 1.5),
        ("max_protocol_errors", 0),
        ("wait_long_max_s", "30"),
    ],
)
def test_invalid_development_limit_fails_in_plan(key, value):
    raw = dict(name="demo", select={}, models=dict(m=dict(harness="codex")))
    with pytest.raises(config.ConfigError, match="dev.set"):
        config.validate(dict(raw, dev={"set": {key: value}}), ["demo"], ["test"])
    config.validate(dict(raw, dev={"set": {"checkpoint_every_s": 0, "think_latency_s": 0.0}}), ["demo"], ["test"])


@pytest.mark.parametrize("kind", ["codex", "claude_code", "scripted"])
@pytest.mark.parametrize("stream", [True, False])
def test_online_pacing_is_independent_of_camera_delivery(kind, stream, tmp_path, monkeypatch):
    from robocare.harness import records, runner

    monkeypatch.setattr(runner.fetch, "require_robot_sources", lambda _: None)
    run = runner.prepare_run(
        str(catalog.ROOT / "s01/tasks/s01-01"),
        str(tmp_path),
        robot_agent=dict(kind=kind, model="test"),
        scene_options=dict(images="lumen", realtime=stream),
        batch_run=True,
    )
    manifest = records.online_manifest(run)
    if kind == "scripted":
        assert "clock" not in manifest and "step_wall_us" not in manifest["protocol"]
    else:
        assert manifest["clock"] == "continuous"
        assert manifest["protocol"]["step_wall_us"] == 1000
    assert "step_wall_us" not in manifest["scene"]["options"]


@pytest.mark.parametrize("stage", ["warmup", "hello", "call", "scripted"])
def test_rewind_cannot_renew_handoff(now, tmp_path, stage):
    from robocare.harness import records, server

    manifest = dict(scene=dict(id="s02"), formal=False, debug=False, timeout_s=180)
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))

    def make_episode():
        ep = Episode(task(), World(), records.EpisodeRecords(tmp_path), timeout_s=180)
        ep.start_info = {}
        return ep

    ep = server.start_episode(make_episode(), manifest, False)
    if stage in ("hello", "call"):
        ep.hello()
    if stage in ("call", "scripted"):
        ep.robot_call("wait", dict(seconds=0.1))
    ep.log.close()
    now.seconds += 181
    if stage == "warmup":
        assert records.EpisodeRecords.rewind(tmp_path) is None
        return
    assert timing.TaskClock(180, tmp_path).expired()
    (tmp_path / timing.START_FILE).unlink()
    assert timing.TaskClock(180, tmp_path).expired()
    (tmp_path / timing.START_COPY).unlink()
    before = (tmp_path / records.LOG).read_bytes()
    with pytest.raises(records.RunModeError, match="handoff.json"):
        records.EpisodeRecords.rewind(tmp_path)
    assert before == (tmp_path / records.LOG).read_bytes()
    ep = make_episode()
    try:
        with pytest.raises(records.RunModeError, match="handoff.json"):
            server.start_episode(ep, manifest, True)
    finally:
        ep.log.close()


def test_provider_override_requires_matching_model(tmp_path, monkeypatch):
    from tools import suite

    path = tmp_path / "run.yaml"
    path.write_text("model: {provider: codex, name: gpt-6.3-astra, effort: high}\n")
    argv = ["plan", "--config", str(path), "--provider", "claude_code"]
    with pytest.raises(SystemExit, match="2"):
        suite.main(argv)
    observed = []
    monkeypatch.setattr(suite, "plans", lambda args: observed.append((args.provider, args.model, args.effort)) or [])
    monkeypatch.setattr(suite, "launch", lambda *_: None)
    suite.main([*argv, "--model", "example"])
    assert observed == [("claude_code", "example", "auto")]


def test_runtime_fingerprint_covers_calibration_and_renderer(monkeypatch, tmp_path):
    from robocare.harness import runner
    from robocare.harness.agent import prompts

    monkeypatch.setattr(runner, "ROOT", str(tmp_path))
    guide = tmp_path / "benchmark/public.md"
    guide.parent.mkdir()
    guide.write_text("Manual")
    monkeypatch.setattr(prompts, "PUBLIC_MD", guide)

    def digest():
        return runner.code_version()["tree_sha"]

    for name in (
        "robocare/robots/g1/grip_table.json",
        "benchmark/s02/data/lights.json",
        "accelerators/lumen/RoboCareRenderer/Source/RoboCareRenderer/RoboCareCapture.cpp",
        "benchmark/s01/data/shape.npz",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"first")
        before = digest()
        path.write_bytes(b"changed")
        assert before != digest()
    previous = digest()
    cache = tmp_path / "accelerators/lumen/RoboCareRenderer/Saved"
    cache.mkdir()
    (cache / "cache.json").write_text("{}")
    assert previous == digest()


def test_recovery_rejects_conflicting_or_foreign_handoff(now, tmp_path):
    from robocare.harness import records

    manifest = tmp_path / records.MANIFEST
    manifest.write_text('{"episode":1}')
    timing.TaskClock(180, tmp_path).handoff()
    copy = tmp_path / timing.START_COPY
    assert copy.read_bytes() == (tmp_path / timing.START_FILE).read_bytes()
    manifest.write_text('{"episode":2}')
    with pytest.raises(ValueError, match="does not match"):
        timing.TaskClock(180, tmp_path)
    manifest.write_text('{"episode":1}')
    copy.write_text("{}")
    with pytest.raises(ValueError, match="Conflicting"):
        timing.TaskClock(180, tmp_path)


def test_code_timeout_is_per_call_and_cannot_extend_episode(tmp_path, monkeypatch):
    from robocare.harness import records, run_code
    from robocare.harness.episode import Episode
    from tests.recordings.test_record_episode import World, task

    calls = []

    def execute(code, work, seconds, *, robot):
        calls.append(seconds)
        return {"ok": True}

    monkeypatch.setattr(run_code, "run_code", execute)
    ep = Episode(task(), World(), records.EpisodeRecords(str(tmp_path)), timeout_s=800)
    try:
        ep.begin()
        for invalid in (0, -1, 601, True, None, "20"):
            assert not ep.robot_call("run_code", dict(code="pass", timeout_s=invalid))["result"]["ok"]
        for override in ({"timeout_s": 0.5}, {"timeout_s": 240}, {}, {"timeout_s": 600}):
            assert ep.robot_call("run_code", dict(code="pass", **override))["result"]["ok"]
        assert calls == [0.5, 240, 120, 600]
        monkeypatch.setattr(ep.clock, "remaining", lambda: 3.0)
        ep.robot_call("run_code", dict(code="pass", timeout_s=450))
        assert calls[-1] == 3
    finally:
        ep.log.close()
