"""Launch gates and configuration. All paths and services are local fixtures."""

import json
import os
import socket
import sys
from types import SimpleNamespace

import pytest

from roboaide.harness import cli, config, records, runner


def test_original_batch_owns_interrupted_episode(tmp_path, monkeypatch):
    (tmp_path / records.MANIFEST).write_text(json.dumps({"scene": {"id": "s02"}, "retention": "minimal-batch"}))
    (tmp_path / runner.WORKSPACE).mkdir()
    (tmp_path / runner.WORKSPACE / "agent.json").write_text('{"kind":"codex","model":"demo"}')
    records.append_note(tmp_path, "model_session", id="synthetic")
    before = (tmp_path / records.LOG).read_bytes()
    monkeypatch.setattr(runner, "neutral_dir", lambda *a: pytest.fail("Touched the active workspace"))
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *a, **kw: pytest.fail("Started a new process"))
    with runner._episode_owner(tmp_path, batch_run=True):
        assert cli.main(["resume", str(tmp_path)]) == 2
        with pytest.raises(records.RunModeError, match="Another launcher"):
            runner.run_model_tool(tmp_path, resume=True, batch_run=True)
    with pytest.raises(records.RunModeError, match="original batch"):
        runner.run_model_tool(tmp_path, resume=True)
    assert (tmp_path / records.LOG).read_bytes() == before


def test_episode_lock_is_shared_by_direct_launchers(tmp_path):
    (tmp_path / records.MANIFEST).write_text('{"scene":{"id":"s02"}}')
    with runner._episode_owner(tmp_path):
        for start in (runner.run, runner.run_model_tool):
            with pytest.raises(records.RunModeError, match="Another launcher"):
                start(tmp_path, resume=True)
    with runner._episode_owner(tmp_path):
        pass


@pytest.mark.skipif(sys.platform != "linux", reason="Linux Unix socket peer identity")
def test_other_simulator_socket_is_rejected():
    address = "\0roboaide-test-" + os.urandom(8).hex()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(address)
        listener.listen()
        child = SimpleNamespace(pid=os.getpid() + 1, poll=lambda: None)
        with pytest.raises(records.RunModeError, match="another process"):
            runner._connect(address, child, wait_s=0.5)


def batch_config():
    return config.validate(
        dict(name="case", select={}, models=dict(a=dict(harness="codex", model="test"))), ["task"], ["tiago_dual"]
    )


@pytest.mark.parametrize("mode,other", [("own", "user"), ("user", "own")])
def test_freeze_guards_login_but_allows_other_machine_changes(tmp_path, mode, other):
    cfg = config.with_machine(batch_config(), {"model_home": mode})
    config.freeze(cfg, tmp_path)
    path = tmp_path / "batch.json"
    before = path.read_bytes()
    for check in (True, False):
        with pytest.raises(config.ConfigError, match="model_home"):
            config.freeze(config.with_machine(cfg, {"model_home": other}), tmp_path, check_only=check)
    assert path.read_bytes() == before
    config.freeze(config.with_machine(cfg, {"threads": 2}), tmp_path)


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan")])
def test_reject_bad_time_limits(value):
    cfg = batch_config()
    with pytest.raises(config.ConfigError, match="budget_h"):
        config.validate(
            dict(name="case", select={}, models=dict(a=dict(harness="codex", model="test")), dev=dict(budget_h=value)),
            ["task"],
            ["tiago_dual"],
        )
    with pytest.raises(config.ConfigError, match="wall_limit_h"):
        config.with_machine(cfg, {"wall_limit_h": value})
    with pytest.raises(ValueError, match="budgets"):
        runner.episode_budget(budget=dict(time_s=value))


def test_terminal_single_run_finalizes_under_lock_without_a_model(tmp_path, monkeypatch):
    manifest = {"scene": {"id": "s02"}, "retention": "minimal", "review": "video"}
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    records.write_result(tmp_path, dict(state="finished", recording={"review": "video"}))
    finalized = []

    def finish(folder):
        with pytest.raises(records.RunModeError, match="Another launcher"):
            with runner._episode_owner(folder, allow_finished=True):
                pass
        finalized.append(folder)

    monkeypatch.setattr(records, "finish", finish)
    assert runner.resume(tmp_path) == {"review": "video"}
    assert finalized == [tmp_path]
    manifest["retention"] = "minimal-batch"
    (tmp_path / records.MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(records.RunModeError, match="original batch"):
        runner.resume(tmp_path)
    assert finalized == [tmp_path]


def test_model_login_settings_do_not_reach_the_simulator(monkeypatch):
    keys = ("CODEX_HOME", "CLAUDE_CONFIG_DIR", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN")
    for name in keys:
        monkeypatch.setenv(name, "synthetic")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    env = runner._simulation_environment({"CUDA_VISIBLE_DEVICES": "3"})
    assert not set(keys).intersection(env)
    assert env["CUDA_VISIBLE_DEVICES"] == "3"


@pytest.mark.skipif(sys.platform != "linux", reason="Linux socket address size")
def test_long_tmpdir_keeps_a_private_bindable_socket(tmp_path, monkeypatch):
    import tempfile

    long_root = tmp_path / ("é" * 55)
    long_root.mkdir()
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(long_root))
    folder = runner.neutral_dir(tmp_path)
    path = os.path.join(folder, "s-" + "f" * 12)
    try:
        assert runner.neutral_dir(tmp_path) == folder
        assert not os.stat(folder).st_mode & 0o077
        with socket.socket(socket.AF_UNIX) as server:
            server.bind(path)
    finally:
        if os.path.exists(path):
            os.unlink(path)
        os.rmdir(folder)
