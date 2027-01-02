"""Launch gates and configuration. All paths and services are local fixtures."""

import json
import os
import socket
import sys
from types import SimpleNamespace

import pytest

from robocare.harness import cli, config, records, runner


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
    address = "\0robocare-test-" + os.urandom(8).hex()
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


def test_dry_run_checks_frozen_settings_before_probes_without_writing(tmp_path, monkeypatch, capsys):
    from robocare import acceleration
    from robocare.harness import batch

    runtime = acceleration.configure()
    raw = dict(
        name="case",
        scene="s01",
        select=dict(tasks=["s01-01"], robots=["tiago_dual"]),
        models=dict(a=dict(harness="codex", model="test")),
        dev=dict(images="mujoco"),
        machine=dict(runs_dir=str(tmp_path), threads=1),
        timeout_s=80,
    )
    path = tmp_path / "case.yaml"
    path.write_text(json.dumps(raw))
    folder = tmp_path / "case"
    probes = []
    monkeypatch.setattr(runner, "code_version", lambda: dict(tree_sha="build"))
    monkeypatch.setattr(batch, "check_inputs", lambda cfg: None)
    monkeypatch.setattr(cli, "_check_tools", lambda cfg: probes.append("tools"))
    monkeypatch.setattr(cli.paths, "LUMEN_ASSETS", None)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    def check(**kwargs):
        args = SimpleNamespace(task=str(path), dry_run=True, **kwargs)
        return cli.cmd_batch(args, prepare=lambda cfg: probes.append("prepare"))

    assert check() == 0
    assert not folder.exists()
    cfg = config.validate(raw, ["s01-01"], ["tiago_dual"])
    config.freeze(dict(cfg, runtime=runtime, engine=runtime["engine"]), folder, release="build")
    before = (folder / "batch.json").read_bytes()
    assert check() == 0
    assert probes == ["prepare", "tools"] * 2
    probes.clear()
    capsys.readouterr()
    assert check(timeout=20) == 2
    assert "timeout_s" in capsys.readouterr().out
    (ep,) = config.episodes(cfg)
    name = config.episode_name(ep)
    row = json.dumps(dict(ep, name=name, file=name + ".tar")) + "\n"
    index = folder / batch.INDEX
    index.write_text(row)
    assert check() == 2
    assert "missing indexed archive" in capsys.readouterr().out
    assert index.read_text() == row
    index.unlink()
    linked = folder / (name + ".tar")
    linked.symlink_to(tmp_path / "absent")
    assert check() == 2
    assert "regular batch file" in capsys.readouterr().out
    linked.unlink()
    monkeypatch.setattr(runner, "code_version", lambda: dict(tree_sha="other"))
    assert check() == 2
    assert "release" in capsys.readouterr().out
    assert not probes
    assert (folder / "batch.json").read_bytes() == before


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
    with pytest.raises(config.ConfigError, match="timeout_s"):
        config.validate(
            dict(name="case", select={}, models=dict(a=dict(harness="codex", model="test")), timeout_s=value),
            ["task"],
            ["tiago_dual"],
        )
    with pytest.raises(config.ConfigError, match="wall_limit_h"):
        config.with_machine(cfg, {"wall_limit_h": value})
    with pytest.raises(ValueError, match="timeout_s"):
        config.timeout_seconds(value)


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


def test_simulator_can_import_checkout_outside_project(tmp_path, monkeypatch):
    import subprocess

    from robocare import paths

    monkeypatch.delenv("PYTHONPATH", raising=False)
    result = subprocess.check_output(
        [
            sys.executable,
            "-BS",
            "-c",
            "import robocare, benchmark; print(robocare.__file__); print(benchmark.__file__)",
        ],
        env=runner._simulation_environment(),
        cwd=tmp_path,
        text=True,
    )
    assert result.splitlines() == [
        os.path.join(paths.PACKAGE, "__init__.py"),
        os.path.join(paths.BENCHMARK, "__init__.py"),
    ]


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


def test_public_defaults_and_explicit_client_effort():
    from robocare.catalog import ROOT
    from robocare.robots.interface import NAMES

    raw = dict(
        name="demo",
        models=dict(agent=dict(harness="codex")),
        dev=dict(profile="standard"),
        scene="s01",
        select=dict(tasks="primary"),
    )
    tasks = sorted(p.name for p in (ROOT / "s01/tasks").glob("s01-*"))
    cfg = config.validate(raw, tasks, NAMES)
    assert cfg["models"]["agent"] == dict(harness="codex", model="gpt-6.3-astra", effort="high")
    from robocare.acceleration import auto_threads

    assert cfg["machine"]["threads"] == auto_threads(1)
    assert cfg["timeout_s"] == 14400
    for effort, expected in ((None, None), (" ", None), ("auto", None), (" medium ", "medium")):
        raw["models"]["agent"]["effort"] = effort
        assert config.validate(raw, tasks, NAMES)["models"]["agent"]["effort"] == expected


@pytest.mark.parametrize(
    "bad,where",
    [
        (dict(dev=dict(profile="missing")), "dev.profile"),
        (dict(machine=dict(threads=1000000)), "machine.threads"),
        (dict(models=dict(agent=dict(harness="codex", effort="undefined"))), "models.agent.effort"),
        (dict(models=dict(agent=dict(harness="codex", effort=True))), "models.agent.effort"),
        (dict(models=dict(agent=dict(harness="codex", model="   "))), "models.agent.model"),
        (dict(select=dict(tasks="all", robots="all", models="all", episodes=0)), "select.episodes"),
    ],
)
def test_invalid_experiment_options(bad, where):
    raw = dict(
        name="demo",
        models=dict(agent=dict(harness="codex")),
        dev=dict(profile="standard"),
        select=dict(tasks="all", robots="all", models="all", episodes=1),
    )
    config.validate(raw, ["t"], ["g1"])  # only the change below is wrong
    with pytest.raises(config.ConfigError) as caught:
        config.validate({**raw, **bad}, ["t"], ["g1"])
    assert [place for place, _ in caught.value.problems] == [where]
