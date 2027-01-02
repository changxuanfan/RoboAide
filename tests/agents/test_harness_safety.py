"""Local model-tool stubs. No external services, GPU or simulator needed."""

import sys

import pytest

from robocare.harness import batch, cli, runner
from robocare.harness.agent import model_tools


def test_no_model_invocation_on_task_dry_run(monkeypatch):
    from robocare import paths

    monkeypatch.setattr(paths, "configure_lumen_inputs", lambda *a: None)
    monkeypatch.setattr(paths, "LUMEN_ASSETS", None)
    seen = []

    def fake_run(*a, **kw):
        seen.append(a[1]["kind"])
        return "test", {"review": "video"}

    monkeypatch.setattr(runner, "run_task", fake_run)
    with pytest.raises(SystemExit, match="--dry-run requires a YAML batch"):
        cli.main(
            [
                "run",
                "benchmark/s02/tasks/s02-02",
                "--dry-run",
                "--robot-api",
                "anthropic",
                "--robot-model",
                "local-stub",
            ]
        )
    assert not seen


@pytest.mark.parametrize(
    "kind,home_var,binary", [("codex", "CODEX_HOME", "codex"), ("claude_code", "CLAUDE_CONFIG_DIR", "claude")]
)
@pytest.mark.parametrize("mode", ["user", "own"])
def test_login_and_run_use_same_environment(tmp_path, monkeypatch, kind, home_var, binary, mode):
    home = tmp_path / "account"
    monkeypatch.setenv(home_var, str(home))
    monkeypatch.setenv("UNRELATED_CONFIG_MARKER", "dummy")
    trace = tmp_path / "trace"
    tool = tmp_path / binary
    tool.write_text(f"""#!{sys.executable}
import os
with open({str(trace)!r}, "a") as stream:
    print(os.getenv({home_var!r}), int("UNRELATED_CONFIG_MARKER" in os.environ), file=stream)
""")
    tool.chmod(0o700)
    cfg = {
        "machine": {binary: str(tool), "model_home": mode, "cache_dir": str(tmp_path)},
        "select": {"models": ["stub"]},
        "models": {"stub": {"harness": kind}},
    }
    assert batch.preflight(cfg) == []
    env = model_tools.make({"kind": kind}, batch.tool_home(cfg, kind)).environment()
    expected_home = str(home if mode == "user" else tmp_path / "model_tools" / kind)
    observed = {"before": [line.split()[0] for line in trace.read_text().splitlines()], "after": env.get(home_var)}
    assert observed == {"before": [expected_home] * 2, "after": expected_home}
    assert trace.read_text().splitlines() == [expected_home + " 0"] * 2
    assert "UNRELATED_CONFIG_MARKER" not in env


def test_personal_relative_home_resolved_before_chdir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CODEX_HOME", "account")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "alt")
    codex = model_tools.Codex({})
    claude = model_tools.ClaudeCode({})
    monkeypatch.chdir(tmp_path.parent)
    assert codex.environment()["CODEX_HOME"] == str(tmp_path / "account")
    assert claude.environment()["CLAUDE_CONFIG_DIR"] == str(tmp_path / "alt")
    assert "CODEX_HOME" not in claude.environment()
    assert "CLAUDE_CONFIG_DIR" not in codex.environment()


def test_no_personal_login_in_isolated_or_agent_python(tmp_path, monkeypatch):
    from robocare.harness import run_code
    from robocare.harness.agent import jail

    monkeypatch.setenv("CODEX_HOME", "personal")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "personal")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "dummy")
    env = model_tools.ClaudeCode({}, str(tmp_path)).environment()
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in env
    assert "personal" not in env.values()
    assert "personal" not in jail.clean_env(str(tmp_path), "robot").values()
    monkeypatch.setattr(run_code, "CODE_ENV", str(tmp_path))
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin/python").touch()
    observed = []

    popen = run_code.subprocess.Popen

    def fake_worker(*a, **kw):
        import sys

        observed.append(kw["env"])
        return popen([sys.executable, "-I", "-c", "import sys; sys.stdin.read()"], **kw)

    monkeypatch.setattr(run_code.subprocess, "Popen", fake_worker)
    assert run_code.run_code("pass", str(tmp_path))["ok"]
    assert observed == [{}]


def test_claude_cannot_silently_fall_back_to_default_effort(tmp_path):
    tool = tmp_path / "claude"
    tool.write_text(f"""#!{sys.executable}
import sys
if sys.argv[1:] == ["--effort", "typo", "--version"]:
    print("Warning: Unknown --effort value 'typo', using default", file=sys.stderr)
""")
    tool.chmod(0o700)
    cfg = {
        "machine": {"claude": str(tool), "model_home": "user"},
        "select": {"models": ["a", "b"]},
        "models": {
            "a": {"harness": "claude_code", "effort": "medium"},
            "b": {"harness": "claude_code", "effort": "typo"},
        },
    }
    [(name, issue)] = batch.preflight(cfg)
    assert name == "claude_code" and "--effort" in issue and "typo" in issue
    cfg["models"]["b"]["effort"] = None
    assert batch.preflight(cfg) == []
