"""Public launch and review boundaries. No external calls."""
import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from roboaide.harness import cli, config, runner
from tools import suite


def test_chat_never_inherits_the_anthropic_key(monkeypatch):
    launch = Mock(return_value=("episode", {"review": "video"}))
    monkeypatch.setattr(runner, "run_task", launch)
    monkeypatch.setattr(cli.paths, "configure_lumen_inputs", lambda *_: None)
    monkeypatch.setattr(cli.paths, "LUMEN_ASSETS", None)
    request = ["run", "example", "--robot-model", "local", "--robot-api", "chat"]
    assert cli.main(request) == 0
    assert launch.call_args.args[1]["api_key_env"] == "OPENAI_API_KEY"
    request += ["--robot-url", "https://example.invalid"]
    with pytest.raises(SystemExit, match="robot-key-env"):
        cli.main(request)
    launch.assert_called_once()
    assert cli.main(request + ["--robot-key-env", "CUSTOM_TOKEN"]) == 0
    assert launch.call_args.args[1]["api_key_env"] == "CUSTOM_TOKEN"


def test_partial_resume_never_expands_an_unknown_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    launch = Mock()
    monkeypatch.setattr(suite.subprocess, "run", launch)
    folder = tmp_path / "runs" / "test-s03"
    folder.mkdir(parents=True)
    (folder / "batch.json").write_text("{}")
    plan = [(dict(name="test-" + name), []) for name in suite.SCENES]
    with pytest.raises(SystemExit, match="unstarted"):
        suite.launch(plan, SimpleNamespace(action="resume"))
    launch.assert_not_called()


def test_review_checks_archive_identity_even_with_valid_digest(tmp_path, monkeypatch):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    folder = tmp_path / "runs" / "trial"
    folder.mkdir(parents=True)
    raw = dict(name="trial", scene="s03", models=dict(agent=dict(harness="codex", model="mock")), dev={})
    frozen = dict(models=dict(agent=dict(harness="codex", model="mock", effort=None)), dev={})
    (folder / "batch.json").write_text(json.dumps(frozen))
    ep = dict(task="s03-03", model="agent", episode=0, robot="g1")
    name = config.episode_name(ep)
    archive = folder / (name + ".tar")
    archive.write_bytes(b"example")
    row = dict(ep, file=archive.name, name=name, state="finished", bytes=7, sha256=hashlib.sha256(b"example").hexdigest())
    (folder / "index.jsonl").write_text(json.dumps(row) + "\n")
    digest, _ = suite.sha_tree(suite.catalog.ROOT / "s03/tasks/s03-03")
    m = dict(task=dict(id="s03-s03-03", hashes=dict(task=digest)), run_id=name,
             agents=dict(robot=dict(kind="codex", model="mock")), scene=dict(options=dict(robot="g1")),
             randomization=dict(episode=0))
    monkeypatch.setattr(suite.records, "read_json_member", lambda *_: m)
    plan = [(raw, [ep])]
    assert list(suite.inventory(plan, verify=True)) == [(archive, row)]
    m["run_id"] = "foreign"
    with pytest.raises(ValueError, match="identity mismatch"):
        list(suite.inventory(plan, verify=True))
    m["run_id"] = name
    for part, key, replacement in (("agents", "robot", dict(kind="codex", model="other")),
                                   ("agents", "robot", dict(kind="other", model="mock")),
                                   ("agents", "robot", dict(kind="codex", model="mock", effort="high")),
                                   ("task", "hashes", dict(task="older")),
                                   ("task", "id", "s03-s03-07"), ("randomization", "episode", 1),
                                   ("scene", "options", dict(robot="rby1a"))):
        original = m[part][key]
        m[part][key] = replacement
        with pytest.raises(ValueError, match="identity mismatch"):
            list(suite.inventory(plan, verify=True))
        m[part][key] = original
    (folder / "index.jsonl").write_text(json.dumps(dict(row, task="s03-07")) + "\n")
    with pytest.raises(ValueError, match="Index identity mismatch"):
        list(suite.inventory(plan, verify=True))
