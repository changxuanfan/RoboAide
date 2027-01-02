"""Public launch and review boundaries. No external calls."""

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from robocare.harness import cli, config, runner
from tools import suite


def test_chat_never_inherits_the_anthropic_key(monkeypatch):
    launch = Mock(return_value=("episode", {"review": "video"}))
    monkeypatch.setattr(runner, "run_task", launch)
    monkeypatch.setattr(cli.paths, "configure_lumen_inputs", lambda *_: None)
    monkeypatch.setattr(cli.paths, "LUMEN_ASSETS", None)
    request = ["run", "example", "--robot-model", "local", "--robot-api", "chat"]
    with pytest.raises(SystemExit, match="robot-url"):
        cli.main(request)
    request += ["--robot-url", "https://example.invalid"]
    with pytest.raises(SystemExit, match="robot-key-env"):
        cli.main(request)
    with pytest.raises(SystemExit, match="effort"):
        cli.main(request + ["--robot-key-env", "CUSTOM_TOKEN", "--effort", "high"])
    launch.assert_not_called()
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
    frozen = dict(
        name="trial",
        scene="s03",
        models=dict(agent=dict(harness="codex", model="mock", effort=None)),
        dev={},
        formal=False,
        machine={},
        timeout_s=1234,
        release="frozen",
        runtime={"engine": "rm"},
    )
    (folder / "batch.json").write_text(json.dumps(frozen))
    ep = dict(task="s03-03", model="agent", episode=0, robot="g1")
    name = config.episode_name(ep)
    archive = folder / (name + ".tar")
    archive.write_bytes(b"example")
    row = dict(
        ep, file=archive.name, name=name, state="finished", bytes=7, sha256=hashlib.sha256(b"example").hexdigest()
    )
    (folder / "index.jsonl").write_text(json.dumps(row) + "\n")
    from robocare.harness.task import Task

    task = Task(str(suite.catalog.ROOT / "s03/tasks/s03-03"))
    digest = task.hashes()["task"]
    m = dict(
        task=dict(id="s03-s03-03", hashes=dict(task=digest), calibration=task.calibration),
        run_id=name,
        agents=dict(robot=dict(kind="codex", model="mock")),
        scene=dict(id="s03", options=dict(robot="g1", images="lumen", realtime=False, full_home=True)),
        randomization=runner.realize(task, 0),
        formal=False,
        config={"overrides": {}},
        timeout_s=1234,
        tool_profile="standard",
        code={"tree_sha": "frozen"},
        runtime={"engine": "rm"},
    )
    monkeypatch.setattr(suite.records, "read_json_member", lambda *_: m)
    plan = [(raw, [ep])]
    assert list(suite.inventory(plan, verify=True)) == [(archive, row)]
    m["timeout_s"] = 1235
    with pytest.raises(ValueError, match="identity mismatch"):
        list(suite.inventory(plan, verify=True))
    m["timeout_s"] = 1234
    m["run_id"] = "foreign"
    with pytest.raises(ValueError, match="identity mismatch"):
        list(suite.inventory(plan, verify=True))
    m["run_id"] = name
    for part, key, replacement in (
        ("agents", "robot", dict(kind="codex", model="other")),
        ("agents", "robot", dict(kind="other", model="mock")),
        ("agents", "robot", dict(kind="codex", model="mock", effort="high")),
        ("task", "hashes", dict(task="older")),
        ("task", "id", "s03-s03-07"),
        ("randomization", "episode", 1),
        ("scene", "options", dict(robot="rby1a")),
        ("scene", "options", dict(m["scene"]["options"], full_home=False)),
        ("code", "tree_sha", "unrelated"),
        ("runtime", "engine", "official"),
    ):
        original = m[part][key]
        m[part][key] = replacement
        with pytest.raises(ValueError, match="identity mismatch"):
            list(suite.inventory(plan, verify=True))
        m[part][key] = original
    (folder / "index.jsonl").write_text(json.dumps(dict(row, task="s03-07")) + "\n")
    with pytest.raises(ValueError, match="Index identity mismatch"):
        list(suite.inventory(plan, verify=True))


def test_review_summary_counts_missing_episodes_and_excludes_private_text(tmp_path, monkeypatch):
    path = tmp_path / "episode.tar"
    row = dict(task="s01-01", robot="g1", terminated="done", sha256="a" * 64, bytes=123)
    args = SimpleNamespace(action="review", mark=None, summary=tmp_path / "summary.json")
    plan = [({}, [dict(task="s01-01"), dict(task="s01-02")])]
    info = dict(
        terminated="done",
        motion=dict(frames=8),
        perf={},
        tools={},
        timing={},
        model_usage=None,
        protocol=None,
        conditions=dict(release="build", timeout_s=111, engine="rm", full_home=True),
        recovery={},
        bytes={},
        private_text="agent message",
    )
    monkeypatch.setattr(suite, "inventory", lambda *a, **kw: [(path, row)])
    monkeypatch.setattr(suite.review, "inspect", lambda _: info)
    monkeypatch.setattr(suite.records, "records", lambda *_: [])
    suite.report(args, plan)
    text = args.summary.read_text()
    data = json.loads(text)
    assert data["selected"] == 2 and data["recorded"] == 1 and data["reviewed"] == 0
    assert data["termination"] == {"done": 1} and data["episodes"][0]["frames"] == 8
    assert data["episodes"][0]["conditions"] == info["conditions"]
    assert "agent message" not in text and "success" not in text
    with pytest.raises(FileExistsError):
        suite.report(args, plan)
    assert args.summary.read_text() == text
    args.summary = tmp_path / "untrusted.json"
    row["terminated"] = "timeout"
    with pytest.raises(ValueError, match="Termination mismatch"):
        suite.report(args, plan)
    assert not args.summary.exists()


@pytest.mark.parametrize("action", ["run", "resume"])
def test_select_engine_before_importing_the_renderer(monkeypatch, action):
    events = []
    monkeypatch.setattr(suite.acceleration, "configure", lambda name: events.append(name))

    def renderer(*args):
        events.append("renderer")
        return False, True

    monkeypatch.setattr(suite, "_lumen_inputs", renderer)
    monkeypatch.setattr(suite, "check_sources", lambda folder, **kw: events.append("assets"))
    monkeypatch.setattr(suite, "plans", lambda args: [])
    monkeypatch.setattr(suite, "launch", lambda *args: events.append("launch"))
    suite.main([action, "--live"])
    assert events == ["rm", "renderer", "assets", "launch"]


@pytest.mark.parametrize("action", ["run", "resume"])
@pytest.mark.parametrize("cache_flags", [[], ["--no-lumen-cache"]])
def test_live_source_check_without_published_library(tmp_path, monkeypatch, action, cache_flags):
    from robocare.harness import fetch

    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite.acceleration, "configure", Mock())
    monkeypatch.setattr(suite, "_validate_library", Mock())
    monkeypatch.setattr(suite, "launch", Mock())
    monkeypatch.setattr(fetch, "check_manifest", Mock(return_value=[("assets/object", "wrong checksum")]))
    with pytest.raises(SystemExit, match="Asset source mismatch"):
        suite.main([action, "--live", *cache_flags])
    fetch.check_manifest.assert_called_once_with()
    suite.launch.assert_not_called()


def test_yaml_live_checks_assets_before_tools(tmp_path, monkeypatch):
    from robocare.harness import fetch

    file = tmp_path / "batch.yaml"
    file.write_text(
        "name: tiny\nscene: s02\ndev: {profile: standard}\nselect: {tasks: primary}\nmodels: {demo: {harness: codex}}\n"
    )
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite, "_validate_library", Mock())
    monkeypatch.setattr(suite.batch, "lumen_cards", Mock(return_value=[0]))
    monkeypatch.setattr(suite.batch, "check_queue_resources", Mock())
    monkeypatch.setattr(suite.batch.cores_, "check_allocation", Mock())
    monkeypatch.setattr(suite, "check_model", Mock())
    monkeypatch.setattr(suite.batch, "run", Mock())
    monkeypatch.setattr(fetch, "check_manifest", Mock(return_value=[("assets/object", "wrong checksum")]))
    with pytest.raises(SystemExit) as stop:
        suite.main(["run", "--config", str(file), "--live", "--no-lumen-cache"])
    assert stop.value.code == 2
    fetch.check_manifest.assert_called_once_with()
    suite.check_model.assert_not_called()
    suite.batch.run.assert_not_called()


@pytest.mark.parametrize("levels", [["medium", "high"], [{"effort": "high"}]])
def test_account_effort_validation(monkeypatch, levels):
    from robocare.harness.agent.model_tools import Codex

    entry = {"slug": "demo", "supported_reasoning_levels": levels}
    monkeypatch.setattr(Codex, "read_catalog", Mock(return_value={"models": [entry]}))
    args = SimpleNamespace(model="demo", effort="hig", isolated=False)
    with pytest.raises(ValueError, match="does not support effort"):
        suite.check_model(args)
    for args.effort in ["high", " auto ", "", None]:
        suite.check_model(args)
    del entry["supported_reasoning_levels"]
    args.effort = "medium"
    suite.check_model(args)
    args.model = "other"
    with pytest.raises(ValueError, match="absent"):
        suite.check_model(args)


def test_batch_yaml_uses_installed_lumen_and_physical_gpu_ids(tmp_path, monkeypatch):
    from robocare import paths
    from robocare.render import lumen, lumen_bundle

    library = tmp_path / "out/lumen-library"
    library.mkdir(parents=True)
    (library / "library.json").write_text("{}")
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(paths, "LUMEN_ASSETS", None)
    monkeypatch.setattr(paths, "NO_LUMEN_CACHE", False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(suite.batch, "gpu_table", lambda: {0: (24, 18), 1: (24, 17)})
    monkeypatch.setattr(suite.batch.cores_, "check_allocation", Mock())
    monkeypatch.setattr(suite.batch, "check_inputs", Mock())
    monkeypatch.setattr(suite, "check_model", Mock())
    monkeypatch.setattr(suite.subprocess, "run", Mock())
    monkeypatch.setattr(cli, "_check_tools", Mock())
    for module, name in [
        (lumen, "installation"),
        (lumen_bundle, "check_native"),
        (lumen_bundle, "check"),
        (suite, "check_sources"),
    ]:
        monkeypatch.setattr(module, name, Mock())
    file = tmp_path / "batch.yaml"

    def check(gpu, *extra, home=True):
        file.write_text(
            "name: tiny\nscene: s02\nselect: {tasks: primary}\nmodels: {demo: {harness: codex}}\n"
            f"dev: {{profile: standard, full_home: {str(home).lower()}}}\n"
            f"machine: {{gpu: {gpu}, parallel: 2}}\n"
        )
        with pytest.raises(SystemExit) as stop:
            suite.main(["check", "--config", str(file), *extra])
        return stop.value.code

    assert check("auto") == 0
    assert paths.LUMEN_ASSETS == library
    lumen_bundle.check_native.assert_called_once_with(library)
    suite.subprocess.run.assert_any_call(["bash", "tools/setup.sh", "--check"], check=True)
    suite.check_sources.assert_not_called()
    assert suite.check_model.call_args.args[0].effort == config.SUITE_EFFORT
    cfg = suite.batch.check_inputs.call_args.args[0]
    assert cfg["machine"]["gpu"] == [0, 1]
    assert check(0, "--lumen-assets", str(library)) == 0
    assert suite.batch.check_inputs.call_args.args[0]["machine"]["gpu"] == [0, 0]
    rooms = tmp_path / "out/lumen-rooms"
    rooms.mkdir()
    (rooms / "library.json").write_text("{}")
    assert check("auto", home=False) == 0
    assert paths.LUMEN_ASSETS == rooms
    assert check(999) != 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert check(0) != 0
    assert check("auto", "--no-lumen-cache") == 0
    assert paths.LUMEN_ASSETS is None and paths.NO_LUMEN_CACHE
    monkeypatch.setattr(suite.batch, "gpu_table", lambda: {1: (16, 12)})
    assert check("[1,1]") != 0
    assert check("auto") != 0


@pytest.mark.parametrize("flags,dirname", [([], "lumen-library"), (["--single-room"], "lumen-rooms")])
def test_prepare_and_run_use_the_same_library_for_each_layout(tmp_path, monkeypatch, flags, dirname):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    parser = suite._parser({})
    for extra, target in [([], tmp_path / "out" / dirname), ([str(tmp_path)], tmp_path)]:
        args = parser.parse_args(["prepare-lumen", *flags, "--native", *extra])
        suite._validate_render(args, parser)
        assert args.native == target
    library = tmp_path / "out" / dirname
    library.mkdir(parents=True)
    (library / "library.json").write_text("{}")
    run = parser.parse_args(["run", "--live", *flags])
    suite._library(run, parser, enabled=True)
    assert run.lumen_assets == library


@pytest.mark.parametrize("home,directory", [(False, "lumen-rooms"), (True, "lumen-library")])
def test_single_archive_render_discovers_the_recorded_layout(tmp_path, monkeypatch, home, directory):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    for name in ("lumen-rooms", "lumen-library"):
        root = tmp_path / "out" / name
        root.mkdir(parents=True)
        (root / "library.json").write_text("{}")
    recording = tmp_path / "one.tar"
    recording.touch()
    inspect = Mock(return_value={"terminated": "done", "conditions": {"full_home": home}})
    monkeypatch.setattr(suite.review, "inspect", inspect)
    monkeypatch.setattr(suite, "_validate_library", Mock())
    monkeypatch.setattr(suite, "check_sources", Mock())
    monkeypatch.setattr(suite, "export", Mock())
    suite.main(["render", "--recording", str(recording)])
    assert suite.export.call_args.args[0].lumen_assets == tmp_path / "out" / directory
    inspect.assert_called_once_with(str(recording))
