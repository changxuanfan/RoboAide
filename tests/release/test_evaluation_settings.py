"""Public plan examples never launch a model."""

from pathlib import Path

import pytest
import yaml

from robocare import acceleration, cores
from robocare.harness import config, settings
from robocare.harness.agent.prompts import text
from tools import suite


def test_live_robot_manual():
    manual = text(
        "robot/manual",
        robot="RB-Y1",
        commands="move",
        cameras="head",
        depth="",
        odometry="wheel odometry",
        capabilities="arm",
    )
    assert "wheel odometry" in manual and "arm" in manual
    assert "pip install" not in manual and "internet" not in manual
    assert "ROBOT_DIR" in text("tools/run_code")


@pytest.mark.parametrize(
    "raw",
    [
        {"machine": {"threads": False}},
        {"machine": {"threads": 129}},
        {"machine": {"parallel": 0}},
        {"machine": {"gpu": []}},
        {"machine": {"gpu": [0, 0]}},
        {"machine": {"gpu": True}},
        {"render": {"realtime": "true"}},
        {"timeout_s": True},
        {"model": {"effort": 0}},
        {"debug": True},
        {"model": {"provider": "fake"}},
        {"recording": {"extra": True}},
        {"tasks": []},
        {"machine": None},
    ],
)
def test_invalid_config(raw):
    with pytest.raises(ValueError):
        settings.defaults(raw)


@pytest.mark.parametrize("total,parallel,expected", [(1, 1, 1), (6, 3, 2), (24, 4, 4), (2, 4, 1)])
def test_auto_threads(monkeypatch, total, parallel, expected):
    monkeypatch.setattr(cores, "cores", lambda **kw: total)
    assert acceleration.auto_threads(parallel) == expected
    assert acceleration.pool_helpers(expected) == expected - 1


def test_one_file_for_all_scenes(monkeypatch, tmp_path):
    plans = []
    monkeypatch.setattr(suite, "launch", lambda plan, args: plans.extend(plan))
    monkeypatch.setattr(suite.batch, "gpu_table", lambda: {0: (24, 24), 1: (24, 23)})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    path = tmp_path / "evaluation.yaml"
    raw = config.load_batch(Path(__file__).parents[2] / "docs/examples/evaluation.yaml")
    raw.update(model={"provider": "claude_code", "name": "claude-fable-5-2", "effort": "medium"})
    raw["machine"].update(parallel=2, gpu=[1, 0])
    path.write_text(yaml.safe_dump(raw))
    suite.main(["plan", "--config", str(path), "--timeout", "100", "--threads", "5", "--debug"])
    assert sum(len(eps) for _, eps in plans) == 120
    for batch, _ in plans:
        assert batch["machine"]["gpu"] == [1, 0]
        assert batch["machine"]["threads"] == 5
        assert batch["models"]["agent"]["harness"] == "claude_code"
        assert batch["timeout_s"] == 100
        assert batch["dev"]["debug"]


def test_legacy_protocol_needs_old_checkout(tmp_path):
    from unittest.mock import patch

    with patch.object(config, "load_frozen", return_value={}):
        (tmp_path / "batch.json").write_text("{}")
        with pytest.raises(config.ConfigError, match="original checkout"):
            config.freeze(dict(machine={}, dev={}), tmp_path)


def test_hardware_report_respects_gpu_mask(monkeypatch, tmp_path):
    from tools import doctor

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(doctor.batch, "gpu_table", lambda: {0: (24, 24), 1: (16, 15.8)})

    def adapter(gpu, env):
        assert gpu == env["CUDA_VISIBLE_DEVICES"] == "1"
        assert env["LD_LIBRARY_PATH"] == str(tmp_path / "lib1")
        assert env["XDG_DATA_DIRS"].split(":")[0] == str(tmp_path / "share")
        return 0

    (tmp_path / "lib1").mkdir()
    monkeypatch.setattr(doctor.lumen, "INSTALL", tmp_path)
    monkeypatch.setattr(doctor.lumen, "_vulkan_adapter", adapter)
    monkeypatch.setattr(doctor.lumen, "_request_lumen_rt", lambda gpu: gpu == "1")
    assert list(doctor.adapters()) == [
        dict(index=1, total_gib=16, free_gib=15.8, vulkan_adapter=0, estimated_slots=2, request_hardware_rt=True)
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert not list(doctor.adapters())


@pytest.mark.parametrize(
    "arguments", [[], ["--tasks", "pilot"], ["--provider", "claude_code", "--model", "test", "--effort", "medium"]]
)
def test_cli_without_yaml_has_concrete_defaults(monkeypatch, arguments):
    plans = []
    monkeypatch.setattr(suite, "launch", lambda plan, args: plans.extend(plan))
    monkeypatch.setattr(suite.batch, "gpu_table", lambda: {0: (16, 15), 1: (16, 15)})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    suite.main(["plan", *arguments])
    assert sum(len(eps) for _, eps in plans) == (1 if "pilot" in arguments else 120)
    for raw, _ in plans:
        assert raw["dev"]["debug"] is False
        assert raw["dev"]["realtime"] is False
        assert raw["timeout_s"] == (180 if "pilot" in arguments else 14400)
        assert raw["machine"]["parallel"] == 1
        assert raw["machine"]["gpu"] == [0]


def test_explicit_negative_overrides_yaml(monkeypatch, tmp_path):
    settings_file = tmp_path / "evaluation.yaml"
    settings_file.write_text("render: {realtime: true}\nrecording: {debug: true}\n")
    plans = []
    monkeypatch.setattr(suite, "launch", lambda plan, args: plans.extend(plan))
    monkeypatch.setattr(suite.batch, "gpu_table", lambda: {})
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    suite.main(["plan", "--config", str(settings_file), "--no-debug", "--no-realtime"])
    assert plans
    assert all(not raw["dev"]["debug"] and not raw["dev"]["realtime"] for raw, _ in plans)


def test_automatic_resume_reduces_slots_for_saved_cpu_load(monkeypatch):
    monkeypatch.setattr(suite, "resources", lambda args: ("auto", [3, 1], 2))
    monkeypatch.setattr(cores, "check_allocation", lambda *args, **kwargs: None)
    monkeypatch.setattr(suite.batch, "check_queue_resources", lambda queue, auto: 1 if auto else 2)
    argv = ["check", "--jobs", "auto", "--threads", "2"]
    parser = suite._parser({})
    args = parser.parse_args(argv)
    suite._validate_run(args, parser, argv)
    suite._validate_render(args, parser)
    for raw, _ in suite.plans(args):
        assert raw["machine"]["parallel"] == 1
        assert raw["machine"]["gpu"] == [3]
        assert raw["machine"]["threads"] == 2
