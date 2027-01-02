"""Synchronized model trials. No editor, network, simulation or model credits."""

import json
import time

import pytest

from robocare import paths
from robocare.harness import batch, review
from robocare.harness.agent.model_tools import Codex
from robocare.render import lumen
from tools import benchmark_load, suite


@pytest.fixture
def trial(tmp_path, monkeypatch):
    (tmp_path / "benchmark").symlink_to(suite.ROOT / "benchmark", target_is_directory=True)
    monkeypatch.setattr(benchmark_load, "ROOT", tmp_path)
    monkeypatch.setattr(benchmark_load.acceleration, "configure", lambda _: None)
    monkeypatch.setattr(suite, "resources", lambda _: ("auto", [0, 1], 2))
    monkeypatch.setattr(suite, "check_sources", lambda library: None)
    monkeypatch.setattr(Codex, "read_catalog", lambda self, binary: {"models": [{"slug": suite.MODEL}]})
    monkeypatch.setattr(lumen, "installation", lambda: None)
    monkeypatch.setattr(paths, "configure_lumen_inputs", lambda *_: None)
    monkeypatch.setattr(batch, "preflight", lambda _: [])
    monkeypatch.setattr(batch, "check_inputs", lambda _: None)
    monkeypatch.setattr(review, "inspect", lambda _: {"motion": {"frames": 20}})
    return ["--name", "trial", "--tasks", "S01-14", "H04-01", "--seconds", "120"]


def test_trial_needs_opt_in(trial, monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "run", lambda *_a, **_kw: pytest.fail("Unexpected live run"))
    benchmark_load.main(trial)
    assert not (tmp_path / "runs").exists()


def test_trial_waits_then_spaces_launches(trial, tmp_path, monkeypatch):
    ready = set()
    starts = []

    def fake(cfg, tasks, launch):
        ready.add(cfg["name"])
        with launch():
            assert len(ready) == 2
            assert cfg["timeout_s"] == 120
            starts.append(time.monotonic())
        path = tmp_path / cfg["name"]
        path.mkdir()
        (path / "trial.tar").touch()
        (path / batch.INDEX).write_text('{"terminated":"timeout"}\n')
        return dict(folder=path, sealed=1)

    monkeypatch.setattr(batch, "run", fake)
    benchmark_load.main([*trial, "--live"])
    rows = json.loads((tmp_path / "runs/trial/summary.json").read_text())
    assert [row["gpu"] for row in rows] == [0, 1]
    assert starts[1] - starts[0] >= 1.0


def test_prewarm_failure_stops_peers(trial, monkeypatch):
    def fake(cfg, tasks, launch):
        if cfg["scene"] == "home":
            raise RuntimeError("camera failed")
        with launch():
            pytest.fail("Launched a model despite failed prewarm")

    monkeypatch.setattr(batch, "run", fake)
    with pytest.raises(RuntimeError):
        benchmark_load.main([*trial, "--live"])


def test_trial_never_skips_source_checks(trial, monkeypatch, tmp_path):
    def reject(library):
        assert library is None
        raise ValueError("Asset source mismatch")

    monkeypatch.setattr(suite, "check_sources", reject)
    with pytest.raises(ValueError, match="Asset source mismatch"):
        benchmark_load.main([*trial, "--live", "--no-lumen-cache"])
    assert not (tmp_path / "runs").exists()
