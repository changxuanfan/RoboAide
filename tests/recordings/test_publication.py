"""A failed or concurrent write must never publish a partial plan or report."""

import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import yaml

from robocare.harness import batch, config, records
from robocare.harness.agent import serialization
from tools import suite


@pytest.mark.parametrize("failure", ["encode", "replace"])
def test_failed_update_preserves_previous_json(tmp_path, monkeypatch, failure):
    target = tmp_path / "record.json"
    first = {"temperature": "36 °C"}
    serialization.write_json(target, first)

    def fail(*_):
        raise OSError("publication failed")

    if failure == "replace":
        monkeypatch.setattr(serialization.os, "replace", fail)
    with pytest.raises(TypeError if failure == "encode" else OSError):
        serialization.write_json(target, dict(first, value=object() if failure == "encode" else 2))
    assert serialization.read_json(target) == first
    assert list(tmp_path.iterdir()) == [target]


def test_concurrent_planners_share_only_identical_files(tmp_path):
    plans = [dict(name="trial", threads=threads) for threads in [2, 4] * 8]
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(lambda plan: suite._save_plan(tmp_path, plan), plans))
    assert len(set(paths)) == len(list(tmp_path.iterdir())) == 2
    for path, plan in zip(paths, plans, strict=True):
        assert yaml.safe_load(path.read_text()) == plan


def test_recent_activity_ignores_damaged_and_incomplete_lines(tmp_path):
    journal = tmp_path / "log.jsonl"
    log = records.Log(journal)
    log.append(dict(k="call", tool="look", call=4, steps=1500))
    log.append(dict(k="call", steps=None))
    log.close()
    with journal.open("ab") as stream:
        stream.write(b'{"crc":"00000000","rec":{"k":"note","what":"bad"}}\n[]\n{"rec":')
    before = journal.read_bytes()
    assert suite._last_activity(journal) == "call 4 look, simulated 1.50s"
    assert journal.read_bytes() == before


def test_status_tolerates_a_partial_append_but_review_requires_repair(tmp_path, capsys):
    index = tmp_path / batch.INDEX
    index.write_bytes(b'{"name":')
    assert batch.check_index(tmp_path, [], mode="status") == {}
    assert "Resume to repair" in capsys.readouterr().out
    with pytest.raises(records.SealError, match="Incomplete"):
        batch.check_index(tmp_path, [], mode="review")
    assert index.read_bytes() == b'{"name":'


@pytest.mark.parametrize("issue", ["symlink", "unindexed", "bytes", "sha256", "type"])
def test_incomplete_inventory_never_produces_a_summary(tmp_path, monkeypatch, issue):
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    folder = tmp_path / "runs" / "trial"
    folder.mkdir(parents=True)
    ep = dict(task="s03-03", model="agent", episode=0, robot="g1")
    name = config.episode_name(ep)
    archive = folder / (name + ".tar")
    archive.write_bytes(b"x")
    index = folder / batch.INDEX
    row = dict(ep, name=name, state="finished", file=archive.name, bytes=1, sha256="a" * 64)
    if issue == "symlink":
        index.symlink_to(tmp_path / "missing")
    elif issue != "unindexed":
        row[issue] = None
        index.write_text(json.dumps([] if issue == "type" else row) + "\n")
    args = SimpleNamespace(action="review", summary=tmp_path / "summary.json", mark=None)
    with pytest.raises(ValueError, match="trial"):
        suite.report(args, [(dict(name="trial"), [ep])])
    assert not args.summary.exists()
    assert archive.read_bytes() == b"x"


@pytest.mark.parametrize("issue", ["broken", "link", "malformed", "segments"])
def test_resume_preserves_unreadable_frozen_plans(tmp_path, issue):
    cfg = config.validate(dict(name="demo", select={}, models=dict(m=dict(harness="codex"))), ["demo"], ["test"])
    target = tmp_path / "batch.json"
    if issue in ("link", "broken"):
        saved = tmp_path / "saved.json"
        if issue == "link":
            config.freeze(cfg, tmp_path)
            target.rename(saved)
        target.symlink_to(saved)
    else:
        target.write_text("[]" if issue == "malformed" else '{"machine": {}, "segments": null}')
    with pytest.raises(config.ConfigError, match="batch.json"):
        config.freeze(cfg, tmp_path)
    if issue in ("link", "broken"):
        assert target.is_symlink()
    else:
        assert "protocol" not in target.read_text()
