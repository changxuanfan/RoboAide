"""The installer can reuse native libraries only for their original Unreal build."""

import fcntl
import json
from pathlib import Path

import pytest

from tools import warmup


def version(engine):
    return {"format": "robocare-native-1", "engine": engine}


def build(folder, engine):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".build.lock").touch()
    warmup.lumen_bundle.record_revision(folder)
    (folder / "library.json").write_text(json.dumps(version(engine)))
    (folder / "scene").write_text(engine)
    return folder.stat().st_ino


@pytest.mark.parametrize("name", ["lumen-library", "lumen-rooms"])
def test_change_and_return(tmp_path, name):
    folder = tmp_path / name
    warmup.select_library(folder, version("a"))
    assert not folder.exists()
    a = build(folder, "a")
    warmup.select_library(folder, version("a"))
    assert folder.stat().st_ino == a and not (tmp_path / ".lumen-builds").exists()
    warmup.select_library(folder, version("b"))
    assert not folder.exists()
    b = build(folder, "b")
    for engine, inode in (("a", a), ("b", b), ("a", a)):
        warmup.select_library(folder, version(engine))
        assert folder.stat().st_ino == inode
        assert (folder / "scene").read_text() == engine


def test_restore_after_interruption(tmp_path):
    folder = tmp_path / "lumen-library"
    a = build(folder, "../../editor")
    warmup.select_library(folder, version("b"))
    assert not folder.exists()
    assert len(list((tmp_path / ".lumen-builds").iterdir())) == 1
    warmup.select_library(folder, version("../../editor"))
    assert folder.stat().st_ino == a


def test_busy_library_never_moved(tmp_path):
    folder = tmp_path / "lumen-library"
    a = build(folder, "a")
    with (folder / ".build.lock").open() as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            warmup.select_library(folder, version("b"))
    assert folder.stat().st_ino == a


@pytest.mark.parametrize("problem", ["manifest", "format", "duplicate", "symlink", "destination", "invalid"])
def test_unrecognized_input_or_destination_is_preserved(tmp_path, problem):
    folder = tmp_path / "lumen-library"
    build(folder, "a")
    warmup.select_library(folder, version("b"))
    saved = next((tmp_path / ".lumen-builds").iterdir())
    b = build(folder, "b")
    if problem == "manifest":
        (saved / "source.json").write_text("{}")
    elif problem == "format":
        (saved / "library.json").write_text('{"format":"other","engine":"a"}')
    elif problem == "duplicate":
        build(saved, "b")
        build(folder, "a")
    elif problem == "symlink":
        folder.rename(tmp_path / "linked")
        folder.symlink_to(tmp_path / "linked")
    elif problem == "destination":
        saved.rename(tmp_path / "linked")
        saved.symlink_to(tmp_path / "linked")
    else:
        (folder / "library.json").write_text("[]")
    with pytest.raises(ValueError):
        warmup.select_library(folder, version("a" if problem != "duplicate" else "b"))
    assert folder.stat().st_ino == b and saved.exists()


def test_failed_restore_rolls_back(tmp_path, monkeypatch):
    folder = tmp_path / "lumen-library"
    build(folder, "a")
    warmup.select_library(folder, version("b"))
    saved = next((tmp_path / ".lumen-builds").iterdir())
    b = build(folder, "b")
    rename = Path.rename

    def interrupted(path, target):
        if path == saved:
            raise OSError("interrupted")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        warmup.select_library(folder, version("a"))
    assert folder.stat().st_ino == b and saved.exists()
