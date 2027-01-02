"""Editor selection, recovery and unpacking do not need a GPU or an Epic login."""

import io
import json
import os
import stat
import subprocess
import zipfile
from pathlib import Path

import pytest

from tools import unreal


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(unreal, "ROOT", tmp_path)
    monkeypatch.setattr(unreal, "LOCAL", tmp_path / ".runtime/unreal" / unreal.VERSION)
    monkeypatch.delenv("UE_EDITOR", raising=False)
    monkeypatch.setattr(unreal.shutil, "which", lambda binary: None)
    monkeypatch.setattr(unreal.sys, "stdin", io.StringIO())
    return tmp_path


def make_zip(path, prefix="", *, extra=None, minor=9):
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(prefix + "Engine/Build/Build.version", json.dumps(dict(MajorVersion=5, MinorVersion=minor)))
        z.writestr(prefix + "Engine/Build/InstalledBuild.txt", "")
        z.writestr(prefix + "Engine/Binaries/Linux/UnrealEditor.modules", '{"BuildId":"test"}')
        for name in (unreal.EDITOR.as_posix(), "Engine/Build/BatchFiles/Linux/Build.sh"):
            info = zipfile.ZipInfo(prefix + name)
            info.external_attr = 0o100755 << 16
            z.writestr(info, "#!/bin/sh\nexit 0\n")
        if extra:
            extra(z)
    return path


def add_link(z, name, target):
    info = zipfile.ZipInfo(name)
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    z.writestr(info, target)


@pytest.mark.parametrize("prefix", ["", "UE_5.9/"])
def test_zip_reuse_and_modes(checkout, prefix):
    def link(z):
        add_link(z, prefix + "Engine/Build/alias", "../Binaries/Linux/UnrealEditor")

    archive = make_zip(checkout / "local zip.zip", prefix, extra=link)
    expected = unreal.LOCAL / unreal.EDITOR
    assert unreal.select(None, archive, offline=True, accepted=False) == expected
    assert os.access(expected, os.X_OK)
    assert (unreal.LOCAL / "Engine/Build/alias").samefile(expected)
    original = expected.stat().st_ino
    assert unreal.install_zip(archive, unreal.LOCAL) == expected
    assert expected.stat().st_ino == original
    assert unreal.select(None, None, offline=True, accepted=False) == expected
    with pytest.raises(ValueError, match="Another installation"):
        unreal.install_zip(make_zip(checkout / "other.zip", minor=8), unreal.LOCAL)
    assert expected.stat().st_ino == original


@pytest.mark.parametrize(
    "extra",
    [
        lambda z: z.writestr("../outside", "bad"),
        lambda z: z.writestr("/absolute", "bad"),
        lambda z: add_link(z, "external", "/outside"),
        lambda z: add_link(z, "Engine/alias", "../../outside"),
        lambda z: z.writestr("Engine/alias/child", "file") or add_link(z, "Engine/alias", "Build"),
        lambda z: z.writestr("another/" + unreal.EDITOR.as_posix(), "bad"),
    ],
)
def test_bad_archive_never_published(checkout, extra):
    archive = make_zip(checkout / "invalid.zip", extra=extra)
    with pytest.raises((ValueError, OSError)):
        unreal.install_zip(archive, unreal.LOCAL)
    assert not unreal.LOCAL.exists()
    assert not (unreal.LOCAL.parent / "outside").exists()


def test_wrong_version_and_truncation(checkout):
    archive = make_zip(checkout / "version.zip", minor=8)
    with pytest.raises(ValueError, match="5.9"):
        unreal.install_zip(archive, unreal.LOCAL)
    archive.write_bytes(archive.read_bytes()[:-10])
    with pytest.raises(zipfile.BadZipFile):
        unreal.install_zip(archive, unreal.LOCAL)
    assert not unreal.LOCAL.exists()


def test_source_requires_consent_and_network(checkout):
    assert unreal.select(None, None, offline=False, accepted=True) == "source"
    with pytest.raises(ValueError, match="Offline"):
        unreal.select(None, None, offline=True, accepted=True)
    with pytest.raises(ValueError, match="accept-ue-eula"):
        unreal.select(None, None, offline=False, accepted=False)
    assert not unreal.LOCAL.exists()


def test_explicit_editor_beats_environment_and_zip_beats_cached(checkout, monkeypatch):
    a = unreal.install_zip(make_zip(checkout / "a.zip"), checkout / "A")
    b = unreal.install_zip(make_zip(checkout / "b.zip"), checkout / "B")
    monkeypatch.setenv("UE_EDITOR", str(a))
    assert unreal.select(checkout / "B", None, offline=True, accepted=False) == b
    assert unreal.select(None, None, offline=True, accepted=False) == a
    assert unreal.select(None, checkout / "b.zip", offline=True, accepted=False) == unreal.LOCAL / unreal.EDITOR
    assert a.is_file() and b.is_file()


def test_source_resume_and_revision_guard(checkout, monkeypatch):
    unreal.LOCAL.mkdir(parents=True)
    with pytest.raises(ValueError, match="Unrecognized"):
        unreal.source_editor(1)
    (unreal.LOCAL / ".robocare-source").write_text(unreal.REVISION)
    assert unreal.select(None, None, offline=False, accepted=True) == "source"
    monkeypatch.setattr(unreal.subprocess, "check_output", lambda *args, **kwargs: "wrong")
    with pytest.raises(ValueError, match="Expected Unreal"):
        unreal.source_editor(1)
    assert not (unreal.LOCAL / ".robocare-ready").exists()


@pytest.mark.parametrize(
    "flags",
    [
        ["--ue-dir"],
        ["--ue-zip", ""],
        ["--ue-dir", "a", "--ue-zip", "b"],
        ["--minimal", "--ue-dir", "a"],
        ["--check", "--install-system"],
    ],
)
def test_conflicting_options_rejected_before_install(flags):
    command = Path(__file__).resolve().parents[2] / "robocare.sh"
    result = subprocess.run([command, "setup", *flags], capture_output=True, text=True)
    assert result.returncode == 2 and "Usage" in result.stderr


def test_installed_editor_build_uses_engine_defaults(checkout, monkeypatch):
    from tools import setup_lumen

    unreal.install_zip(make_zip(checkout / "editor.zip"), unreal.LOCAL)
    calls = []
    monkeypatch.setattr(subprocess, "run", lambda args, **kwargs: calls.append(args))
    project = checkout / "RoboCareRenderer.uproject"
    setup_lumen.build_project(unreal.LOCAL / "Engine", project)
    assert len(calls) == 1
    assert f"-Project={project}" in calls[0] and "-NoEngineChanges" in calls[0]
    assert "-UsePrecompiled" not in calls[0] and "-Module=RoboCareRenderer" not in calls[0]


def test_interrupted_build_resumes_without_cloning_again(checkout, monkeypatch):
    calls = []

    def clone(args, *, check):
        assert args[:2] == ["git", "clone"] and check
        assert unreal.REMOTE in args and f"{unreal.VERSION}-release" in args
        args[-1].mkdir()
        calls.append("clone")

    def build(root, jobs):
        assert jobs == 3 and root == unreal.LOCAL
        calls.append("build")
        if calls.count("build") == 1:
            raise OSError("interrupted")
        unreal.unpack(make_zip(checkout / "editor.zip"), root)

    monkeypatch.setattr(subprocess, "run", clone)
    monkeypatch.setattr(unreal, "build_source", build)
    with pytest.raises(OSError, match="interrupted"):
        unreal.source_editor(3)
    assert not (unreal.LOCAL / ".robocare-ready").exists()
    assert unreal.select(None, None, offline=False, accepted=True) == "source"
    editor = unreal.source_editor(3)
    assert unreal.select(None, None, offline=True, accepted=False) == editor
    assert calls == ["clone", "build", "build"]
