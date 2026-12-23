"""Check the installer without downloading a pack, logging in or invoking an editor."""

import hashlib
import io
import json
import shutil
import subprocess
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest

from roboaide.harness import fetch
from tools import setup_lumen


def digest(data):
    return hashlib.sha256(data).hexdigest()


def test_short_shard_retries_before_publishing_and_reuses_cache(tmp_path, monkeypatch):
    payload = b"complete"
    shard = dict(file="archive", bytes=len(payload), sha256=digest(payload))
    monkeypatch.setattr(fetch, "DOWNLOADS", str(tmp_path))
    monkeypatch.setattr(fetch, "release", lambda: {"version": "test"})
    monkeypatch.setattr(fetch.time, "sleep", lambda _: None)
    download = Mock(side_effect=[io.BytesIO(b"short"), io.BytesIO(payload)])
    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    for _ in range(2):
        local = fetch._shard_file("https://example.invalid", shard, print)
        assert Path(local).read_bytes() == payload
    assert download.call_count == 2


@pytest.mark.parametrize("body", [b"corrupt!", b"too many bytes"])
def test_rejected_download_preserves_existing_file(tmp_path, monkeypatch, body):
    path = tmp_path / "input"
    path.write_bytes(b"original")
    download = Mock(return_value=io.BytesIO(body))
    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    with pytest.raises(ValueError):
        fetch._download("https://example.invalid", path, digest(b"expected"), print, size=8)
    assert download.call_count == 1
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def test_permanent_http_error_is_not_retried(tmp_path, monkeypatch):
    url = "https://example.invalid"
    download = Mock(side_effect=urllib.error.HTTPError(url, 404, "missing", {}, None))
    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    with pytest.raises(urllib.error.HTTPError):
        fetch._download(url, tmp_path / "shard", digest(b"expected"), print)
    assert download.call_count == 1
    assert not list(tmp_path.iterdir())


def test_local_shard_must_match_without_network_access(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda *a, **kw: pytest.fail("unexpected download"))
    (tmp_path / "shard").write_bytes(b"old")
    shard = dict(file="shard", bytes=3, sha256=digest(b"new"))
    with pytest.raises(ValueError, match="SHA-256"):
        fetch._shard_file(str(tmp_path), shard, print)
    (tmp_path / "shard").write_bytes(b"new")
    assert Path(fetch._shard_file(str(tmp_path), shard, print)) == tmp_path / "shard"


@pytest.mark.skipif(not shutil.which("git"), reason="system git required")
def test_sparse_robot_install_is_atomic_and_preserves_licences(tmp_path, monkeypatch):
    upstream = tmp_path / "upstream"
    model = upstream / "robot"
    (model / "policy").mkdir(parents=True)
    (upstream / "LICENSE").write_text("terms")
    (model / "policy/NVIDIA Open Model License").write_text("terms")
    (model / "policy/run.onnx").write_text("version https://git-lfs.github.com/spec/v1\n")
    (model / "optional.png").write_bytes(b"extra")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=upstream, text=True).strip()

    git("init", "-q")
    git("add", ".")
    git("-c", "user.name=Fixture", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    source = dict(url=str(upstream), commit=git("rev-parse", "HEAD"), folders=["robot"],
                  files={"robot/policy/run.onnx": digest(b"weights")}, licence="terms")
    destination = tmp_path / "robot"
    download = Mock(side_effect=[io.BytesIO(b"wrong"), io.BytesIO(b"weights")])
    monkeypatch.setattr(fetch.urllib.request, "urlopen", download)
    assert fetch.fetch_source("robot", source, destination)
    assert not destination.exists()
    assert not fetch.fetch_source("robot", source, destination)
    assert not fetch.fetch_source("robot", source, destination)
    assert download.call_count == 2
    assert (destination / "LICENSE").read_text() == "terms"
    assert (destination / "robot/policy/NVIDIA Open Model License").read_text() == "terms"
    assert not (destination / ".git").exists()
    assert not (destination / "robot/optional.png").exists()
    (destination / "robot/policy/run.onnx").write_bytes(b"local edit")
    assert fetch.fetch_source("robot", source, destination)
    assert (destination / "robot/policy/run.onnx").read_bytes() == b"local edit"


@pytest.fixture
def engine(tmp_path, monkeypatch):
    root = tmp_path / "Engine"
    (root / "Build/BatchFiles/Linux").mkdir(parents=True)
    (root / "Build/Build.version").write_text(json.dumps(dict(MajorVersion=5, MinorVersion=9)))
    (root / "Binaries/Linux").mkdir(parents=True)
    for file in ("Build/BatchFiles/Linux/Build.sh", "Binaries/Linux/UnrealEditor"):
        (root / file).touch(mode=0o700)
    (root / "Binaries/Linux/UnrealEditor.modules").write_text(json.dumps(dict(BuildId="host")))
    monkeypatch.setattr(setup_lumen, "ROOT", tmp_path)
    return root


@pytest.mark.parametrize("installed", [True, False])
def test_bridge_uses_existing_engine_binaries(engine, tmp_path, monkeypatch, installed):
    if installed:
        (engine / "Build/InstalledBuild.txt").touch()
    project = tmp_path / "RaFrame/RaFrame.uproject"
    metadata = project.parent / "Intermediate/Build/Linux/x64/RaFrameEditor/Development/TargetMetadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text(json.dumps(dict(ProjectFile=str(project), Version=None)))
    build = Mock()
    monkeypatch.setattr(setup_lumen.subprocess, "run", build)
    setup_lumen.build_project(engine, project)
    calls = [call.args[0] for call in build.call_args_list]
    assert "-NoEngineChanges" in calls[0]
    if installed:
        assert len(calls) == 1
    else:
        assert "-UsePrecompiled" in calls[0] and "-Module=RaFrame" in calls[0]
        assert "-Mode=WriteMetadata" in calls[1] and f"-Input={metadata}" in calls[1]


def test_bridge_build_avoids_case_collisions_and_keeps_only_runtime_files(engine, tmp_path, monkeypatch):
    # The engine's project lookup can select the lowercase sibling on Linux.
    checkout = tmp_path / "RoboAide"
    (tmp_path / "roboaide").mkdir()
    monkeypatch.setattr(setup_lumen, "ROOT", checkout)
    staged = []

    def build(engine, project):
        assert not project.is_relative_to(checkout)
        staged.append(project)
        binary = project.parent / "Binaries/Linux"
        binary.mkdir(parents=True)
        (project.parent / "Intermediate").mkdir()
        (binary / "module.so").write_bytes(b"bridge")
        (binary / "UnrealEditor.modules").write_text(json.dumps(dict(BuildId="host", Modules={"RaFrame": "module.so"})))

    monkeypatch.setattr(setup_lumen, "build_project", build)
    setup_lumen.install(engine / "Binaries/Linux/UnrealEditor")
    project = (checkout / ".cache/unreal/RaFrame.uproject").resolve(strict=True)
    assert not staged[0].exists()
    assert project.is_relative_to(checkout)
    assert (project.parent / "Binaries/Linux/module.so").read_bytes() == b"bridge"
    assert not (project.parent / "Intermediate").exists()


def test_bridge_prebuilt_validation_precedes_link_updates(engine, tmp_path):
    editor = engine / "Binaries/Linux/UnrealEditor"
    project = tmp_path / "project/RaFrame.uproject"
    shutil.copytree(setup_lumen.SOURCE, project.parent)
    binary = project.parent / "Binaries/Linux"
    binary.mkdir(parents=True)
    (binary / "module.so").touch()
    modules = binary / "UnrealEditor.modules"
    link = tmp_path / ".cache/unreal/RaFrame.uproject"
    modules.write_text(json.dumps(dict(BuildId="other", Modules={"RaFrame": "module.so"})))
    with pytest.raises(ValueError, match="build IDs"):
        setup_lumen.install(editor, project)
    assert not link.is_symlink()
    modules.write_text(json.dumps(dict(BuildId="host", Modules={"RaFrame": "module.so"})))
    with pytest.raises(ValueError, match="directory"):
        setup_lumen.install(editor, project, libs=[modules])
    setup_lumen.install(editor, project)
    assert link.resolve(strict=True) == project
    project.write_text("changed")
    with pytest.raises(ValueError, match="Mismatch"):
        setup_lumen.install(editor, project)


def test_editor_library_check_precedes_build(engine, tmp_path, monkeypatch):
    editor = engine / "Binaries/Linux/UnrealEditor"
    module = editor.with_name("libUnrealEditor-MainFrame.so")
    module.touch()
    run = Mock(return_value=subprocess.CompletedProcess([], 0, stdout="libnspr4.so => not found\n"))
    monkeypatch.setattr(setup_lumen.subprocess, "run", run)
    with pytest.raises(ValueError, match="libnspr4.so"):
        setup_lumen.install(editor, libs=[tmp_path])
    assert run.call_args.args[0] == ["ldd", module]
    assert run.call_args.kwargs["env"]["LD_LIBRARY_PATH"] == str(tmp_path)
    assert not (tmp_path / ".cache/unreal").exists()
