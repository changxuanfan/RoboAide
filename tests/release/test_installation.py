"""Check the installer without downloading a pack, logging in or invoking an editor."""

import datetime
import hashlib
import io
import json
import shutil
import subprocess
import tomllib
import urllib.error
from pathlib import Path
from unittest.mock import Mock

import pytest

from robocare.harness import VERSION, fetch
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
    source = dict(
        url=str(upstream),
        commit=git("rev-parse", "HEAD"),
        folders=["robot"],
        files={"robot/policy/run.onnx": digest(b"weights")},
        licence="terms",
    )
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
    project = tmp_path / "RoboCareRenderer/RoboCareRenderer.uproject"
    metadata = project.parent / "Intermediate/Build/Linux/x64/RoboCareRendererEditor/Development/TargetMetadata.json"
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
        assert "-UsePrecompiled" in calls[0] and "-Module=RoboCareRenderer" in calls[0]
        assert "-Mode=WriteMetadata" in calls[1] and f"-Input={metadata}" in calls[1]


def test_bridge_build_avoids_case_collisions_and_keeps_only_runtime_files(engine, tmp_path, monkeypatch):
    # The engine's project lookup can select the lowercase sibling on Linux.
    checkout = tmp_path / "RoboCare"
    (tmp_path / "robocare").mkdir()
    monkeypatch.setattr(setup_lumen, "ROOT", checkout)
    staged = []

    def build(engine, project):
        assert not project.is_relative_to(checkout)
        staged.append(project)
        binary = project.parent / "Binaries/Linux"
        binary.mkdir(parents=True)
        (project.parent / "Intermediate").mkdir()
        (binary / "module.so").write_bytes(b"bridge")
        (binary / "UnrealEditor.modules").write_text(
            json.dumps(dict(BuildId="host", Modules={"RoboCareRenderer": "module.so"}))
        )

    monkeypatch.setattr(setup_lumen, "build_project", build)
    setup_lumen.install(engine / "Binaries/Linux/UnrealEditor")
    project = (checkout / ".cache/unreal/RoboCareRenderer.uproject").resolve(strict=True)
    assert not staged[0].exists()
    assert project.is_relative_to(checkout)
    assert (project.parent / "Binaries/Linux/module.so").read_bytes() == b"bridge"
    assert not (project.parent / "Intermediate").exists()


def test_bridge_prebuilt_validation_precedes_link_updates(engine, tmp_path):
    editor = engine / "Binaries/Linux/UnrealEditor"
    project = tmp_path / "project/RoboCareRenderer.uproject"
    shutil.copytree(setup_lumen.SOURCE, project.parent)
    binary = project.parent / "Binaries/Linux"
    binary.mkdir(parents=True)
    (binary / "module.so").touch()
    modules = binary / "UnrealEditor.modules"
    link = tmp_path / ".cache/unreal/RoboCareRenderer.uproject"
    modules.write_text(json.dumps(dict(BuildId="other", Modules={"RoboCareRenderer": "module.so"})))
    with pytest.raises(ValueError, match="build IDs"):
        setup_lumen.install(editor, project)
    assert not link.is_symlink()
    modules.write_text(json.dumps(dict(BuildId="host", Modules={"RoboCareRenderer": "module.so"})))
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


@pytest.mark.parametrize("args", [("--assets-from",), ("--assets-from", ""), ("--check", "--assets-from", ".")])
def test_setup_rejects_ambiguous_sources(args):
    script = Path(__file__).resolve().parents[2] / "tools/setup.sh"
    result = subprocess.run(["bash", script, *args], capture_output=True, text=True)
    assert result.returncode == 2
    assert "unbound variable" not in result.stderr


def test_failed_setup_ends_its_background_installers(tmp_path):
    import time

    script = (Path(__file__).resolve().parents[2] / "tools/setup.sh").read_text()
    start = script.index("    cleanup() {")
    cleanup = script[start : script.index("    uv pip install", start)]
    (tmp_path / ".robocare-fetch-partial").mkdir()
    (tmp_path / "assets").mkdir()
    program = f"""set -euo pipefail
root={tmp_path} work=
bash -c 'sleep 60; true' & worker_install=$!
sleep 60 & asset_install=$!
{cleanup}
sleep 0.2
false
"""
    begun = time.monotonic()
    result = subprocess.run(["bash", "-c", program], capture_output=True, text=True, timeout=30)
    assert result.returncode == 1 and time.monotonic() - begun < 10
    assert [p.name for p in tmp_path.iterdir()] == ["assets"]


def test_checks_share_the_checkout_lock_but_exclude_installers(tmp_path):
    import fcntl
    import os

    if os.geteuid() == 0 or "avx" not in Path("/proc/cpuinfo").read_text() or any(c.isspace() for c in str(tmp_path)):
        pytest.skip("Requires a supported installer host and checkout path")
    script = tmp_path / "tools/setup.sh"
    script.parent.mkdir()
    shutil.copyfile(Path(__file__).resolve().parents[2] / "tools/setup.sh", script)
    (tmp_path / ".runtime/mujoco").mkdir(
        parents=True
    )  # Stop immediately after acquiring a lock, before any installation work.

    def try_setup(option):
        result = subprocess.run(["bash", script, option], capture_output=True, text=True, timeout=10)
        assert result.returncode == 1
        return result.stderr

    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH)
        assert "Incomplete .runtime/mujoco" in try_setup("--check")
        assert "active in this checkout" in try_setup("--minimal")
        fcntl.flock(fd, fcntl.LOCK_EX)
        assert "active in this checkout" in try_setup("--check")
        assert "active in this checkout" in try_setup("--minimal")
    finally:
        os.close(fd)


@pytest.mark.parametrize("partial", [True, False])
def test_resume_and_ignored_range(tmp_path, monkeypatch, partial):
    value = b"abcd1234"
    target = tmp_path / "archive"
    checksum = digest(value)
    part = tmp_path / f".archive.{checksum}.part"
    part.write_bytes(value[:4])

    def respond(request, timeout):
        assert request.get_header("Range") == "bytes=4-"
        stream = io.BytesIO(value[4:] if partial else value)
        stream.status = 206 if partial else 200
        stream.headers = {"Content-Range": "bytes 4-7/8"} if partial else {}
        return stream

    monkeypatch.setattr(fetch.urllib.request, "urlopen", respond)
    fetch._download("https://example.org/example", target, checksum, print, size=len(value))
    assert target.read_bytes() == value and not part.exists()


def test_setup_cannot_use_empty_shader_cache(tmp_path, monkeypatch):
    from tools import warmup

    monkeypatch.setattr(warmup.paths, "USER_CACHE", str(tmp_path))
    marker = tmp_path / "cameras.json"
    expected = {"inputs": "abc", "shaders": [".ready-test"]}
    marker.write_text('{"inputs": "abc", "shaders": [".ready-test"]}')
    bucket = tmp_path / "shaders/Buckets/GlobalShaderMap"
    bucket.mkdir(parents=True)
    ddc = bucket.parents[1]
    (ddc / ".ready-test.lock").touch()
    (ddc / ".ready-other").touch()
    shader = bucket / "shader.udd"
    shader.write_bytes(b"shader")
    assert not warmup.verified(marker, expected)
    (ddc / ".ready-test").touch()
    shader.write_bytes(b"")
    assert not warmup.verified(marker, expected)
    shader.write_bytes(b"shader")
    assert warmup.verified(marker, expected)
    assert not warmup.verified(marker, dict(expected, inputs="def"))


def test_default_download_pins_the_matching_scene_pack():
    release = fetch.release()
    assert release["version"] == VERSION
    assert release["hf_dataset_url"].endswith(f"/resolve/{VERSION}/__releases__/{VERSION}")
    day = datetime.date.fromisoformat(VERSION)
    assert day.isoformat() == VERSION
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
    version = tomllib.loads(project.read_text())["project"]["version"]
    assert version.partition(".post")[0] == f"{day.year}.{day.month}.{day.day}"


def test_same_day_build_cannot_select_a_different_pack():
    from tools.build_catalog import check_version

    for version in ("2027.1.3", "2027.1.3.post1"):
        check_version(version, "2027-01-03")
    for other in ("2027.1.4", "2027.1.4.post1", "2027.1.3.post0", "2027.1.3.post1/extra"):
        with pytest.raises(ValueError):
            check_version(other, "2027-01-03")
