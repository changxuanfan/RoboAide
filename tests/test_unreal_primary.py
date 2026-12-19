"""Unreal defaults, explicit legacy routing and offline delivery checks without a GPU."""
import io
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from roboaide.harness import observe
from roboaide.render import lumen, lumen_bundle
from tools import motion_preview, suite


def test_lumen_room_does_not_instantiate_cycles():
    with patch.object(observe, "BlenderImages", side_effect=AssertionError("legacy client")):
        renderer = observe.scene_images("lumen", look_fn=lambda world: world.scene_look)
        assert isinstance(renderer, lumen.LumenImages)
        assert renderer.look_fn(SimpleNamespace(scene_look={"lamp": 1})) == {"lamp": 1}


def test_legacy_is_explicit():
    assert isinstance(observe.scene_images("blender"), observe.BlenderImages)


def test_release_mismatch_blocks_build_and_mount(tmp_path, monkeypatch):
    source = tmp_path / "portable"
    version = dict(version="1", manifest_sha256="a"*64)
    monkeypatch.setattr(lumen_bundle, "source_revision", lambda: version.copy())
    lumen_bundle.record_revision(source)
    lumen_bundle.check_revision(source)
    version["manifest_sha256"] = "b"*64
    with pytest.raises(ValueError, match="different asset releases"):
        lumen_bundle.record_revision(source)
    with pytest.raises(ValueError, match="different asset releases"):
        lumen_bundle.mount(tmp_path, source, "test")


def test_changed_source_cannot_be_published(tmp_path):
    with patch("roboaide.harness.fetch.check_manifest", return_value=[("objects/cup/look.blend", "wrong hash")]):
        with pytest.raises(ValueError, match="cup/look.blend"):
            suite.check_sources(tmp_path, publishing=True)
        assert not (tmp_path / "source.json").exists()


def test_path_tracing_refuses_unverified_frames(tmp_path):
    editor = object.__new__(lumen.Editor)
    editor.folder = tmp_path
    editor.path_samples = 32
    for row in ({"seq": 2}, {"seq": 2, "path_samples": 1}):
        editor.reader = io.BytesIO(json.dumps(row).encode() + b"\n")
        with pytest.raises(RuntimeError, match="Unverified"):
            editor._read(2, (32, 32), True)


@pytest.mark.parametrize("opts", [dict(samples=1), dict(samples=1025), dict(device="cpu")])
def test_invalid_path_tracing_request_fails_before_rendering(tmp_path, opts):
    with pytest.raises(ValueError, match="Path tracing"):
        motion_preview.preview(tmp_path/"input", tmp_path/"out", renderer="path-tracing", **opts)
    assert not (tmp_path/"out").exists()


def test_offline_path_tracing_options_remain_offline(tmp_path):
    recording = tmp_path / "one.tar"
    recording.touch()
    with patch("roboaide.render.lumen.installation"), patch.object(suite.review, "inspect", return_value={"terminated": "done"}), \
            patch.object(suite, "resources", return_value=("auto", [0], 1)), patch.object(suite.subprocess, "run") as run:
        suite.main(["render", "--recording", str(recording), "--video-renderer", "path-tracing", "--samples", "16"])
    command = run.call_args.args[0]
    assert command[command.index("--renderer") + 1] == "path-tracing"
    assert command[command.index("--samples") + 1] == "16"
    assert "--cache" not in command
    with pytest.raises(SystemExit):
        suite.main(["run", "--live", "--video-renderer", "path-tracing"])


def test_native_library_lock_blocks_partial_reads(tmp_path):
    import fcntl
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    with (tmp_path / ".build.lock").open("a") as writer, ThreadPoolExecutor(1) as workers:
        fcntl.flock(writer, fcntl.LOCK_EX)
        started = Event()

        def reader():
            started.set()
            suite.wait_for_library(tmp_path)

        try:
            waiting = workers.submit(reader)
            assert started.wait(timeout=3)
            assert not waiting.done()
            (tmp_path / ("a"*64 + ".json")).write_text("{}")
        finally:
            fcntl.flock(writer, fcntl.LOCK_UN)
        waiting.result(timeout=3)
    (tmp_path / ("a"*64 + ".json")).unlink()
    with pytest.raises(ValueError, match="Incomplete native"):
        suite.wait_for_library(tmp_path)
