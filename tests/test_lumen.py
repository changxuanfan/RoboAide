"""Test the producer and consumer contract without requiring a GPU or an editor."""

import math
import threading

import pytest

from roboaide.harness import config, observe, runner
from roboaide.render import lumen


def test_exact_camera_and_simulated_window(tmp_path):
    calls = []

    def draw(item):
        calls.append(item.key)
        return item.frame.read_bytes()

    stream = lumen.ImageStream(draw)

    def read(t, name="head", size=(854, 480)):
        key = t, name, size

        def snapshot():
            path = tmp_path / "pose"
            path.write_bytes(repr(key).encode())
            return lumen.Capture(*key, path, {}, {})

        assert stream.get(key, snapshot, True) == repr(key).encode()
        assert not list(tmp_path.iterdir())

    try:
        read(0)
        read(0)
        assert len(calls) == 1
        read(0, "wrist")
        read(0, size=(854, 640))
        assert len(calls) == 3
        for i in range(1, 101):
            read(i / 5)
        assert len(stream.frames) == 50
        assert stream.frames[0][0][0] == 10.2
        read(30.01)
        assert len(stream.frames) == 1
    finally:
        stream.close()
    assert not stream.worker.is_alive() and not stream.frames


def test_slow_consumer_never_queues_obsolete_states(tmp_path):
    active = threading.Event()
    release = threading.Event()
    seen = []

    def draw(item):
        active.set()
        assert release.wait(5)
        seen.append(item.stamp)
        return item.frame.read_bytes()

    stream = lumen.ImageStream(draw)

    def send(t, wait=False):
        key = t, "head", (854, 640)

        def snapshot():
            path = tmp_path / str(t)
            path.write_bytes(str(t).encode())
            return lumen.Capture(*key, path, {}, {})

        return stream.get(key, snapshot, wait)

    try:
        send(0)
        assert active.wait(2)
        for j in range(1, 51):
            send(j / 5)
        assert stream.dropped == 49
        assert len(list(tmp_path.iterdir())) == 2
        release.set()
        assert send(10.0, True) == b"10.0"
        assert seen == [0, 10.0]
        assert send(10.054, True) == b"10.054"
    finally:
        release.set()
        stream.close()
    assert not list(tmp_path.iterdir())


def test_render_failure_is_not_an_old_observation(tmp_path):
    def fail(item):
        raise ValueError("readback failure")

    s = lumen.ImageStream(fail)
    f = tmp_path / "empty"
    f.touch()
    c = lumen.Capture(1.0, "head", (854, 480), f, {}, {})
    try:
        with pytest.raises(RuntimeError, match="readback failure"):
            s.get(c.key, lambda: c, True)
    finally:
        s.close()
    assert not f.exists()


def test_coordinate_conventions():
    # Mounted camera facing world X with world Z up.
    m = dict(pos=[2, 3, 4], mat=[0, 0, -1, -1, 0, 0, 0, 1, 0], fovy=60)
    result = lumen.lens(m, (854, 640))
    assert result["camera"] == pytest.approx([200, -300, 400, 0, 0, 0])
    assert result["hfov"] == pytest.approx(math.degrees(2 * math.atan(854 / 640 * math.tan(math.pi / 6))))


def test_explicit_backend_and_no_fallback(monkeypatch, tmp_path):
    monkeypatch.setattr(lumen, "INSTALL", tmp_path)
    with pytest.raises(RuntimeError, match="RaFrame"):
        lumen.installation()
    assert "lumen" in config.IMAGE_MODES
    observe.check_renderer("lumen", lumen.LumenImages(None))
    with pytest.raises(RuntimeError, match="substitute"):
        observe.check_renderer("lumen", observe.MujocoImages())
    with pytest.raises(ValueError, match="Formal"):
        runner._check_live_images("s02", dict(robot="tiago_dual", images="lumen"), True)
