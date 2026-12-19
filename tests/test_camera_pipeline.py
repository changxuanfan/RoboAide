"""Small deterministic tests for simultaneous RGB exposures."""

import threading
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from roboaide.render import lumen


def rig():
    return tuple(({"mj_camera": name}, (size, 480)) for name, size in (("head", 854), ("left", 640), ("right", 640)))


def snapshot(t):
    optics = dict(pos=[0.0, 1.0, 2.0], mat=np.eye(3).ravel().tolist(), fovy=60.0)
    views = [(c["mj_camera"], size, optics.copy()) for c, size in rig()]
    return lumen.Capture(t, "head", views[0][1], None, optics, {}, (object(),), tuple(views[1:]))


def test_one_world_update_keeps_independent_histories():
    renderer = lumen.LumenImages(None)
    renderer.poses = Mock()
    renderer.scene = Mock()
    renderer.scene.packet.side_effect = lambda *_: dict(objects={"lever": 1}, layers={"water": 1}, lights=[1])
    renderer.exposures = dict(head=6, left=7, right=8)
    calls = []

    def capture(packet):
        calls.append(packet.copy())
        return packet["view"].encode()

    renderer.editor = NS(capture=capture)
    for i in range(2):
        assert renderer._draw(snapshot(i)) == (b"head", b"left", b"right")
    assert renderer.scene.packet.call_count == renderer.poses.arrays.call_count == 2
    assert [bool(packet["objects"]) for packet in calls] == [True, False, False] * 2
    assert [bool(packet["layers"]) for packet in calls] == [True, False, False] * 2
    assert ["lights" in packet for packet in calls] == [True, False, False] * 2
    assert [packet["ev"] for packet in calls] == [6, 7, 8] * 2
    assert all("cut" not in packet and "settle" not in packet for packet in calls)


def test_publish_only_complete_sets_in_fifo_order():
    pending = [Future() for _ in range(3)]
    submitted = threading.Event()

    def draw(frame):
        if not frame.stamp:
            return (b"a", b"b", b"c")
        bundle = lumen._bundle(pending)
        submitted.set()
        return bundle

    stream = lumen.ImageStream(draw)
    try:
        first, second = snapshot(0), snapshot(1)
        stream.get(first.key, lambda: first, wait=True)
        stream.get(second.key, lambda: second)
        assert submitted.wait(2)
        pending[0].set_result(b"d")
        pending[1].set_result(b"e")
        assert stream.latest() == (first, (b"a", b"b", b"c"))
        pending[2].set_result(b"f")
        stream.drain()
        assert stream.latest() == (second, (b"d", b"e", b"f"))
        assert len(stream.frames) == 1
    finally:
        stream.close()


def test_bad_middle_image_fails_set():
    pending = [Future() for _ in range(3)]
    bundle = lumen._bundle(pending)
    pending[0].set_result(b"a")
    pending[1].set_exception(RuntimeError("left camera failed"))
    pending[2].set_result(b"c")
    with pytest.raises(RuntimeError, match="left camera failed"):
        bundle.result(timeout=2)


def test_one_frozen_snapshot_for_any_order_of_requested_cameras():
    r = lumen.LumenImages(None, realtime=True)
    r.rig = rig()
    old = snapshot(10)
    client = NS(t=10.0)
    r.stream = NS(latest=lambda: (old, (b"a", b"b", b"c")))
    requests = r.rig[::-1]
    stamp, read = r.freeze(client, requests)
    r.stream.latest = lambda: (snapshot(10.5), (b"d", b"e", b"f"))
    assert stamp == 10.0 and [read(i) for i in range(3)] == [b"c", b"b", b"a"]
    client.t = 12.0
    r._snapshot = Mock(return_value=snapshot(12))
    r.stream.get = Mock(return_value=(b"g", b"h", b"i"))
    stamp, read = r.freeze(client, requests)
    assert stamp == 12.0 and [read(i) for i in range(3)] == [b"i", b"h", b"g"]
    r.stream.get.assert_called_once()
    r._snapshot.assert_called_once()


@pytest.mark.parametrize("slots", [2, 3, 4])
def test_bounded_pipeline(slots):
    pending = [Future() for _ in range(slots)]
    stream = lumen.ImageStream(lambda image: pending[image.stamp], capacity=slots)
    try:
        for i in range(slots):
            assert stream.can_submit.wait(2)
            frame = snapshot(i)
            stream.get(frame.key, lambda: frame)
        assert not stream.can_submit.wait(0.05)
        for i, f in enumerate(pending):
            f.set_result(bytes([i + 1]))
        stream.drain()
        assert len(stream.frames) == 1 and stream.complete == slots
    finally:
        stream.close()


def test_single_view_and_set_at_same_time_use_distinct_cache_entries():
    frame = snapshot(1.0)
    single = lumen.Capture(frame.stamp, frame.camera, frame.size, None, frame.lens, frame.state)
    assert single.key != frame.key


def test_mesh_clearance_is_measured_from_the_last_solved_pose():
    from roboaide.resident.posed_garments import _outside_clothing

    def key(x=0.0, second=0.0, angle=1.0, gap=0.0):
        rotations = np.stack([np.diag([angle, angle, 1.0]), np.eye(3)])
        constraint = (
            np.array([gap]).tobytes(),
            np.array([5, 6]).tobytes(),
            np.array([[x, 0.0, 0.0], [second, 0.0, 0.0]]).tobytes(),
            rotations.tobytes(),
            b"sizes",
        )
        return b"pose", constraint, ()

    clearance = {5: (np.array([0.1, 0, 0]), np.array([0.1, 0, 0]), 0.02)}
    assert _outside_clothing(key(), key(0.015), clearance)
    assert not _outside_clothing(key(), key(0.02), clearance)
    assert not _outside_clothing(key(), key(0.03), clearance)
    assert not _outside_clothing(key(), key(angle=-1.0), clearance)
    assert not _outside_clothing(key(), key(second=0.001), clearance)
    assert not _outside_clothing(key(), key(gap=-0.001), clearance)


@pytest.mark.parametrize("order", [(1,), (2, 0), (2, 0, 1)])
def test_on_demand_pins_only_requested_views_without_background_work(order):
    r = lumen.LumenImages(None)
    assert not r.realtime
    r.rig = rig()
    r.head = r.rig[0]
    r.stream = Mock()
    r.stream.latest.side_effect = AssertionError("An older group cannot answer a new request")
    client = NS(t=10.0)
    r.submit(client, endpoint=True)
    r.stream.get.assert_not_called()
    requested = [r.rig[i] for i in order]
    optics = snapshot(10).views
    first, *others = (optics[i] for i in order)
    frame = lumen.Capture(client.t, first[0], first[1], None, first[2], {}, (object(),), tuple(others))
    r._snapshot = Mock(return_value=frame)
    jpgs = [str(i).encode() for i in order]
    r.stream.get.return_value = jpgs[0] if len(order) == 1 else tuple(jpgs)
    stamp, read = r.freeze(client, requested)
    r._snapshot.assert_called_once_with(client, requested)
    r.stream.get.assert_not_called()
    client.t += 2.0
    assert stamp == 10.0
    assert [read(i) for i in range(len(order))] == jpgs
    r.stream.get.assert_called_once()
    key, frozen = r.stream.get.call_args.args
    assert key == frame.key and frozen() is frame
