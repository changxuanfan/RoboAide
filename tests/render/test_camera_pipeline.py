"""Small deterministic tests for simultaneous RGB exposures."""

import threading
from concurrent.futures import Future
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

from robocare.render import lumen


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
    from robocare.resident.posed_garments import _outside_clothing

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


def test_box_clearance_covers_rotation_but_not_an_approach_or_resize():
    from robocare.resident.garment_support import _BOX, Support
    from robocare.resident.posed_garments import _outside_clothing

    support = Support.__new__(Support)
    support.mesh_clearance = {}
    support.ids = np.array([], dtype=int)
    sizes = np.array([[0.03, 0.04, 0.01]])
    model = NS(geom_size=sizes, geom_type=np.array([_BOX]))
    data = NS(model=model, geom_xpos=np.array([[0.10, 0.0, 0.0]]), geom_xmat=np.eye(3).reshape(1, 9))
    cloth = np.array([[-0.1, 0.1, 0.0], [0.0, 0.0, 0.0], [-0.1, 0.0, 0.0]])
    obstacles = np.array([0])

    def key():
        return b"pose", support.cache_key(data, np.empty(0), obstacles), ()

    support.compress(data, obstacles, cloth, None)
    original = key()
    data.geom_xmat[0] = [0, -1, 0, 1, 0, 0, 0, 0, 1]
    data.geom_xpos[0, 0] = 0.08
    assert _outside_clothing(original, key(), support.mesh_clearance)
    data.geom_xpos[0, 0] = np.linalg.norm(sizes) + 0.025
    assert not _outside_clothing(original, key(), support.mesh_clearance)
    data.geom_xpos[0, 0] = 0.04
    assert not _outside_clothing(original, key(), support.mesh_clearance)
    data.geom_xpos[0, 0] = 0.10
    sizes[0, 1] = 0.12
    assert not _outside_clothing(original, key(), support.mesh_clearance)

    # Rejected in this orientation, but a quarter turn could reach the cloth.
    support.mesh_clearance.clear()
    data.geom_xmat[0] = np.eye(3).ravel()
    support.compress(data, obstacles, cloth, None)
    assert not support.mesh_clearance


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


@pytest.mark.parametrize("cached", [False, True])
def test_rgb_pose_and_rotation_belong_to_captured_frame(tmp_path, monkeypatch, cached):
    from PIL import Image

    from robocare.harness.observe import Cameras
    from robocare.render.presets import encode_frame

    robot = NS(ROBOT_CAMERAS_ONLY=True, cameras=lambda: {"left": "robot/left", "head": "robot/head"})
    model = NS(cam_bodyid=[0], camera=lambda _: NS(id=0), body=lambda _: NS(name="mount"))
    world = NS(robot=robot, model=model, data=NS(), t=1.0)
    log = NS(dir=tmp_path, mute=False, image=Mock())

    def during(read, **_):
        world.t += 0.1
        return read()

    ep = NS(b=world, log=log, continuous=True, s={"over": None}, during=during, sim_time=lambda: world.t, cur_call=1)
    renderer = lumen.LumenImages(None, realtime=cached)
    renderer.exp = NS(camera=lambda *_: snapshot(0).lens)
    renderer.poses = NS(snapshot=lambda _: (), arrays=lambda *_: {})
    renderer.scene = NS(packet=lambda *_: {})
    monkeypatch.setattr(lumen, "recorded_state", lambda _: {})
    renderer._same_scene = lambda *_: True

    def calibration(name, size):
        turns = int(name == "left" and world.t == 1.0)
        w, h = size[::-1] if turns else size
        return dict(intrinsics=dict(width=w, height=h), T_base_cam=[world.t], turned_quarters=turns)

    robot.capture_calibration = calibration

    def render(packet, **options):
        assert "calibration" not in packet
        return encode_frame(Image.new("RGB", tuple(packet["size"])), options["calibration"])

    renderer.editor = NS(capture=render)
    cameras = Cameras(ep, "camera_lowres", images=renderer)
    renderer.rig = [(cam, (320, 180)) for cam in cameras.robot.values()]
    renderer.stream = NS(worker=None, get=lambda key, make, wait: renderer._draw(make()))
    if cached:
        previous = renderer._snapshot(world, renderer.rig)
        images = renderer._draw(previous)
        renderer.stream.latest = lambda: (previous, images)
        world.t += 0.15

    rows, error = cameras.shoot(["head", "left"])
    assert not error
    assert [r["camera"] for r in rows] == ["head", "left"]
    assert all(r["t"] == 1.0 and r["T_base_cam"] == [1.0] for r in rows)
    assert [r["turned_quarters"] for r in rows] == [0, 1]
    for row in rows:
        with Image.open(tmp_path / "workspace" / row["path"]) as im:
            assert im.size == (row["width"], row["height"])


def test_parallel_lanczos_matches_full_frame_including_strip_boundaries():
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    pixels = np.random.default_rng(416).integers(0, 256, (900, 1600, 3), dtype=np.uint8)
    original = Image.fromarray(pixels)
    expected = original.resize((1280, 720), Image.Resampling.LANCZOS)
    with ThreadPoolExecutor(3) as workers:
        for pool in (workers, None):
            actual = lumen._downsample(original, expected.size, pool)
            assert actual.tobytes() == expected.tobytes()
