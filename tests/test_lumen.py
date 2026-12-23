"""Test the producer and consumer contract without requiring a GPU or an editor."""

import math
import threading

import pytest

from roboaide.harness import config, observe, runner
from roboaide.render import lumen


def test_latest_only_and_borrowed_jpeg(tmp_path):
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
        assert len(stream.frames) == 1
        capture, data = stream.latest()
        assert capture.stamp == 20
        read(30.01)
        assert data == repr(capture.key).encode()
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
    runner._check_live_images("s02", dict(robot="tiago_dual", images="lumen"), True)
    with pytest.raises(ValueError, match="Formal"):
        runner._check_live_images("s02", dict(robot="tiago_dual", images="mujoco"), True)


def test_editor_meters_current_view_without_preview_or_extra_cuts(tmp_path):
    import json
    from types import SimpleNamespace

    seen = []
    impl = lumen.LumenImages(None)
    impl.path = tmp_path
    (tmp_path / "lumen.json").write_text(json.dumps(dict(objects={"a": 1}, layers={"a": 2})))
    impl.scene = SimpleNamespace(packet=lambda *_: json.loads((tmp_path / "lumen.json").read_bytes()))
    impl.editor = SimpleNamespace(capture=lambda p: seen.append(dict(p)) or b"jpg")
    for name in ("head", "head", "wrist", "head"):
        cap = lumen.Capture(
            0.0,
            name,
            (854, 640),
            tmp_path / "frame",
            dict(pos=[0, 0, 0], mat=[0, 0, -1, -1, 0, 0, 0, 1, 0], fovy=60),
            {},
        )
        assert impl._draw(cap) == b"jpg"
    assert len(seen) == 4
    assert [bool(p.get("cut")) for p in seen] == [False, False, True, True]
    assert all("ev" not in p and "settle" not in p for p in seen)


def test_delayed_pose_uses_captured_positions_and_visibility(tmp_path):
    from types import SimpleNamespace

    import mujoco
    import numpy as np

    from roboaide.render.export import Exporter

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body><freejoint/><geom type="box" size="1 1 1"/></body></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    data.qpos[0] = 2
    mujoco.mj_forward(model, data)
    exporter = Exporter(model)
    exporter.write_static(tmp_path, {})
    exporter.write_frame(data, tmp_path / "live.npz")
    worker = lumen.PoseExporter(exporter)
    pose = worker.snapshot(SimpleNamespace(model=model, data=data))
    data.qpos[0] = 9
    model.geom_rgba[0, 3] = 0
    model.geom_contype[0] = 0
    mujoco.mj_forward(model, data)
    delayed = worker.arrays(pose)
    with np.load(tmp_path / "live.npz") as live:
        assert live.files == list(delayed)
        for name in live.files:
            np.testing.assert_array_equal(live[name], delayed[name])
    assert data.geom_xpos[0, 0] == 9
    assert model.geom_rgba[0, 3] == model.geom_contype[0] == 0
    assert worker.model.geom_contype[0] == 1


def test_lumen_frustum_keeps_crossing_and_nearby_surfaces():
    import numpy as np

    camera = dict(pos=[1, 2, 3], mat=np.eye(3), fovy=90)
    size = 640, 480

    def keep(*points):
        return lumen.near_view(np.asarray(points) + camera["pos"], camera, size)

    assert keep((-3, 0, -1), (3, 0, -1))
    # A diagonal strip outside the right plane can have a bounding box
    # that crosses it. Both ends are still beyond the padded plane.
    assert not keep((2, 0, -1), (8, 0, -5))
    assert keep((0, 1.2, -1))
    assert keep((1.6, 0, -1))
    assert not keep((0, 1.6, -1))
    assert not keep((1.8, 0, -1))
    assert not keep((0, 0, 1))
    camera["mat"] = [0, 0, -1, -1, 0, 0, 0, 1, 0]
    assert keep((1, 0, 0))
    assert not keep((-1, 0, 0))
    assert not keep((1, 0, 3))


def test_camera_clothing_checks_support_and_accumulated_motion():
    import numpy as np

    from roboaide.resident.posed_garments import _same_camera_fit

    def key(offset=0.0, gap=2e-7, obstacle=1, size=1.0, other=()):
        def data(x):
            return np.array([x], dtype=np.float64).tobytes()

        return data(offset), (data(gap), bytes([obstacle]), data(offset), data(offset), data(size)), other

    original = key()
    assert _same_camera_fit(original, key(1.5e-5))
    assert not _same_camera_fit(original, key(3e-5))
    assert not _same_camera_fit(original, key(gap=-2e-7))
    assert not _same_camera_fit(original, key(gap=2e-6))
    assert _same_camera_fit(key(gap=0.004), key(gap=0.0040035))
    assert not _same_camera_fit(key(gap=0.004), key(gap=0.004004))
    assert not _same_camera_fit(key(gap=0.000021), key(gap=0.000018))
    assert not _same_camera_fit(original, key(obstacle=2))
    assert not _same_camera_fit(original, key(size=1.01))
    assert not _same_camera_fit(original, key(other=(("room", b"pose"),)))
    worker = lumen.PoseExporter.__new__(lumen.PoseExporter)
    worker.last_skin = None
    coords = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    first = worker.stable_skin(coords)
    coords[0] += 6e-6
    assert worker.stable_skin(coords) is first
    assert first[0] == 0.0
    coords[0] += 6e-6
    assert worker.stable_skin(coords) is not first


def test_device_and_geometry_updates_are_independent():
    import numpy as np

    from roboaide.render.lumen_scene import adjustment, poses

    offsets = np.eye(4)[None].repeat(2, axis=0)
    offsets[0, :3, 3] = [1, 2, 3]
    offsets[1] = adjustment(dict(value="rot_z", pivot=[1, 0, 0], sign=1, rest=0), 90)
    moved = poses(offsets)
    assert moved[0].tolist() == pytest.approx([100, -200, 300, 0, 0, 0, 1, 1, 1])
    assert moved[1, 4] == pytest.approx(90)
    assert moved[1, :3].tolist() == pytest.approx([100, -100, 0])
    water = adjustment(dict(value="tank_depth"), 0.139)
    assert water[2, 2] == pytest.approx(0.5)
    assert (water @ [0, 0, 0.024, 1])[2] == pytest.approx(0.024)


def test_stream_respects_outlet_flow_and_impact():
    import numpy as np

    from roboaide.render.lumen_scene import fluid_layers
    from roboaide.render.water_fx import jet_geometry

    sample = dict(
        shape="jet", name="tap", top=[1.32, 3.725, 1.054], z=0.68, rate_lps=0.04299, radius=0.011, onto="water"
    )
    layers = fluid_layers([sample], [], {}, {})
    assert set(layers) == {"Water", "Foam"}
    vertices, normal, uv, faces = layers["Water"][0]
    assert np.all(np.isfinite(normal)) and faces.max() < len(vertices)
    assert vertices[:, 2].min() == pytest.approx(68.0)
    assert vertices[:, 2].max() == pytest.approx(105.4)
    assert np.mean(vertices[vertices[:, 2] > 105.39, :2], axis=0) == pytest.approx([132, -372.5], abs=0.1)
    # The body of the column faces out. Impact foam faces upwards.
    mid = (vertices[:, 2] > 74.) & (vertices[:, 2] < 100.)
    radial = vertices[mid, :2] - [132, -372.5]
    assert np.all(np.sum(radial * normal[mid, :2], axis=1) > 0)
    assert np.all(layers["Foam"][0][1][:, 2] > 0)
    assert not fluid_layers([dict(sample, rate_lps=0)], [], {}, {})
    assert not fluid_layers([dict(sample, z=1.2)], [], {}, {})
    assert set(fluid_layers([dict(sample, onto="solid")], [], {}, {})) == {"Water"}
    assert len(jet_geometry(dict(sample, onto="solid"))[1]) < len(jet_geometry(sample)[1])


@pytest.mark.parametrize("pattern", ["laminar", "spray", "bundle", "churn"])
def test_animated_water_reuses_topology_without_sharing_writable_indices(pattern):
    import numpy as np

    from roboaide.render.lumen_scene import _jet_groups, fluid_layers

    jet = dict(shape="jet", pattern=pattern, top=[.12, .7, 1.2], z=.8, rate_lps=.12, radius=.01)
    first = fluid_layers([jet], [], {}, {})
    hits = _jet_groups.cache_info().hits
    second = fluid_layers([dict(jet, seconds=.08)], [], {}, {})
    assert _jet_groups.cache_info().hits > hits
    assert not np.array_equal(first["Water"][0][0], second["Water"][0][0])
    for name in first:
        a, b = first[name][0][-1], second[name][0][-1]
        np.testing.assert_array_equal(a, b)
        assert not np.shares_memory(a, b)
        a += 15
    again = fluid_layers([jet], [], {}, {})
    for name in first:
        np.testing.assert_array_equal(again[name][0][-1], second[name][0][-1])
        np.testing.assert_array_equal(again[name][0][0], first[name][0][0])


def test_liquid_tints_can_coexist_and_clear_independently(tmp_path):
    from roboaide.render.lumen_scene import Scene, _liquid_instances

    base = dict(objects={"water": None})
    liquids = {"Water": "water"}
    _liquid_instances(base, liquids)
    assert set(liquids) == {"Water", "YellowWater", "WashWater", "Oil", "Detergent"}
    assert set(base["instances"].values()) == {"water"}
    assert len({tuple(v) for v in base["liquid_tints"].values()}) == 4
    scene = Scene.__new__(Scene)
    scene.table = dict(liquids=liquids, skins={})
    scene.assets, scene.targets, scene.profiles = [], {}, {}
    scene.folder, scene.old_shapes, scene.model = tmp_path, None, None
    shapes = [dict(shape="patch", center=[i, 0., 0.], radius=.09, kind=k)
              for i, k in enumerate(("water", "urine", "wash_water", "oil", "detergent"))]

    def update(shapes):
        return scene.deform({}, {"liquid:shapes": shapes}, {})

    first = update(shapes)
    assert set(first) == set(liquids.values())
    assert all(v[0] for v in first.values())
    assert not update(shapes)
    partial = update(shapes[:1])
    assert partial["water"][0]
    assert all(partial[key] == [0, 0] for key in base["instances"])


def test_lumen_disk_budget_respects_readers_and_other_directories(tmp_path):
    from roboaide.render.lumen_assets import pin, trim

    dirs = [tmp_path / (k * 64) for k in "abcd"]
    for folder in dirs:
        folder.mkdir()
    for folder in dirs[:3]:
        (folder / ".roboaide-pack").write_text("11")
    with pin(dirs[0]):
        trim(tmp_path, dirs[1], 10)
        assert [d.exists() for d in dirs] == [True, True, False, True]
    trim(tmp_path, dirs[1], 10)
    assert [d.exists() for d in dirs] == [False, True, False, True]


def test_lumen_fingerprint_does_not_depend_on_temporary_skin_path(tmp_path):
    from roboaide.render.lumen_assets import fingerprint

    (tmp_path / "static.npz").write_bytes(b"scene")

    def key(root, lamp=1):
        path = tmp_path / root / "skin_uv" / "headfx_test.npz"
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"same")
        return fingerprint(
            tmp_path,
            dict(look=dict(skins=[str(path), str(path.with_suffix(".png"))], machine=dict(cache_dir=root))),
            {"emission:lamp": lamp},
        )

    assert key("a") == key("b")
    assert key("a") != key("a", 0)


def test_pose_roundtrip_including_vertical_books_and_lamps():
    import numpy as np
    from scipy.spatial.transform import Rotation

    from roboaide.render.lumen_scene import FLIP, poses

    yaw, pitch, roll = np.meshgrid([0.0, 38.0, -115.0], [90.0, -90.0, 0.0, -89.5], [0.0, -25.0, 65.0])
    rotations = Rotation.from_euler("ZYX", np.column_stack([yaw.ravel(), pitch.ravel(), roll.ravel()]), degrees=True)
    matrices = np.tile(np.eye(4), (len(rotations), 1, 1))
    matrices[:, :3, :3] = rotations.as_matrix() * [1.0, 0.5, 0.75]
    converted = poses(matrices)
    actual = Rotation.from_euler("ZYX", converted[:, [4, 3, 5]] * [1, -1, -1], degrees=True)
    restored = actual.as_matrix() * converted[:, None, 6:] * FLIP * FLIP[:, None]
    np.testing.assert_allclose(restored, matrices[:, :3, :3], atol=1.0e-7)


def test_fresh_frame_age_and_display_change(monkeypatch):
    from types import SimpleNamespace as NS

    import numpy as np

    state = {"text:screen": "10"}
    monkeypatch.setattr(lumen, "recorded_state", lambda _: dict(state))
    lens = dict(pos=[0.0, 0.0, 0.0], mat=np.eye(3).ravel().tolist())
    img = lumen.LumenImages(None, realtime=True)
    head = dict(mj_camera="head")
    size = (160, 120)
    img.head = head, size
    img.exp = NS(camera=lambda *_: lens)
    b = NS(t=1.2, data=NS(xpos=np.zeros((1, 3)), xmat=np.eye(3)), model=NS(geom_rgba=np.ones(4)))
    pose = (b.data.xpos.copy(), b.data.xmat.copy(), None, None, None, None, b.model.geom_rgba.copy())
    frame = lumen.Capture(0.2, "head", size, None, lens, dict(state), pose)
    img.stream = NS(latest=lambda: (frame, b"old"))
    img._get = lambda *args: b"new"
    assert img.render(b, head, size) == b"old" and img.observed_at == 0.2
    b.t = 1.201
    assert img.render(b, head, size) == b"new"
    b.t = 0.3
    state["text:screen"] = "11"
    assert img.render(b, head, size) == b"new"
    state["text:screen"] = "10"
    b.data.xpos[0, 0] = 0.02
    assert img.render(b, head, size) == b"new"
    assert img.render(b, dict(mj_camera="wrist"), size) == b"new"


def test_lumen_runtime_does_not_compile_when_disabled_on_pack_miss(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from roboaide.render import lumen_assets

    def scene(*args):
        (tmp_path / "static.json").write_text('{"look":{}}')
        return object(), {}

    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime attempted an implicit build")

    monkeypatch.setattr(lumen_assets, "cache_root", lambda: tmp_path / "packs")
    monkeypatch.setattr(lumen_assets, "fingerprint", lambda *a: "b" * 64)
    monkeypatch.setattr(lumen_assets, "prepare_scene", scene)
    monkeypatch.setattr(lumen_assets, "physical_look", lambda backend, look: look)
    monkeypatch.setattr(lumen_assets, "_compile", forbidden)
    with pytest.raises(RuntimeError, match="prepare-lumen"):
        lumen_assets.prepare(tmp_path, NS(model=None), NS(look={}), {})


def test_filled_vessel_has_one_scale_transform(tmp_path):
    import json
    from types import SimpleNamespace as NS

    import numpy as np

    from roboaide.render.lumen_scene import Scene

    (tmp_path / "lumen.json").write_text(json.dumps(dict(objects={}, lights=[], materials={})))
    graph = {"bottle": ["body", 0, np.diag([1.0, 1.0, 0.6, 1.0]).tolist(), None, False]}
    channel = dict(kind="object", ref="bottle", value="scale_z")
    (tmp_path / "bindings.json").write_text(
        json.dumps(dict(graph=graph, channels={"fill": [channel]}, slots=[], skins={}, liquids={}, light_parents={}))
    )
    np.savez(tmp_path / "heads.npz")
    scene = Scene(tmp_path, dict(look=dict(assets=[]), skins=[]), NS(), {"value:fill": 0.6})
    frame = dict(
        bpos=np.zeros((1, 3)),
        bmat=np.eye(3).reshape(1, 9),
        bhide=np.zeros(1, bool),
        pos=np.empty((0, 3)),
        mat=np.empty((0, 9)),
        vis=np.zeros(0, bool),
    )
    for depth in (0.6, 0.3, 0.8):
        packet = scene.packet(frame, {"value:fill": depth})
        assert packet["objects"]["bottle"][-1] == pytest.approx(depth)
        assert not scene.packet(frame, {"value:fill": depth})["objects"]


def test_mounted_views_only_share_a_tick_for_one_on_demand_snapshot():
    from unittest.mock import Mock

    lens = dict(pos=[0, 0, 0], mat=[0, 0, -1, -1, 0, 0, 0, 1, 0], fovy=60)
    images = lumen.LumenImages(None)
    images.editor = Mock(timings={})
    images.editor.capture.return_value = b"jpg"
    images.poses = Mock()
    images.scene = Mock()
    images.scene.packet.side_effect = lambda *_: dict(objects={"lamp": 1}, layers={})
    images.stream = Mock(worker=threading.current_thread())
    images.metrics["rendered"] = 1
    for live, raw, wrist, batch in [
        (False, False, "right", True), (True, False, "right", False),
        (False, True, "right", False), (False, False, "left", False),
    ]:
        images.realtime = live
        images.editor.capture.reset_mock()
        extra = (("left", (640, 480), lens), (wrist, (640, 480), lens))
        frame = lumen.Capture(0.0, "head", (640, 480), None, lens, {}, pose=(), extra=extra)
        images._draw(frame, raw=raw)
        packets = [call.args[0] for call in images.editor.capture.call_args_list]
        assert [p.get("more_views", False) for p in packets] == [batch, batch, False]
        assert [p["objects"] for p in packets] == [{"lamp": 1}, {}, {}]


@pytest.fixture
def editor_worker(tmp_path, monkeypatch):
    import runpy
    import sys
    from unittest.mock import MagicMock

    ue = MagicMock()
    ue.SystemLibrary.get_engine_version.return_value = "test"
    monkeypatch.setitem(sys.modules, "unreal", ue)
    monkeypatch.setattr(lumen.socket, "socket", MagicMock())
    monkeypatch.setenv("RA_TEST", str(tmp_path))
    monkeypatch.setenv("RA_SOCKET", "test")
    module = runpy.run_module("roboaide.render.lumen_editor")
    return module, ue


def test_lumen_pigment_recovers_colour_without_repainting_neutrals(editor_worker):
    pigment = editor_worker[0]["lumen_pigment"]
    navy = (.00552, .02899, .04778)
    lifted = pigment(navy, .04, .43)
    gain = lifted[0] / navy[0]
    assert 2 < gain <= 4.8
    assert lifted == pytest.approx([value * gain for value in navy])
    for rgb in [(0., 0., 0.), (.004,) * 3, (.04,) * 3, (1., .05, .01), (.2, .6, .5)]:
        assert pigment(rgb, .04, .5) is None
    assert pigment((.03,) * 3, 1., .5)[0] > .03
    assert pigment((.03,) * 3, 1., .1) is None


def test_static_brass_preserves_maps_opacity_and_emission(editor_worker):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    module, ue = editor_worker
    mesh = MagicMock()
    mat = mesh.get_material(0)
    finish = module["static_finish"]
    edit = ue.MaterialEditingLibrary
    texture = edit.get_material_instance_texture_parameter_value.return_value
    base = SimpleNamespace(r=.03, g=.035, b=.02, a=1.)
    glow = SimpleNamespace(r=0., g=0., b=0.)
    edit.get_material_instance_vector_parameter_value.side_effect = (
        lambda _, key: {"BaseColorFactor": base, "EmissiveFactor": glow}[key])
    edit.get_material_instance_scalar_parameter_value.side_effect = (
        lambda _, key: {"MetallicFactor": 1., "RoughnessFactor": .5}[key])
    texture.get_name.return_value = "printed"
    assert finish(mesh, 0, mat, "ab_brass") is None
    texture.get_name.return_value = "T_White_srgb"
    base.a = .45
    assert finish(mesh, 0, mat, "ab_brass") is None
    base.a, glow.b = 1., .1
    assert finish(mesh, 0, mat, "ab_brass") is None
    mesh.create_dynamic_material_instance.assert_not_called()
    glow.b = 0.
    ue.LinearColor.side_effect = lambda *rgba: rgba
    instance = finish(mesh, 0, mat, "ab_brass")
    mesh.create_dynamic_material_instance.assert_called_once_with(0)
    instance.set_scalar_parameter_value.assert_any_call("MetallicFactor", .60)
    instance.set_vector_parameter_value.assert_called_once_with("BaseColorFactor", (.46, .23, .065, 1.))


def test_editor_returns_ready_frames_in_order_and_stops_at_snapshot_boundary(editor_worker):
    import json
    from unittest.mock import MagicMock

    module, ue = editor_worker
    worker = module["renderer"]
    worker.ready = True
    worker.update = MagicMock()
    wire = module["channel"].sendall
    for i in range(4):
        packet = dict(seq=i, slot=i % 3, asynchronous=False, more_views=i < 2)
        module["incoming"].extend(json.dumps(packet).encode() + b"\n")
    ue.RaStudy.submit_rgb.return_value = "0000ffff"
    module["tick"](0.)
    assert [json.loads(c.args[0])["seq"] for c in wire.call_args_list] == [0, 1, 2]
    assert worker.update.call_count == 3
    ue.RaStudy.submit_rgb.return_value = "pending"
    module["tick"](0.)
    assert wire.call_count == 3
    ue.RaStudy.poll_rgb.return_value = "ffffaaaa"
    module["flush_ready"]()
    assert json.loads(wire.call_args.args[0])["seq"] == 3
    assert not module["pending"]


@pytest.mark.parametrize("spans, curved", [
    ((.41, 70., 85.), False), ((.46, 17.9, 17.85), True), ((28., .08, 35.), False),
])
def test_reflection_uses_section_geometry_even_for_aliased_materials(editor_worker, spans, curved):
    from types import SimpleNamespace
    from unittest.mock import Mock

    module, ue = editor_worker
    mesh = Mock()
    mesh.get_editor_property.return_value.get_num_sections.return_value = 2
    ue.Vector.side_effect = lambda x, y, z: SimpleNamespace(x=x, y=y, z=z)
    vertices = [ue.Vector(0, 0, 0), ue.Vector(*spans), ue.Vector(spans[0], 0, 0)]
    ue.ProceduralMeshLibrary.get_section_from_static_mesh.return_value = vertices, [0, 1, 2], vertices, [], []
    mirror = module["Mirror"].from_section(mesh, 1)
    assert mirror.curved is curved
    assert mirror.size == max(spans)
    assert module["Mirror"].from_section(mesh, 2) is None


def test_mirror_frustum_maps_oblique_glass_to_full_texture(editor_worker):
    from types import SimpleNamespace

    import numpy as np

    module, ue = editor_worker
    ue.Plane.side_effect = SimpleNamespace
    ue.Matrix.side_effect = lambda *planes: np.array([[p.x, p.y, p.z, p.w] for p in planes])
    for side, top in [(0., 0.), (-180., 20.), (125., -63.)]:
        matrix = module["projection"](150., 45., side, top)
        for u, v in [(-1, -1), (0, 0), (1, 1)]:
            clip = np.array([side + u*45, top + v*45, 150., 1.]) @ matrix
            np.testing.assert_allclose(clip[:2]/clip[3], [u, v], atol=1e-6)
            # Reversed depth excludes the original mirror and its backing.
            assert clip[2] > clip[3]
        x, y, z, w = np.array([side, top, 152., 1.]) @ matrix
        assert 0 < z < w


def test_live_flat_reflectors_share_one_warmed_target(editor_worker):
    from unittest.mock import Mock

    module, ue = editor_worker
    worker = module["renderer"]
    build = module["Mirror"]
    flat = build(Mock(), [], [], [], None, None, 85, False)
    second = build(Mock(), [], [], [], None, None, 120, False)
    compact = build(Mock(), [], [], [], None, None, 17, True)
    worker.mirrors = dict(a=flat, b=second, c=compact)
    worker.prime_reflections(worker.capture)
    assert flat.view is second.view and flat.texture is second.texture
    assert compact.layer is compact.view is None
    ue.RenderingLibrary.create_render_target2d.assert_called_once()
    flat.view.capture_scene.assert_called_once()
    flat.layer.set_visibility.assert_called_with(False)
    second.layer.set_visibility.assert_called_with(False)


def test_moving_virtual_eye_preserves_editor_history(editor_worker, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    module, ue = editor_worker
    mirror = module['Mirror'](None, [], [], [], None, None, 80, False)
    mirror.view = MagicMock()
    mirror.actor = MagicMock()
    mirror.layer = MagicMock()
    monkeypatch.setitem(mirror.update.__globals__, "dot", lambda a, b: 0.)
    normal = MagicMock(x=1., y=0., z=0.)
    state = (None, MagicMock(), normal, 100.)
    camera = SimpleNamespace(get_actor_location=MagicMock())
    mirror.update(None, state, camera, 'head')
    mirror.update(None, (*state[:3], 101.), camera, 'head')
    updates = mirror.view.set_editor_property.call_args_list
    assert sum(call.args[0] == 'custom_projection_matrix' for call in updates) == 2
    assert sum(call.args[0] == 'camera_cut_this_frame' for call in updates) == 1
    assert all(call.args[-1] is ue.PropertyAccessChangeNotifyMode.NEVER for call in updates)


def test_live_reflections_are_bounded_and_clear_stale_views(editor_worker):
    from unittest.mock import Mock

    module, _ = editor_worker
    worker = module["renderer"]
    worker.primary_view = "head"
    worker.resolution = (854, 640)
    flat, small, curved = Mock(curved=False, area=8000), Mock(curved=False, area=4000), Mock(curved=True, area=1800)
    worker.mirrors = {"large": flat, "small": small, "curved": curved}
    worker.last = dict.fromkeys(worker.mirrors, ())
    for mirror in worker.mirrors.values():
        mirror.visible.return_value = ("pose", 100)
    packet = dict(hfov=80, supersample=True)
    worker.update_mirrors(dict(packet, more_views=True), None, "left")
    assert flat.update.call_args.args[1] is not None
    assert small.update.call_args.args[1] is curved.update.call_args.args[1] is None
    worker.update_mirrors(packet, None, "right")
    assert flat.update.call_args.args[1] is None
    worker.update_mirrors(dict(hfov=80), None, "left")
    assert flat.update.call_args.args[1] is None
    worker.update_mirrors(dict(hfov=80), None, "head")
    assert flat.update.call_args.args[1] is not None
    curved.area = 9000
    worker.update_mirrors(packet, None, "head")
    assert curved.update.call_args.args[1] is not None
    assert flat.update.call_args.args[1] is not None
    assert small.update.call_args.args[1] is None
    flat.area = 5000
    worker.update_mirrors(packet, None, "head")
    assert flat.update.call_args.args[1] is None
    worker.offline = True
    worker.last["large"] = None
    worker.update_mirrors(packet, None, "head")
    assert flat.update.call_args.args[1] is None
    assert small.update.call_args.args[1] is not None
    assert curved.update.call_args.args[1] is not None


def test_mirror_finish_depends_on_local_size_and_material(editor_worker):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    module, _ = editor_worker
    finish = module["mirror_finish"]
    asset = MagicMock()
    dims = SimpleNamespace(x=14, y=1, z=14)
    asset.get_bounding_box.return_value.max.__sub__.return_value = dims
    assert finish("glass", asset) is None
    assert finish("mirror_silver", asset) == (.14, .72)
    dims.z = 60
    assert finish("mirror_silver", asset) == (.018, 1.)


def test_only_a_lost_opening_channel_is_retried():
    from unittest.mock import Mock

    lens = dict(pos=[0, 0, 0], mat=[0, 0, -1, -1, 0, 0, 0, 1, 0], fovy=60)
    frame = lumen.Capture(0.0, "head", (640, 480), {}, lens, {}, extra=(("left", (640, 480), lens),))
    lost = lumen.EditorDisconnected("lost")
    images = lumen.LumenImages(None)
    images.editor = Mock()
    images.editor.timings = {}
    images.scene = Mock()
    images.scene.packet.return_value = dict(objects={"lamp": 1}, layers={"skin": 1})
    images.editor.capture.side_effect = [b"old-head", lost, b"new-head", b"new-left", lost]
    assert images._draw(frame) == (b"new-head", b"new-left")
    images.scene.packet.assert_called_once()
    calls = images.editor.capture.call_args_list
    assert calls[2].args[0]["objects"] == {"lamp": 1}
    assert calls[2].args[0]["layers"] == {"skin": 1}
    assert images.metrics["warmup_retries"] == 1
    with pytest.raises(lumen.EditorDisconnected):
        images._draw(frame)
    images.editor.restart_opening.assert_called_once()

    for failure, closing, retries in [(lost, False, 1), (lost, True, 0), (RuntimeError("bad scene"), False, 0)]:
        images = lumen.LumenImages(None)
        if closing:
            images.stream = Mock(stopping=True)
        images.scene = Mock()
        images.scene.packet.return_value = dict(objects={}, layers={})
        images.editor = Mock()
        images.editor.capture.side_effect = failure
        with pytest.raises(type(failure), match=str(failure)):
            images._draw(frame)
        assert images.editor.restart_opening.call_count == retries
        assert images.editor.capture.call_count == retries + 1


def test_warmup_restart_preserves_native_library_and_deformations(tmp_path):
    from unittest.mock import Mock

    editor = lumen.Editor.__new__(lumen.Editor)
    editor.close = Mock()
    editor._launch = Mock()
    editor.folder = tmp_path
    editor.content = tmp_path / "Content"
    editor.content.mkdir()
    editor.assets = tmp_path / "native"
    native = editor.assets / "Online"
    native.mkdir(parents=True)
    (native / "asset").touch()
    (editor.content / "Online").symlink_to(native)
    (tmp_path / "meshes.json").write_text("registry")
    (tmp_path / "preload.json").touch()
    (tmp_path / "deform1.bin").write_bytes(b"vertices")
    editor.restart_opening()
    editor.close.assert_called_once()
    editor._launch.assert_called_once()
    assert (editor.content / "Online" / "asset").is_file()
    assert (tmp_path / "meshes.json").read_text() == "registry"
    assert not (tmp_path / "preload.json").exists()
    assert (tmp_path / "deform.bin").read_bytes() == b"vertices"


def test_warmup_watchdog_tolerates_long_active_import_and_heartbeat(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock

    elapsed = 0

    def wait(seconds):
        nonlocal elapsed
        elapsed += seconds
        assert elapsed < 500

    def activity(pid, folder):
        assert pid == 42 and folder == tmp_path
        # Logging, then child turnover, then a busy shader worker each
        # count as progress. Only a heartbeat remains after t=360.
        logs = min(elapsed, 120)
        children = {pid, min(elapsed, 240)}
        cpu = min(elapsed, 360) + elapsed * 0.005
        return logs, children, cpu

    editor = lumen.Editor.__new__(lumen.Editor)
    editor.proc = Mock(pid=42)
    editor.proc.poll.return_value = None
    editor.folder = tmp_path
    monkeypatch.setattr(lumen, "time", SimpleNamespace(monotonic=lambda: elapsed))
    monkeypatch.setattr(lumen, "_startup_activity", activity)
    editor._watch_opening(SimpleNamespace(wait=wait, is_set=lambda: False))
    assert elapsed == 480 and editor._stalled
    editor.proc.kill.assert_called_once()


@pytest.mark.parametrize("actor_name,power,gain", [
    ("tank", 1., 1.), ("backdrop", 0., 1.), ("backdrop", 1., 4.),
])
def test_editor_keeps_opacity_and_limits_daylight_to_the_panorama(tmp_path, monkeypatch, actor_name, power, gain):
    import json
    import runpy
    import sys
    from unittest.mock import MagicMock, call

    # Run the actual worker with a single material and a fake editor API.
    ue = MagicMock()
    ue.SystemLibrary.get_engine_version.return_value = "test"
    ue.LinearColor.side_effect = lambda *rgba: rgba
    mesh = MagicMock()
    mesh.get_num_materials.return_value = 1
    mesh.get_material.return_value.get_name.return_value = "tank"
    instance = mesh.create_dynamic_material_instance.return_value
    instance.get_vector_parameter_value.return_value.a = 0.07
    actor = MagicMock()
    actor.get_component_by_class.return_value = mesh
    ue.RaStudy.place_meshes.return_value = [actor]
    monkeypatch.setitem(sys.modules, "unreal", ue)
    monkeypatch.setattr(lumen.socket, "socket", MagicMock())
    monkeypatch.setenv("RA_TEST", str(tmp_path))
    monkeypatch.setenv("RA_SOCKET", "test")
    (tmp_path / "meshes.json").write_text(json.dumps({"water": "mesh"}))
    (tmp_path / "lumen-meta.json").write_text(json.dumps(dict(actors=[["water", actor_name]], materials={})))
    worker = runpy.run_module("roboaide.render.lumen_editor")["renderer"]
    worker.setup(dict(objects={"water": []}, materials={"tank": []}, translucent=["water"],
                      regular_meshes=["water"] if actor_name == "tank" else [],
                      lights=[["sun", "SUN", [], [1., 1., 1.], power, 1.]]))
    if actor_name == "tank":
        mesh.set_force_disable_nanite.assert_called_once_with(True)
    else:
        mesh.set_force_disable_nanite.assert_not_called()
    for red in (0.8, 0.6, 0.6):
        worker.displays({"tank": [[red, 0.9, 0.96], [1., .5, 0.], None]})
    instance.set_vector_parameter_value.assert_called_with("EmissiveFactor", (gain, .5 * gain, 0., 1.))
    instance.get_vector_parameter_value.assert_called_once_with("BaseColorFactor")
    if actor_name == "backdrop":
        mesh.set_cast_shadow.assert_called_once_with(False)
        mesh.set_editor_property.assert_any_call("lighting_channels", ue.LightingChannels.return_value)
    else:
        mesh.set_cast_shadow.assert_not_called()
    colors = [(0.8, 0.9, 0.96), (0.6, 0.9, 0.96)]
    if actor_name == "backdrop" and power:
        colors = [(0., 0., 0.)] * 2
    assert instance.set_vector_parameter_value.call_args_list[::2] == [
        call("BaseColorFactor", (*color, .07)) for color in colors
    ]


def test_shared_shader_warmup_and_failed_first_owner(tmp_path, monkeypatch):
    from contextlib import ExitStack

    editor = tmp_path / "UnrealEditor"
    modules = editor.with_suffix(".modules")
    modules.write_bytes(b"version1")
    config_path = tmp_path / "DefaultEngine.ini"
    config_path.write_bytes(b"lumen")
    monkeypatch.setattr(lumen.paths, "USER_CACHE", str(tmp_path))

    with ExitStack() as first:
        root, marker = lumen._shader_cache(editor, config_path, tmp_path, first)
        assert not marker.exists()
    # First owner exited before UE connected. A new process can take over.
    with ExitStack() as second, ExitStack() as other:
        assert lumen._shader_cache(editor, config_path, tmp_path, second) == (root, marker)
        waits = []
        monkeypatch.setattr(lumen.time, "sleep", lambda delay: (waits.append(delay), marker.touch()))
        assert lumen._shader_cache(editor, config_path, tmp_path, other) == (root, None)
        assert waits
        assert lumen._shader_cache(editor, config_path, tmp_path, other) == (root, None)
        modules.write_bytes(b"version2")
        assert lumen._shader_cache(editor, config_path, tmp_path, other)[1] not in (None, marker)
        monkeypatch.setattr(lumen.paths, "USER_CACHE", str(config_path))
        assert lumen._shader_cache(editor, config_path, tmp_path, other) == (tmp_path / "ddc", None)


@pytest.mark.parametrize("adapters, expected", [(["bbb", "aaa"], 1), (["bbb"], None), (["aaa", "aaa"], None)])
def test_vulkan_device_identity_not_enumeration_order(tmp_path, monkeypatch, adapters, expected):
    import json
    from types import SimpleNamespace

    env = {"CUDA_VISIBLE_DEVICES": "3", "HOME": str(tmp_path)}

    def probe(cmd, **kwargs):
        assert kwargs["env"] == env and cmd[-1].endswith("vulkan_devices.py")
        return SimpleNamespace(returncode=0, stdout=json.dumps(adapters))

    monkeypatch.setattr(lumen.subprocess, "check_output", lambda *a, **k: "GPU-AAA\n")
    monkeypatch.setattr(lumen.subprocess, "run", probe)
    if expected is None:
        with pytest.raises(RuntimeError, match="unique Vulkan adapter"):
            lumen._vulkan_adapter("3", env)
    else:
        assert lumen._vulkan_adapter("3", env) == expected


def test_preload_waits_for_the_opening_before_placing_meshes(tmp_path, monkeypatch):
    import json
    import runpy
    import sys
    from unittest.mock import MagicMock

    ue = MagicMock()
    ue.SystemLibrary.get_engine_version.return_value = "test"
    ue.load_asset.side_effect = lambda path: "asset:" + path
    actors = [MagicMock() for _ in range(3)]
    for actor in actors:
        actor.get_component_by_class.return_value.get_num_materials.return_value = 0
    ue.RaStudy.place_meshes.return_value = actors
    monkeypatch.setitem(sys.modules, "unreal", ue)
    monkeypatch.setattr(lumen.socket, "socket", MagicMock())
    monkeypatch.setenv("RA_TEST", str(tmp_path))
    monkeypatch.setenv("RA_SOCKET", "test")
    # Cross a prefetch batch boundary. Only one of the hints is used by the
    # actual opening, and one additional actor instances that mesh.
    hints = [f"guess{i}" for i in range(128)] + ["shared"]
    (tmp_path / "preload.json").write_text(json.dumps(hints))
    module = runpy.run_module("roboaide.render.lumen_editor")
    worker = module["renderer"]
    module["tick"](0.)
    ue.RaStudy.finish_assets.assert_not_called()
    module["tick"](0.)
    ue.RaStudy.place_meshes.assert_not_called()
    ue.RaStudy.finish_assets.assert_called_once_with()
    assert list(worker.preloaded) == hints
    assert not (tmp_path / "error.json").exists()
    ue.load_asset.reset_mock()
    (tmp_path / "meshes.json").write_text(json.dumps({"lamp": "shared", "desk": "new"}))
    (tmp_path / "lumen-meta.json").write_text(json.dumps(dict(actors=[], materials={})))
    worker.setup(dict(objects={"lamp": [], "desk": [], "copy": []}, instances={"copy": "lamp"},
                      materials={}, translucent=[]))
    ue.load_asset.assert_called_once_with("new")
    ue.RaStudy.place_meshes.assert_called_once_with(module["world"], ["asset:shared", "asset:new", "asset:shared"])
    assert worker.actors == dict(zip(("lamp", "desk", "copy"), actors))
    assert not worker.preloaded


@pytest.mark.parametrize("width,height", [(854, 640), (480, 854), (1920, 1080), (1600, 300), (100, 1080)])
@pytest.mark.parametrize("offline,limit", [(False, 1.25), (True, 1.5)])
def test_supersampling_fits_each_native_dimension(width, height, offline, limit):
    w, h = lumen._render_size((width, height), offline=offline)
    assert width <= w <= min(1920, math.ceil(width * limit))
    assert height <= h <= min(1080, math.ceil(height * limit))
    assert abs(w / width - h / height) < .002
    with pytest.raises(ValueError):
        lumen._render_size((100, 1081))


@pytest.mark.parametrize("raw", [True, False])
def test_supersampled_readback_uses_frame_local_size_and_checks_full_crc(tmp_path, raw):
    import io
    import json
    import zlib

    from PIL import Image

    editor = object.__new__(lumen.Editor)
    editor.folder = tmp_path
    editor.path_samples = 0
    editor.buffers = 2
    editor.pixels = bytes([48, 64, 96]) * (18 * 12)
    receipt = json.dumps(dict(seq=2, crc=f"{zlib.crc32(editor.pixels):08x}")).encode() + b"\n"
    editor.reader = io.BytesIO(receipt * 2)
    frame = editor._read(2, (18, 12), raw, (12, 8))
    image = frame if raw else Image.open(io.BytesIO(frame))
    assert image.size == (12, 8)
    assert abs(image.getpixel((4, 3))[0] - 48) <= 2
    editor.pixels = editor.pixels[:-1] + b"\x00"
    with pytest.raises(RuntimeError, match="Incomplete Lumen readback"):
        editor._read(2, (18, 12), raw, (12, 8))


@pytest.mark.parametrize("pattern", ["laminar", "spray", "bundle", "churn"])
def test_liquid_animation_uses_capture_time_without_changing_recording(pattern):
    import numpy as np

    from roboaide.render.water_fx import at_time, jet_geometry

    pool = dict(shape="body")
    jet = dict(shape="jet", pattern=pattern, top=[.12, .7, 1.2], z=.8, rate_lps=.12, radius=.01)
    still = {"liquid:shapes": [pool]}
    assert at_time(still, 1.) is still
    original = {"liquid:shapes": [pool, jet]}

    def sample(t):
        shapes = at_time(original, t)["liquid:shapes"]
        assert shapes[0] is pool
        verts, faces, tags = jet_geometry(shapes[1])
        assert len(tags) == len(faces) and np.isfinite(verts).all()
        return verts

    a, b, repeated = sample(1.25), sample(1.30), sample(1.25)
    np.testing.assert_array_equal(a, repeated)
    assert "seconds" not in jet and a.shape == b.shape and not np.array_equal(a, b)
    if pattern != "churn":
        assert np.max(a[:, 2]) == pytest.approx(1.2)
        assert np.min(a[:, 2]) >= .8 - 1e-8


def test_editor_retries_rejected_package_save_before_publication(editor_worker, monkeypatch):
    module, ue = editor_worker
    monkeypatch.setattr(module["time"], "sleep", lambda _: None)
    save = ue.EditorAssetLibrary.save_directory
    save.side_effect = [False, True]
    module["save_native_group"]("group.glb")
    assert save.call_count == 2
    save.assert_called_with("/Game/Online/group", False, True)
    save.side_effect = [False, False]
    with pytest.raises(module["NativeSaveError"], match="group.glb"):
        module["save_native_group"]("group.glb")


def test_latency_limit_applies_to_one_fresh_view_per_call(monkeypatch):
    from types import SimpleNamespace as NS

    from tools import verify_lumen

    timings = {"frames": 0}
    names = ["head", "left", "right"]
    seen = []

    def request(tool, args):
        if tool == "done":
            return
        assert tool == "look" and ep.continuous
        camera, = args["cameras"]
        seen.append(camera)
        timings["frames"] += 1
        return dict(result=dict(ok=True, images=[dict(camera=camera, age_s=0.)]))

    ep = NS(cameras=NS(robot=names), continuous=False, idle_step=lambda: None, pause_clock=lambda _: None,
            b=NS(images=NS(editor=NS(timings=timings)), unstable=False), robot_call=request)
    times = iter([0., .5, 1., 1.25, 2., 2.375, 3., 3.625, 4., 4.25, 5., 5.5])
    monkeypatch.setattr(verify_lumen, "time", NS(perf_counter=lambda: next(times)))
    result = verify_lumen.measure_single(ep, 2, 500.)
    assert seen == names * 2
    assert result["over_limit"] == 1 and result["max_ms"] == 625.
    assert not result["passed"] and result["p99_ms"] > 500

    monkeypatch.setattr(verify_lumen, "time", NS(perf_counter=lambda: 0.))
    ep.robot_call = lambda *_: dict(result=dict(ok=True, images=[dict(camera="head", age_s=0.)]))
    with pytest.raises(RuntimeError, match="fresh single-camera"):
        verify_lumen.measure_single(ep, 1, 500.)

    def stale(*args):
        timings["frames"] += 1
        return dict(result=dict(ok=True, images=[dict(camera="head", age_s=lumen.MAX_AGE + .01)]))

    ep.robot_call = stale
    with pytest.raises(RuntimeError, match="fresh single-camera"):
        verify_lumen.measure_single(ep, 1, 500.)


@pytest.mark.parametrize("options", [
    ["--limit-ms", "500"],
    ["--single-samples", "0"],
    ["--single-samples", "1", "--limit-ms", "nan"],
    ["--single-samples", "1", "--all-cameras"],
    ["--compatible", "--prepare"],
])
def test_camera_check_rejects_ignored_options(monkeypatch, options):
    import sys

    from tools import verify_lumen

    monkeypatch.setattr(sys, "argv", ["verify_lumen", *options])
    with pytest.raises(SystemExit) as exc:
        verify_lumen.main()
    assert exc.value.code == 2


def test_camera_latency_uses_all_requests_and_keeps_outliers():
    from tools.verify_lumen import latency_summary

    values = [120.] * 2967 + [516.277, 636.204, 517.593]
    summary = latency_summary(values, 500.)
    assert summary["count"] == 2970 and summary["over_limit"] == 3
    assert summary["p99_ms"] == 120. and summary["within_limit_pct"] == 99.90
    assert summary["max_ms"] == 636.204 and summary["passed"]
    assert summary["longest_over_limit_run"] == 3
    assert summary["excess_ms"] == pytest.approx(170.074)
    assert latency_summary([510., 500., 520.], 500.)["longest_over_limit_run"] == 1
    assert not latency_summary(values + [501.], 500.)["passed"]
    assert latency_summary([500.] * 30, 500.)["passed"]
    assert not latency_summary([500.] * 29 + [501.], 500.)["passed"]
    for bad in ([], [-1.], [float("inf")], [float("nan")]):
        with pytest.raises(ValueError):
            latency_summary(bad, 500.)


def test_mirror_coverage_measures_only_visible_pixels(editor_worker):
    module, _ = editor_worker
    coverage = module["mirror_coverage"]
    assert coverage([(-20, 40), (30, 40), (30, 130), (-20, 130)], 150, 90) == (50, 1500)
    assert coverage([(160, 10), (170, 70), (155, 5)], 150, 90) == (0, 0)
    assert coverage([(10, 10), (10, 90), (90, 90), (90, 10)], 150, 90) == (80, 6400)


def test_mirror_targets_have_bounded_sizes_and_hysteresis(editor_worker):
    module, _ = editor_worker
    size = module["mirror_resolution"]
    assert size(160, False, None) == 320
    assert size(240, False, 320) == 320
    assert size(240, False, 640) == 640
    assert size(800, False, 640) == 896
    assert size(705, False, 896) == 896
    assert size(400, False, 896) == 640
    assert size(150, True, None) == 256
    assert size(400, True, None) == 384


def test_dense_negative_facing_reflector(editor_worker):
    from types import SimpleNamespace
    from unittest.mock import Mock

    module, ue = editor_worker
    mesh = Mock()
    mesh.get_editor_property.return_value.get_num_sections.return_value = 1
    ue.Vector.side_effect = lambda x, y, z: SimpleNamespace(x=x, y=y, z=z)
    vertices = [ue.Vector(.1, 0, 0), ue.Vector(.1, 0, 25), ue.Vector(.1, 30, 0)] * 200
    normals = [ue.Vector(-1, 0, 0)] * len(vertices)
    section = ue.ProceduralMeshLibrary.get_section_from_static_mesh
    section.return_value = vertices, list(range(len(vertices))), normals, [], []
    mirror = module["Mirror"].from_section(mesh, 0)
    assert not mirror.curved
    assert mirror.face.x == -1


def test_pose_changes_are_relative_to_each_mount_and_bounded():
    import numpy as np

    history = lumen.ViewHistory()
    pos = np.zeros(3)

    def look(name, yaw=0, fovy=60):
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        return history.observe(name, dict(pos=pos, mat=[c, -s, 0, s, c, 0, 0, 0, 1], fovy=fovy))

    assert look("head", 179) == look("left", 90) == look("right") == 0
    assert look("head", -179) == 0
    assert look("left", 65) == 1
    assert look("right", 90) == 2
    pos[0] = .25
    assert look("head", -179) == 1
    assert look("head", -179, 82) == 2
    assert look("follow") == 0
    assert len(history.previous) == 3 and "left" not in history.previous


def test_moving_head_does_not_change_wrist_lighting(editor_worker):
    module, ue = editor_worker
    worker = module["renderer"]
    keys = module["_MOTION_LIGHTING"]
    console = ue.SystemLibrary
    console.get_console_variable_string_value.side_effect = lambda key: "12" if key in keys else ""
    send = console.execute_console_command
    send.reset_mock()
    worker.adjust_lighting("head", 2)
    worker.adjust_lighting("head", 0)
    assert [c.args[1] for c in send.call_args_list] == [f"{k} {v}" for k, v in keys.items()]
    send.reset_mock()
    worker.adjust_lighting("left", 0)
    assert [c.args[1] for c in send.call_args_list] == [f"{k} 12" for k in keys]
    assert worker.motion_budget["head"] > 0
    for _ in range(worker.motion_budget["head"] + 1):
        worker.adjust_lighting("head", 0)
    assert not worker.lighting_restore


@pytest.mark.parametrize("offline,path_samples", [(False, 0), (True, 0), (True, 16)])
def test_camera_response_is_shared_by_mounts_and_preserves_path_tracing(editor_worker, monkeypatch, offline, path_samples):
    from enum import Enum

    module, ue = editor_worker
    worker = module["renderer"]
    monkeypatch.setitem(worker.update.__globals__, "path_samples", path_samples)
    worker.ready = True
    worker.offline = offline
    ue.Vector4.side_effect = lambda *components: components
    pp = worker.capture.get_editor_property.return_value
    pp.get_editor_property.return_value = Enum("Method", "LUMEN").LUMEN
    for view in ("head", "left", "right"):
        pp.set_editor_property.reset_mock()
        packet = dict(view=view, wrist=view != "head", objects={}, camera=[0] * 6, hfov=90, size=(1280, 720))
        worker.update(packet)
        values = dict(c.args for c in pp.set_editor_property.call_args_list)
        assert values["auto_exposure_min_brightness"] == 0.45
        assert values["auto_exposure_max_brightness"] == 8.32
        if path_samples:
            assert values["auto_exposure_bias"] == 0.245
            assert "color_gamma_shadows" not in values
        else:
            assert values["auto_exposure_bias"] == 0.565
            assert values["color_gamma_shadows"] == (1, 1, 1, 1.18)
        pp.set_editor_property.reset_mock()
        worker.update(packet)
        pp.set_editor_property.assert_not_called()


def test_textured_kit_finish_requires_source_identity(editor_worker):
    from unittest.mock import MagicMock

    module, ue = editor_worker
    mesh, mat = MagicMock(), MagicMock()
    ue.LinearColor.side_effect = lambda *rgba: rgba
    finish = module["static_finish"]
    assert finish(mesh, 0, mat, "walnut_oiled") is None
    assert finish(mesh, 0, mat, "walnut_oiled", "oak_plank") is None
    mesh.create_dynamic_material_instance.assert_not_called()
    instance = finish(mesh, 0, mat, "grip", "walnut_oiled")
    instance.set_vector_parameter_value.assert_called_once_with("BaseColorFactor", (2., 2.3, 2.65, 1.))
    instance.set_texture_parameter_value.assert_not_called()
    instance.set_scalar_parameter_value.assert_not_called()


def test_local_light_calibration_preserves_dimming_and_other_emitters(editor_worker):
    from unittest.mock import MagicMock, call

    module, ue = editor_worker
    renderer = module["renderer"]
    lights = {
        name: (MagicMock(), MagicMock()) for name in (
            "pendant_main", "s03/pendant_main", "s03/downlights_living_e_1", "reading_lamp",
            "s02/shelf_light", "s04/bath_mirror_halo", "sun", "indicator",
        )
    }
    renderer.lights = lights
    for power in (0., .1, 1.):
        packet = [[name, "SUN" if name == "sun" else "AREA", [0.] * 6, [1.] * 3, power, .1] for name in lights]
        renderer.illuminate(packet)
        renderer.illuminate(packet)
        assert all(item[4] == power for item in packet)
    for name, (_, light) in lights.items():
        levels = [c.args[0] for c in light.set_intensity.call_args_list]
        assert levels == pytest.approx([0., levels[-1] / 10, levels[-1]])
    assert lights["pendant_main"][1].set_intensity.call_args_list == lights["s03/pendant_main"][1].set_intensity.call_args_list
    for name, output in zip(lights, (30, 30, 30, 10, 42, 42, 32, 10), strict=True):
        assert lights[name][1].set_intensity.call_args == call(output)
