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


def test_display_generated_uv_uses_declared_axis_and_flip():
    # Run the asset worker in a separate interpreter. Importing bpy into the
    # simulation process can install its own signal handlers and thread pool.
    import subprocess
    import sys
    import textwrap

    code = """
        import bpy
        import numpy as np
        from roboaide.render.lumen_stage import compact_materials, coordinates, split_indicator, surface
        mats = [dict(name=f"Surface{i}", color=[1, 0, 0]) for i in range(5)]
        mats[3]["texture"] = 5
        mats[4]["name"] = "Tea"
        kept, mapped = compact_materials(mats, range(5), {1})
        assert kept == [0, 1, 3, 4]
        assert mapped == {0: 0, 1: 1, 2: 0, 3: 2, 4: 3}
        # The indicator crosses both triangles, but no original vertex is inside.
        quad = np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
        uv = quad[:, :2]
        faces = np.array([[0,1,2],[2,3,0]])
        normal = np.tile([0.,0.,1.], (4,1))
        for mask, width in [(dict(axis="y",min=.018,max=.022),.004), (dict(min=.1,axis='x'),.9)]:
            parts = dict(split_indicator(quad,quad,normal,uv,faces,mask))
            for lit in (False, True):
                pos, n, coords, triangles = parts[lit]
                np.testing.assert_allclose(coords,pos[:,:2])
                a,b,c = pos[triangles].transpose(1,0,2)
                winding = np.cross(b-a,c-a)[:,2]
                assert (winding>0).all()
                np.testing.assert_allclose(winding.sum()/2, width if lit else 1-width)
        m = bpy.data.materials.new('lcd')
        m.use_nodes = True
        nodes, links = m.node_tree.nodes, m.node_tree.links
        control = nodes.new('ShaderNodeValue')
        control.name = 'emit_value'
        control.outputs[0].default_value = .3
        nodes.get('Principled BSDF').inputs['Emission Color'].default_value = (1, .3, .1, 1)
        np.testing.assert_allclose(surface(m)[-1], [.3,.09,.03],atol=1e-7)
        tex = nodes.new('ShaderNodeTexImage')
        tex.name = 'vt_image'
        tc = nodes.new('ShaderNodeTexCoord')
        split = nodes.new('ShaderNodeSeparateXYZ')
        merge = nodes.new('ShaderNodeCombineXYZ')
        flip = nodes.new('ShaderNodeMath')
        flip.operation = 'SUBTRACT'
        flip.inputs[0].default_value = 1.
        links.new(tc.outputs['Generated'], split.inputs[0])
        links.new(split.outputs['X'], flip.inputs[1])
        links.new(flip.outputs[0], merge.inputs['X'])
        links.new(split.outputs['Z'], merge.inputs['Y'])
        links.new(merge.outputs[0], tex.inputs[0])
        xyz = np.array([[.15,.4061,.37],[.25,.4061,.37],[.15,.4064,.4],[.25,.4064,.4]])
        uv = coordinates(None,tex,xyz,None,np.zeros((4,2)))
        np.testing.assert_allclose(uv,[[1,1],[0,1],[1,0],[0,0]])
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code)], check=True, timeout=60)


def test_exposure_locked_after_warmup_and_camera_cuts(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from roboaide.render import agent_view

    seen = []
    impl = lumen.LumenImages(None)
    impl.path = tmp_path
    (tmp_path / "lumen.json").write_text(json.dumps(dict(objects={"a": 1}, layers={"a": 2})))
    impl.scene = SimpleNamespace(packet=lambda *_: json.loads((tmp_path / "lumen.json").read_bytes()))
    impl.editor = SimpleNamespace(capture=lambda p: seen.append(dict(p)) or b"jpg")
    monkeypatch.setattr(agent_view, "_median_luminance", lambda *args: 0.55)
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
    assert len(seen) == 6
    assert [bool(p.get("cut")) for p in seen] == [False, False, False, True, False, True]
    assert seen[1]["settle"] and not seen[1]["layers"] and not seen[1]["objects"]
    assert seen[1]["ev"] == seen[2]["ev"] == seen[5]["ev"]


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


def test_static_mesh_sharing_and_independent_device_materials(tmp_path):
    """Compare both buffered and flushed geometry. No editor or GPU needed."""
    import subprocess
    import sys
    import textwrap

    code = """
        import json
        import struct
        import sys
        from pathlib import Path

        import bpy
        import numpy as np
        from roboaide.render.lumen_stage import Stage

        root = Path(sys.argv[1])
        stage = Stage(root, {})
        a = stage.material(bpy.data.materials.new("plain-a"))
        b = stage.material(bpy.data.materials.new("plain-b"))
        lcd = bpy.data.materials.new("display")
        stage.track_mats[lcd] = None
        live = stage.material(lcd)

        def emit(mid, offset=0., uv=0., normal=0., reverse=False, skin=False):
            pos = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]) + offset
            normals = np.tile([0., normal, 1.], (3, 1))
            tex = np.zeros((3, 2)) + uv
            indices = np.array([[0, 2, 1] if reverse else [0, 1, 2]])
            ob = object()
            stage.emit(ob, {mid: [(pos, normals, tex, indices)]}, {ob} if skin else set())

        emit(a)
        size = len(stage.data)
        emit(b, offset=1e-7)
        assert len(stage.data) == size
        stage.write_chunk()
        emit(b)
        emit(a, offset=.001)
        emit(a, normal=.001)
        emit(a, uv=.01)
        emit(a, reverse=True)
        emit(live)
        emit(live)
        emit(a, skin=True)
        stage.write_chunk()
        assert stage.instances == {"Part00001":"Part00000", "Part00002":"Part00000"}
        assert len(stage.tracks) == 10
        for path in stage.chunks:
            raw = (root / path).read_bytes()
            length, json_size = struct.unpack_from("<II", raw, 8)
            assert length == len(raw)
            graph = json.loads(raw[20:20+json_size])
            assert len(graph["accessors"]) == len(graph["meshes"]) * 4
            for view in graph["bufferViews"]:
                assert view["byteOffset"] + view["byteLength"] <= len(raw) - json_size - 28

        # A masked lamp creates two material definitions with a common PBR
        # block. Texture 1 is local texture 0 when texture 0 is absent.
        stage = Stage(root, {})
        for pixel in (b"unused", b"wanted"):
            index = len(stage.image_bytes)
            stage.image_bytes.append(pixel)
            stage.add("images", dict(bufferView=index, mimeType="image/jpeg"))
            stage.add("textures", dict(source=index))
        pbr = dict(baseColorTexture=dict(index=1))
        on = stage.add("materials", dict(name="Surface00000", pbrMetallicRoughness=pbr))
        off = stage.add("materials", dict(name="Unlit00000", pbrMetallicRoughness=pbr))
        emit(on)
        emit(off, offset=.2)
        stage.write_chunk()
        raw = (root / stage.chunks[0]).read_bytes()
        json_size = struct.unpack_from("<I", raw, 12)[0]
        graph = json.loads(raw[20:20+json_size])
        assert len(graph["images"]) == 1
        assert raw[28+json_size:].startswith(b"wanted")
        assert all(m["pbrMetallicRoughness"]["baseColorTexture"]["index"] == 0 for m in graph["materials"])
        assert pbr["baseColorTexture"]["index"] == 1
    """
    subprocess.run([sys.executable, "-c", textwrap.dedent(code), str(tmp_path)], check=True, timeout=60)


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
    assert not fluid_layers([dict(sample, rate_lps=0)], [], {}, {})
    assert not fluid_layers([dict(sample, z=1.2)], [], {}, {})
    assert len(jet_geometry(dict(sample, onto="solid"))[1]) < len(jet_geometry(sample)[1])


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


def test_cycle_still_reused_without_export_until_a_change():
    from types import SimpleNamespace as NS
    from unittest.mock import Mock

    import numpy as np

    from roboaide.render.agent_view import BlenderImages

    av = NS(
        br=NS(last_stat={}, wait_idle=lambda: None),
        ae_dv={},
        ae_last=0.0,
        last_ae=[],
        render_many=Mock(side_effect=[[b"a"], [b"b"], [b"c"], [b"d"]]),
    )
    renderer = BlenderImages()
    renderer._view = lambda backend: av
    state = {"text:clock": "12:00"}
    renderer._state = lambda _: state
    data = NS(**{k: np.zeros(3) for k in ("qpos", "mocap_pos", "mocap_quat", "cam_xpos", "cam_xmat")})
    b = NS(model=NS(geom_rgba=np.ones(4)), t=0, data=data)
    args = b, dict(mj_camera="head"), (854, 640)
    renderer.prime(*args)
    assert renderer.render(*args) == b"a"
    state["text:clock"] = "12:01"
    assert renderer.render(*args) == b"b"
    assert renderer.render(*args) == b"b"
    data.qpos[0] = 1
    assert renderer.render(*args) == b"c"
    assert renderer.render(b, dict(mj_camera="wrist"), (854, 480)) == b"d"
    assert av.render_many.call_count == 4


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


def test_lumen_runtime_does_not_launch_blender_on_pack_miss(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS

    from roboaide.render import blender, lumen_assets

    def scene(*args):
        (tmp_path / "static.json").write_text('{"look":{}}')
        return object(), {}

    def forbidden(*args, **kwargs):
        raise AssertionError("Runtime attempted to start Blender")

    monkeypatch.setattr(lumen_assets, "cache_root", lambda: tmp_path / "packs")
    monkeypatch.setattr(lumen_assets, "fingerprint", lambda *a: "b" * 64)
    monkeypatch.setattr(lumen_assets, "prepare_scene", scene)
    monkeypatch.setattr(lumen_assets, "physical_look", lambda backend, look: look)
    monkeypatch.setattr(blender, "BlenderRenderer", forbidden)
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
