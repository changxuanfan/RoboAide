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
    impl.br = SimpleNamespace(settings={}, _send=lambda *_: None)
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
    worker.write(pose, tmp_path / "delayed.npz")
    with np.load(tmp_path / "live.npz") as live, np.load(tmp_path / "delayed.npz") as delayed:
        assert live.files == delayed.files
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

    def key(offset=0., gap=2e-7, obstacle=1, size=1.0, other=()):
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
    assert first[0] == 0.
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
