"""Incremental UE inputs and runtime validation without a local editor."""

import hashlib
import json
import shutil
import struct

import pytest

from robocare.render import lumen_bundle as bundle
from tools import lumen_library as library


def _glb(delta=0, color=1, slot=0, texture=b"rgb", blend=False):
    data = bytearray()
    views, accessors = [], []

    def view(value):
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(value)))
        data.extend(value)
        data.extend(b"\0" * (-len(data) % 4))
        return len(views) - 1

    def floats(x, y, z):
        accessors.append(dict(bufferView=view(struct.pack("<3f", x, y, z)), type="VEC3", count=1, componentType=5126))
        return len(accessors) - 1

    images = [dict(bufferView=view(texture), mimeType="image/jpeg")]
    accessors.append(dict(bufferView=view(struct.pack("<3I", 0, 0, 0)), type="SCALAR", count=3, componentType=5125))
    materials, meshes = [], []
    for i in range(3):
        pbr = dict(baseColorFactor=[color if i == 1 else 1, 1, 1, 1], baseColorTexture={"index": 0})
        materials.append(dict(name=f"Surface{slot + i:05}", pbrMetallicRoughness=pbr))
        if blend and i == 0:
            materials[-1]["alphaMode"] = "BLEND"
            pbr["baseColorFactor"][3] = 0.28
        attrs = dict(POSITION=floats(1 + (delta if i == 1 else 0), 0, 0), NORMAL=floats(0, 0, 1))
        meshes.append(dict(name=f"Part{i}", primitives=[dict(material=i, attributes=attrs, indices=0)]))
    doc = dict(
        asset={"version": "2.0"},
        bufferViews=views,
        accessors=accessors,
        materials=materials,
        textures=[dict(source=0)],
        images=images,
        meshes=meshes,
    )
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + len(data), len(head), b"JSON")
        + head
        + struct.pack("<I4s", len(data), b"BIN\0")
        + data
    )


def _export(tmp_path, key, **options):
    pack = tmp_path / "pack"
    pack.mkdir(exist_ok=True)
    (pack / "lumen000.glb").write_bytes(_glb(**options))
    (pack / "lumen.json").write_text(json.dumps(dict(chunks=["lumen000.glb"], objects={"Part0": [key[0]]})))
    (pack / "lumen-meta.json").write_text("{}")
    (pack / "bindings.json").write_text("{}")
    (pack / "heads.npz").write_bytes(b"eyes")
    bundle.publish(pack, tmp_path / "source", key * 64)


@pytest.fixture
def builds(monkeypatch):
    calls = []

    def compile_groups(work, jobs, **kwargs):
        for job in jobs:
            meshes = library.Chunk(job).doc["meshes"]
            calls.append([m["name"] for m in meshes])
            folder = work / "RoboCareRenderer/Content/Online" / job.stem / "StaticMeshes"
            folder.mkdir(parents=True)
            registry = {}
            for row in meshes:
                name = job.stem if len(meshes) == 1 else row["name"]
                registry[name] = f"/Game/Online/{job.stem}/StaticMeshes/{name}.{name}"
                (folder / (name + ".uasset")).write_bytes(name.encode())
            (work / (job.name + ".json")).write_text(json.dumps(registry))

    monkeypatch.setattr(bundle, "native_version", lambda: dict(engine="local"))
    monkeypatch.setattr(library, "compile_groups", compile_groups)
    return calls


def test_move_relabel_and_edit_one_object(tmp_path, builds):
    source, dest = tmp_path / "source", tmp_path / "library"
    _export(tmp_path, "a")
    library.build(source, dest)
    first = json.loads((dest / ("a" * 64 + ".json")).read_text())
    _export(tmp_path, "b", delta=1e-6, slot=5)
    library.build(source, dest)
    second = json.loads((dest / ("b" * 64 + ".json")).read_text())
    assert first["meshes"] == second["meshes"]
    assert first["files"]["lumen.json"] != second["files"]["lumen.json"]
    assert second["aliases"]["Part1"] == {"Surface00001": "Surface00006"}
    _export(tmp_path, "c", delta=0.001)
    library.build(source, dest)
    library.build(source, dest)
    third = json.loads((dest / ("c" * 64 + ".json")).read_text())
    assert [k for k, v in first["meshes"].items() if third["meshes"][k] != v] == ["Part1"]
    assert builds == [["Part0", "Part1", "Part2"], ["Part1"]]
    assert not list(dest.rglob("*.glb"))
    assert not any(str(tmp_path).encode() in f.read_bytes() for f in dest.rglob("*.json"))


def test_material_and_texture_invalidation(tmp_path, builds):
    for key, opts in [("a", {}), ("b", dict(color=0.5)), ("c", dict(texture=b"different"))]:
        _export(tmp_path, key, **opts)
        library.build(tmp_path / "source", tmp_path / "library")
    assert builds == [["Part0", "Part1", "Part2"], ["Part1"], ["Part0", "Part1", "Part2"]]


def test_prefetch_is_only_a_hint_and_unreal_inputs_are_checked(tmp_path, builds, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "library"
    _export(tmp_path, "a")
    _export(tmp_path, "b", delta=0.1)
    library.build(source, dest)
    shutil.rmtree(source)
    (dest / "preload.json").write_text(json.dumps({"home/g1": "a" * 64}))
    work = tmp_path / "runtime"
    work.mkdir()
    bundle.preload(dest, work, "home/g1")
    bundle.mount(work, dest, "b" * 64)
    assert json.loads((work / "lumen.json").read_text())["objects"]["Part0"] == ["b"]
    other = tmp_path / "other"
    other.mkdir()
    index = json.loads((dest / ("b" * 64 + ".json")).read_text())
    group = next(iter(index["groups"]))
    next((dest / "Online" / group).rglob("*.uasset")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Damaged native"):
        bundle.mount(other, dest, "b" * 64)
    monkeypatch.setattr(bundle, "native_version", lambda: dict(engine="other"))
    with pytest.raises(ValueError, match="matching Unreal"):
        bundle.mount(other, dest, "a" * 64)


def test_input_hash_rejected_before_build(tmp_path, builds):
    _export(tmp_path, "a")
    blob = tmp_path / "source/files" / hashlib.sha256(_glb()).hexdigest()
    blob.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Damaged"):
        library.build(tmp_path / "source", tmp_path / "dest")
    assert builds == []


def test_standard_parts_are_portable_and_split_on_edit(tmp_path):
    """Two owners may independently edit an initially shared mesh."""
    import zstandard

    from robocare.render import standard

    visual = tmp_path / "visual/layouts"
    visual.mkdir(parents=True)
    entries = []
    for obj in ("lamp", "toy"):
        source = tmp_path / "objects" / obj / "mesh.glb"
        source.parent.mkdir(parents=True)
        source.write_bytes(_glb())
        entries.append(dict(body=obj + "_base", object=obj, part="Part0"))
    spec = dict(objects=[], skins=[], look=dict(assets=entries))
    recipe = dict(
        bodies=standard.bodies(spec),
        opening={},
        bindings={},
        aux={},
        meta={},
        scene=dict(instances={"second": "first"}, chunks=["lumen000.glb"]),
        groups=[[["objects/lamp/mesh.glb", "Part0", "first", ["Lamp"]]]],
        copies={"second": ["objects/toy/mesh.glb", "Part0", ["Toy"]]},
    )
    _, key = standard.layout(spec, {})
    (visual / (key + ".json.zst")).write_bytes(zstandard.ZstdCompressor().compress(json.dumps(recipe).encode()))
    work = tmp_path / "scene"
    work.mkdir()
    standard.assemble(work, spec, {}, root=tmp_path)
    first = library.Chunk(work / "lumen000.glb")
    assert len(first.doc["meshes"]) == 1
    assert json.loads((work / "lumen.json").read_bytes())["instances"] == {"second": "first"}
    source.write_bytes(_glb(texture=b"changed"))
    standard.assemble(work, spec, {}, root=tmp_path)
    second = library.Chunk(work / "lumen000.glb")
    assert [m["name"] for m in second.doc["materials"]] == ["Lamp", "Toy"]
    assert second.materials[0] == first.materials[0] != second.materials[1]
    assert not json.loads((work / "lumen.json").read_bytes())["instances"]


def test_rig_lookup_ignores_generated_geom_ids_only():
    from robocare.render.standard import rig_id

    def rig(n, name=None):
        return rig_id(dict(objects=[dict(name=name or f"geom{n}", v=f"gv{n}", f=f"gf{n}")], skins=[]))

    assert rig(4) == rig(121)
    assert rig(1, "arm") == rig(3, "arm") != rig(3, "wrist")


def test_visual_inputs_reject_external_paths(tmp_path):
    from robocare.render import standard

    for value in ("../separate/mesh.glb", "/tmp/mesh.glb"):
        with pytest.raises(ValueError, match="pack-relative"):
            standard._file(tmp_path, value)


def test_face_and_support_selection_survives_a_move():
    from types import SimpleNamespace

    from robocare.render.resident_detail import head_signature
    from robocare.render.standard import variant_id

    def key(position, support, expression=0, reverse=False):
        parts = [dict(name=name, V=[[x, 0.0, 0.0]], F=[[0, 1, 2]]) for name, x in (("eyes", position), ("skin", 0.0))]
        head = SimpleNamespace(parts=parts[::-1] if reverse else parts, head_style=dict(blink=expression))
        return variant_id(
            dict(look=dict(skins={"person": {"head_signature": head_signature(head)}}, support_surfaces=support))
        )

    first = key(1.0, [1])
    assert first == key(1.0, [1], reverse=True)
    assert first != key(1.001, [1])
    assert first != key(1.0, [1], expression=1)
    assert first != key(1.0, [2])


def test_earlier_head_matches_only_known_skin_roundoff(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from robocare.render import resident_detail as rd

    def part(name):
        return dict(
            name=name, V=np.array([[0.0, 0.1, 0.2], [0.3, 0.4, 0.5], [0.6, 0.7, 0.8]], dtype="<f4"), F=[[0, 1, 2]]
        )

    skin, eyes = part("skin"), part("eyes")
    resident = SimpleNamespace(parts=[skin, eyes], head_style={"blink": 0})
    canonical = rd.head_signature(resident)
    skin["V"][0, 0] = 3.4e-16
    published = rd.head_signature(resident)
    assert published != canonical
    monkeypatch.setattr(rd, "_EARLIER_HEADS", {canonical: published})

    for value in (0.0, -0.0, 3.4e-16, 3.4e-16 + 1.6e-18, -1.6e-18):
        skin["V"][0, 0] = value
        before = skin["V"].tobytes()
        assert rd.head_signature(resident) == published
        assert skin["V"].tobytes() == before

    # Keep ordinary coordinates at full float32 precision, and never
    # canonicalize unregistered heads, other parts, topology or expression.
    for value in (1e-14, -1e-12, np.inf, np.nan):
        skin["V"][0, 0] = value
        assert rd.head_signature(resident) != published
    skin["V"][0, 0] = 0.0
    with monkeypatch.context() as ctx:
        ctx.setitem(skin, "F", [[0, 2, 1]])
        assert rd.head_signature(resident) != published
    eyes["V"][0, 0] = 1.6e-18
    assert rd.head_signature(resident) != published
    eyes["V"][0, 0] = 0.0
    resident.head_style["blink"] = 1
    custom = rd.head_signature(resident)
    assert custom != published
    skin["V"][0, 0] = 1.6e-18
    assert rd.head_signature(resident) != custom


def test_mapping_many_objects_does_not_pin_file_descriptors(tmp_path):
    from pathlib import Path

    source = tmp_path / "part.glb"
    source.write_bytes(_glb())
    descriptors = Path("/proc/self/fd")
    if not descriptors.exists():
        pytest.skip("Linux descriptor check")
    before = len(list(descriptors.iterdir()))
    chunks = [library.Chunk(source) for _ in range(32)]
    assert len(list(descriptors.iterdir())) < before + 4
    assert all(c.view(0).tobytes() == b"rgb" for c in chunks)


@pytest.fixture
def openings(tmp_path, monkeypatch):
    """Three task assignments share two openings and a single mesh batch."""
    import zstandard

    from robocare.render import standard
    from tools import bulk_prepare as bulk

    root = tmp_path / "assets"
    monkeypatch.setattr(bundle.paths, "ASSETS", str(root))
    rows = [dict(id=f"S01-0{i}", scene="s01", robot="g1", ordinal=0, sha256=str(i) * 64) for i in range(1, 4)]
    monkeypatch.setattr(bundle.catalog, "requests", lambda: rows)
    visual = root / "visual"
    for folder in ("layouts", "shared"):
        (visual / folder).mkdir(parents=True)
    (visual / "shared" / "heads.npz").write_bytes(b"eyes")
    mesh = root / "objects/lamp/mesh.glb"
    mesh.parent.mkdir(parents=True)
    mesh.write_bytes(_glb())

    actor = dict(body="lamp_base", object="lamp", part="Part0")
    spec = dict(objects=[], skins=[], look=dict(assets=[actor]))
    samples = []
    for i, row in enumerate(rows):
        state = {"emission:lamp": int(i == 2)}
        samples.append((row, spec, state))
        scene = dict(chunks=["lumen000.glb"], instances={}, objects={"Part0": None})
        recipe = dict(
            bodies=standard.bodies(spec),
            opening=state,
            bindings={},
            aux={"heads.npz": "heads.npz"},
            meta={},
            scene=scene,
            groups=[[["objects/lamp/mesh.glb", "Part0", "Part0", ["Lamp"]]]],
        )
        key = standard.layout(spec, state)[1]
        (visual / "layouts" / (key + ".json.zst")).write_bytes(
            zstandard.ZstdCompressor().compress(json.dumps(recipe).encode())
        )
    index = {
        row["id"].lower(): dict(bulk.lumen_bundle._identity(row), layout=standard.layout(spec, state)[1])
        for row, spec, state in samples
    }
    (visual / "openings.json").write_text(json.dumps(index))
    plan = [
        (
            dict(scene="s01", dev=dict(full_home=False)),
            [dict(task=r["id"].lower(), robot="g1", episode=0) for r in rows],
        )
    ]
    return plan, samples


@pytest.mark.parametrize("native", [False, True])
def test_bulk_selects_exact_layout_once_and_validates_before_launch(tmp_path, monkeypatch, openings, builds, native):
    from robocare.render import lumen_assets, standard
    from tools import bulk_prepare as bulk

    plan, samples = openings
    destination = tmp_path / "dest"
    writes = []
    original = standard.surface_detail.DetailAssembly.write

    def write(self, path):
        writes.append(path.name)
        original(self, path)

    monkeypatch.setattr(standard.surface_detail.DetailAssembly, "write", write)
    monkeypatch.setattr(lumen_assets, "cache_root", lambda: pytest.fail("unexpected per-world cache"))
    for _ in range(2):
        bulk.prepare(plan, destination, native=native, workers=1)
        bulk.check(plan, destination)
    assert writes == ["lumen000.glb"]
    assert builds == ([["Part0"]] if native else [])
    assert not list(destination.rglob("*.glb"))
    keys = [lumen_assets.fingerprint(tmp_path, spec, state, portable=True) for _, spec, state in samples]
    assert keys[0] == keys[1] != keys[2]
    assert len(list(destination.glob("?" * 64 + ".json"))) == 2
    for i, ((_, _, state), key) in enumerate(zip(samples, keys, strict=True)):
        work = tmp_path / str(i)
        work.mkdir()
        bundle.mount(work, destination, key)
        assert json.loads((work / "bindings.json").read_bytes())["initial"] == state

    (destination / (keys[2] + ".json")).unlink()
    with pytest.raises(ValueError, match="s01-03"):
        bulk.check(plan, destination)
    bulk.check([(plan[0][0], plan[0][1][:2])], destination)
    bulk.prepare(plan, destination, native=native, workers=1)
    bulk.check(plan, destination)
    assert builds == ([["Part0"]] if native else [])
    if native:
        next((destination / "Online").rglob("*.uasset")).unlink()
    else:
        next((destination / "files").iterdir()).write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Incomplete Lumen"):
        bulk.check(plan, destination)


def test_bulk_blocks_stale_openings_and_wrong_release(tmp_path, openings, builds):
    from tools import bulk_prepare as bulk

    plan, samples = openings
    destination = tmp_path / "library"
    bulk.prepare(plan, destination, native=True, workers=1)
    samples[0][0]["ordinal"] = 1
    with pytest.raises(ValueError, match="Unindexed opening"):
        bulk.check(plan, destination)
    samples[0][0]["ordinal"] = 0
    (destination / "library.json").write_text('{"engine":"other"}')
    with pytest.raises(ValueError, match="matching Unreal"):
        bulk.prepare(plan, destination, native=True, workers=1)
    (destination / "source.json").write_text("{}")
    with pytest.raises(ValueError, match="different asset releases"):
        bulk.check(plan, destination)
    (destination / "source.json").unlink()
    with pytest.raises(ValueError, match="Missing source.json"):
        bulk.check(plan, destination)


def test_native_gpu_workers_are_bounded_and_disjoint(tmp_path, monkeypatch):
    import threading

    jobs = [tmp_path / f"{i}.glb" for i in range(38)]
    for i, job in enumerate(jobs):
        job.write_bytes(bytes(1 + i))
    calls = {}
    start = threading.Barrier(2)

    def compile_groups(work, batch, *, gpu, cancel):
        if gpu not in calls:
            calls[gpu] = []
            start.wait(timeout=5)
        assert work.is_dir() and 0 < len(batch) <= 16
        calls[gpu].extend(batch)

    monkeypatch.setattr(library, "compile_groups", compile_groups)
    monkeypatch.setattr(library, "install_groups", lambda *_: None)
    library._compile_pending(tmp_path, jobs, tmp_path, [3, 7])
    assert sorted(calls) == [3, 7]
    assert sorted(calls[3] + calls[7]) == sorted(jobs)
    with pytest.raises(ValueError, match="distinct"):
        library._compile_pending(tmp_path, jobs, tmp_path, [1, 1])


def test_interrupted_import_salvages_complete_groups_and_resumes(tmp_path, monkeypatch, builds):
    source, dest = tmp_path / "source", tmp_path / "library"
    for key, delta in [("a", 0), ("b", 0.1)]:
        _export(tmp_path, key, delta=delta)
    compile_groups = library.compile_groups

    def interrupted(work, jobs, **kwargs):
        compile_groups(work, jobs[:1])
        raise RuntimeError("aborted native build")

    monkeypatch.setattr(library, "compile_groups", interrupted)
    with pytest.raises(RuntimeError, match="aborted native"):
        library.build(source, dest)
    assert len(list((dest / "Online").glob("*/receipt.json"))) == 1
    assert not list(dest.glob("?" * 64 + ".json"))
    abandoned = dest / ".lumen-stage-orphan"
    abandoned.mkdir()
    (abandoned / ".robocare-stage").touch()
    (abandoned / "Online").symlink_to(dest / "Online")
    unowned = dest / ".lumen-stage-foreign"
    unowned.mkdir()
    monkeypatch.setattr(library, "compile_groups", compile_groups)
    library.build(source, dest)
    assert not abandoned.exists() and unowned.exists()
    assert len(builds) == 2
    for key in ["a", "b"]:
        bundle.validate_opening(dest, key * 64)


def test_failed_save_restarts_only_unsaved_groups(tmp_path, monkeypatch, builds):
    for key, delta in [("a", 0), ("b", 0.1)]:
        _export(tmp_path, key, delta=delta)
    compile_groups = library.compile_groups
    attempts = []

    def transient(work, batch, *, gpu, cancel):
        assert gpu == 3
        attempts.append((work, batch))
        if len(attempts) == 1:
            compile_groups(work, batch[-1:])
            raise library.NativeSaveError("save failed")
        assert not attempts[0][0].exists()
        assert batch == attempts[0][1][:-1]
        compile_groups(work, batch)

    monkeypatch.setattr(library, "compile_groups", transient)
    library.build(tmp_path / "source", tmp_path / "library", gpus=[3])
    assert len(attempts) == len(builds) == 2
    for key in ["a", "b"]:
        bundle.validate_opening(tmp_path / "library", key * 64)


@pytest.mark.parametrize("failed_save, attempts", [(True, 3), (False, 1)])
def test_editor_error_is_bounded_and_never_publishes(tmp_path, monkeypatch, failed_save, attempts):
    from robocare.render import lumen

    _export(tmp_path, "a")
    workspaces = []

    class FailingEditor:
        def __init__(self, work, *, build, gpu, cancel):
            workspaces.append(work)
            report = {"error": "failure"}
            if failed_save:
                report["failed_save"] = build[0].name
            (work / "error.json").write_text(json.dumps(report))
            (work / "console.log").write_text("omitted" + "x" * 70000 + "\nError: diagnostic")

        def close(self):
            pass

    monkeypatch.setattr(lumen, "Editor", FailingEditor)
    monkeypatch.setattr(bundle, "native_version", lambda: dict(engine="local"))
    with pytest.raises(RuntimeError, match="Error: diagnostic") as err:
        library.build(tmp_path / "source", tmp_path / "library")
    assert len(workspaces) == attempts and all(not p.exists() for p in workspaces)
    assert "omitted" not in str(err.value)
    assert not list((tmp_path / "library").glob("?" * 64 + ".json"))


def test_bad_receipt_is_never_published_as_complete(tmp_path, monkeypatch, builds):
    source, dest = tmp_path / "source", tmp_path / "library"
    _export(tmp_path, "a")
    compile_groups = library.compile_groups

    def broken(work, jobs, **kwargs):
        compile_groups(work, jobs)
        next(work.rglob("Part0.uasset")).unlink()

    monkeypatch.setattr(library, "compile_groups", broken)
    with pytest.raises(ValueError, match="Unregistered Unreal asset"):
        library.build(source, dest)
    assert not list(dest.glob("?" * 64 + ".json"))
    monkeypatch.setattr(library, "compile_groups", compile_groups)
    library.build(source, dest)
    bundle.validate_opening(dest, "a" * 64)


def test_translucency_follows_source_edits_and_reused_instances(tmp_path):
    from robocare.render import standard

    for obj in ("glass", "paper"):
        (tmp_path / obj).write_bytes(_glb(blend=True))
    recipe = dict(
        bindings={},
        opening={},
        meta={},
        aux={},
        scene=dict(chunks=["pack.glb"], instances={"b": "a"}, translucent=["procedural"]),
        groups=[[["glass", "Part0", "a", ["Glass"]]]],
        copies={"b": ["paper", "Part0", ["Paper"]]},
    )
    # The builder need not run when the group has already been exported.
    standard._assemble(tmp_path, recipe, tmp_path, standard._loader(tmp_path), reuse=lambda *_: None)
    scene = json.loads((tmp_path / "lumen.json").read_bytes())
    assert set(scene["translucent"]) == {"a", "b", "procedural"}
    (tmp_path / "paper").write_bytes(_glb())
    standard._assemble(tmp_path, recipe, tmp_path, standard._loader(tmp_path))
    scene = json.loads((tmp_path / "lumen.json").read_bytes())
    assert not scene["instances"]
    assert set(scene["translucent"]) == {"a", "procedural"}


def test_regular_proxy_selection_follows_overlays_and_instances():
    from types import SimpleNamespace

    from robocare.render.standard import _regular_meshes

    source = SimpleNamespace(
        doc=dict(
            accessors=[
                dict(min=[0, 0, 0], max=[0.6, 0.5, 0.05]),
                dict(min=[0, 0, 0], max=[0.5, 0.4, 0]),
                dict(count=6),
                dict(count=60000),
                dict(min=[0, 0, 0], max=[0.6002, 0.5002, 0.0502]),
            ],
            materials=[{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        )
    )

    def load(owner, label):
        layers = {"body": [0], "body~1": [1], "book": [0, 4], "dense": [1]}
        return source, dict(
            primitives=[
                dict(attributes=dict(POSITION=i), indices=3 if label == "dense" else 2, material=0)
                for i in layers[label]
            ]
        )

    lookup = {
        tag: (owner, name, tag, [])
        for tag, owner, name in [
            ("base", "a", "body"),
            ("label", "a", "body~1"),
            ("other", "b", "body"),
            ("cover", "c", "book"),
            ("leaves", "a", "dense"),
        ]
    }
    assert _regular_meshes(lookup, {"copy": "base", "other-copy": "other"}, load) == [
        "base",
        "copy",
        "cover",
        "label",
    ]


def test_preserve_save_error_before_nanite_warnings(tmp_path):
    (tmp_path / "engine.log").write_text("LogSavePackage: Error: PackageSaveHash failed\n" + "Warning: Nanite\n" * 9000)
    (tmp_path / "console.log").write_text("Warning: generic message")
    assert "PackageSaveHash" in library._diagnostic(tmp_path)


def test_cancel_reaches_running_workers_before_thread_pool_join(tmp_path, monkeypatch):
    import threading
    from concurrent.futures import CancelledError

    both = threading.Barrier(2)
    stopped = threading.Event()

    def build(work, jobs, *, gpu, cancel):
        both.wait(timeout=5)
        if gpu == 1:
            raise RuntimeError("failed group")
        assert cancel.wait(5)
        stopped.set()
        raise CancelledError()

    jobs = [tmp_path / f"part{i}.glb" for i in range(2)]
    for job in jobs:
        job.write_bytes(b"data")
    monkeypatch.setattr(library, "compile_groups", build)
    with pytest.raises(RuntimeError, match="failed group"):
        library._compile_pending(tmp_path, jobs, tmp_path, [0, 1])
    assert stopped.is_set()


def test_connected_preparation_and_live_layout_agree(tmp_path, openings):
    from robocare.render import standard
    from tools import bulk_prepare as bulk

    plan, samples = openings
    _, spec, state = samples[0]
    room = standard.layout(spec, state)[1]
    layout = standard.layout(spec, samples[-1][2])[1]
    index = tmp_path / "assets/visual/openings.json"
    entries = json.loads(index.read_bytes())
    entries["s01-01"]["full_home"] = layout
    index.write_text(json.dumps(entries))
    one = plan[0][1][:1]
    for dev in [{}, {"full_home": True}, {"full_home": False}]:
        selected = bundle._selection([(dict(scene="s01", dev=dev), one)])
        expected = layout if dev.get("full_home", True) else room
        assert set(selected) == {expected}
        assert selected[expected][0] == bundle.published_key(expected)

    destination = tmp_path / "dest"
    destination.mkdir()
    (destination / "hints").mkdir()
    (destination / "files").mkdir(exist_ok=True)
    bulk._export((destination, tmp_path, layout, bundle.published_key(layout), {}))
    bundle.check([(dict(scene="s01"), one)], destination)
    with pytest.raises(ValueError, match="Incomplete Lumen"):
        bundle.check([(plan[0][0], one)], destination)
    entries["s01-01"]["full_home"] = "a" * 64
    index.write_text(json.dumps(entries))
    with pytest.raises(ValueError, match="Missing visual layout"):
        bundle._selection([(dict(scene="s01"), one)])
