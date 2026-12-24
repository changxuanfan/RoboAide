"""Portable openings, cache isolation and version checks without UE or Blender."""
import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from roboaide import paths
from roboaide.harness import fetch
from roboaide.render import lumen_assets, lumen_bundle


def test_portable_identity_tracks_content_across_installs(tmp_path, monkeypatch):
    def key(root, tag, value):
        root.mkdir(exist_ok=True)
        (root / "static.npz").write_bytes(b"same layout")
        asset = root / "assets" / "mesh.glb"
        asset.parent.mkdir(exist_ok=True)
        monkeypatch.setattr(paths, "ASSETS", str(asset.parent))
        if tag == "author":
            asset.write_bytes(b"source")
        generated = root / "skin_uv" / f"skin_{tag}.png"
        generated.parent.mkdir(exist_ok=True)
        generated.write_bytes(value)
        os.utime(generated, (10, 10) if tag == "author" else (100, 100))
        spec = dict(look=dict(source=str(asset), skin=str(generated), machine=dict(cache_dir=str(root))))
        return lumen_assets.fingerprint(root, spec, {}, portable=True)

    before = key(tmp_path / "build", "author", b"first")
    assert key(tmp_path / "run", "local", b"first") == before
    assert key(tmp_path / "run", "local", b"other") != before


def test_shared_blobs_relocate_and_verify(tmp_path, monkeypatch):
    pack, release, work = (tmp_path / name for name in ("pack", "release", "work"))
    pack.mkdir()
    work.mkdir()
    monkeypatch.setattr(paths, "ASSETS", str(tmp_path / "build"))
    bindings = dict(font=f"{paths.ASSETS}/library/font.ttf")
    (pack / "bindings.json").write_text(json.dumps(bindings))
    (pack / "lumen.json").write_text(json.dumps(dict(chunks=["lumen000.glb"])))
    (pack / "lumen-meta.json").write_text("{}")
    for name in ("heads.npz", "lumen000.glb", "excluded.blend"):
        (pack / name).write_bytes(name.encode())
    index = lumen_bundle.publish(pack, release, "test")
    lumen_bundle.publish(pack, release, "second")
    assert len(list((release / "files").iterdir())) == 5
    assert not any(str(tmp_path).encode() in p.read_bytes() for p in release.rglob("*") if p.is_file())
    monkeypatch.setattr(paths, "ASSETS", str(tmp_path / "runtime"))
    lumen_bundle.mount(work, release, "test")
    assert json.loads((work / "bindings.json").read_bytes())["font"] == f"{paths.ASSETS}/library/font.ttf"
    assert (work / "lumen000.glb").read_bytes() == b"lumen000.glb"
    assert not (work / "excluded.blend").exists()
    (release / "files" / json.loads(index.read_text())["lumen000.glb"]).write_bytes(b"broken")
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="Damaged"):
        lumen_bundle.mount(other, release, "test")


def test_published_inputs_never_start_compiler_or_access_cache(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        pytest.fail("touched local cache or Blender")

    def scene(model, folder, look):
        (tmp_path / "static.json").write_text(json.dumps(dict(look=look)))
        return "export", {}

    monkeypatch.setattr(lumen_assets, "cache_root", fail)
    monkeypatch.setattr(lumen_assets, "_compile", fail)
    monkeypatch.setattr(lumen_assets, "prepare_scene", scene)
    monkeypatch.setattr(lumen_assets, "physical_look", lambda b, v: v)
    monkeypatch.setattr(lumen_assets, "fingerprint", lambda *a, **k: "missing")
    with pytest.raises(FileNotFoundError, match="Missing published"):
        lumen_assets.prepare(tmp_path, SimpleNamespace(model=None), SimpleNamespace(look={}, published=tmp_path), {})


def test_lumen_checks_every_source_input(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text("{}")

    files = {name: {"sha256": hashlib.sha256(b"ok").hexdigest()} for name in ("mesh.glb", "collision.npz")}
    monkeypatch.setattr(fetch, "read_pack_manifest", lambda *a, **kw: dict(files=files))
    (tmp_path / "collision.npz").write_bytes(b"ok")
    assert fetch.check_manifest(tmp_path)
    (tmp_path / "mesh.glb").write_bytes(b"ok")
    assert not fetch.check_manifest(tmp_path)
    (tmp_path / "collision.npz").write_bytes(b"changed")
    assert fetch.check_manifest(tmp_path)


@pytest.mark.parametrize("item", [{"/export": 1}, {"input": "/export/file"},
                                  {"path": "C:/export/file"}, {"path": "file:///export"}])
def test_machine_paths_rejected_in_release(tmp_path, item):
    (tmp_path / "lumen-meta.json").write_text(json.dumps(item))
    with pytest.raises(ValueError, match="Non-portable"):
        lumen_bundle.publish(tmp_path, tmp_path / "dist", "test")


def test_local_pack_tracks_part_and_binding_content(tmp_path):
    (tmp_path / "static.npz").write_bytes(b"physics")
    mesh = tmp_path / "mesh.glb"
    mesh.write_bytes(b"first")
    spec = dict(look=dict(assets=[dict(file=str(mesh))]))

    def key():
        return lumen_assets.fingerprint(tmp_path, spec, {})

    start = key()
    os.utime(mesh, (12, 12))
    assert key() == start
    mesh.write_bytes(b"other")
    os.utime(mesh, (12, 12))
    changed = key()
    assert changed != start
    (tmp_path / "visual.json").write_bytes(b"{}")
    assert changed != key()


def test_liquid_corrections_reuse_only_exact_static_inputs(tmp_path, monkeypatch):
    import zstandard

    from roboaide.render import rigs, standard

    spec = dict(objects=[], skins=[], look=dict(assets=[]))
    oil = dict(shape="body", name="bottle", kind="water", height=.1)
    jet = dict(shape="jet", name="tap", top=[0., 0., 1.], z=.45, rate_lps=.1)
    original = {"liquid:shapes": [oil, jet], "visible:lamp": True}
    updated = {"liquid:shapes": [dict(oil, kind="oil"), dict(jet, z=.625)], "visible:lamp": True}
    key = standard.layout(spec, original)[1]
    root = tmp_path / "visual"
    (root / "layouts").mkdir(parents=True)
    (root / "index.json").write_text(json.dumps({rigs.rig_id(spec): [key]}))
    payload = json.dumps(dict(opening=original)).encode()
    (root / "layouts" / (key + ".json.zst")).write_bytes(zstandard.ZstdCompressor().compress(payload))
    rigs.build([(key, spec, original)], root / "rigs.json.zst", root=tmp_path)
    monkeypatch.setattr(paths, "ASSETS", str(tmp_path))
    assert lumen_assets._assembly_state(spec, updated) == original
    assert updated["liquid:shapes"][0]["kind"] == "oil"
    assert updated["liquid:shapes"][1]["z"] == .625
    other = {**updated, "visible:lamp": False}
    assert lumen_assets._assembly_state(spec, other) is other
    assert lumen_assets._assembly_state(dict(spec, geometry_sha256="edited"), updated) is updated
    for change in (dict(z=2.), dict(rate_lps=.2), dict(name="shower")):
        other = {"liquid:shapes": [oil, dict(jet, **change)], "visible:lamp": True}
        assert lumen_assets._assembly_state(spec, other) is other


def test_data90_request_revision_is_bound_to_both_complete_indexes(tmp_path, monkeypatch):
    def encode(data):
        return (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()

    path = tmp_path / "openings.json"
    old = {"s01-01": dict(robot="g1", episode=0, sha256="before", layout="a" * 64)}
    updated = {"s01-01": dict(old["s01-01"], sha256="after")}
    current = {"s01-01": dict(sha256="after")}
    path.write_bytes(encode(old))
    monkeypatch.setattr(lumen_bundle, "_DATA90_OPENINGS", hashlib.sha256(encode(old)).hexdigest())
    monkeypatch.setattr(lumen_bundle, "_CARE_OPENINGS", hashlib.sha256(encode(updated)).hexdigest())
    assert lumen_bundle.read_openings(tmp_path, current) == updated
    assert path.read_bytes() == encode(old)
    with pytest.raises(ValueError, match="Unknown request revision"):
        lumen_bundle.read_openings(tmp_path, {"s01-01": dict(sha256="unknown")})
    with pytest.raises(ValueError, match="opening list"):
        lumen_bundle.read_openings(tmp_path, {})
    # Other packs go through the ordinary per-request identity check.
    old["s01-01"]["layout"] = "b" * 64
    path.write_bytes(encode(old))
    assert lumen_bundle.read_openings(tmp_path, current) == old


def test_installed_openings_match_each_catalog_request():
    from pathlib import Path

    from roboaide import catalog

    folder = Path(paths.ASSETS) / "visual"
    if not (folder / "openings.json").is_file():
        pytest.skip("requires installed visual openings")
    entries = lumen_bundle.read_openings(folder)
    rows = catalog.requests()
    assert set(entries) == {row["id"].lower() for row in rows}
    for row in rows:
        entry = entries[row["id"].lower()]
        assert entry == dict(lumen_bundle._identity(row), layout=entry["layout"])
        assert (folder / "layouts" / (entry["layout"] + ".json.zst")).is_file()
