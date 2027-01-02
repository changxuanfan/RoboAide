"""Portable openings, cache isolation and version checks without UE or Blender."""

import hashlib
import json
import os
from types import SimpleNamespace

import pytest

from robocare import paths
from robocare.harness import fetch
from robocare.render import lumen_assets, lumen_bundle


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


@pytest.mark.parametrize(
    "item", [{"/export": 1}, {"input": "/export/file"}, {"path": "C:/export/file"}, {"path": "file:///export"}]
)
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

    from robocare.render import rigs, standard

    spec = dict(objects=[], skins=[], look=dict(assets=[]))
    oil = dict(shape="body", name="bottle", kind="water", height=0.1)
    jet = dict(shape="jet", name="tap", top=[0.0, 0.0, 1.0], z=0.45, rate_lps=0.1)
    original = {"liquid:shapes": [oil, jet], "visible:lamp": True}
    updated = {"liquid:shapes": [dict(oil, kind="oil"), dict(jet, z=0.625)], "visible:lamp": True}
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
    assert updated["liquid:shapes"][1]["z"] == 0.625
    other = {**updated, "visible:lamp": False}
    assert lumen_assets._assembly_state(spec, other) is other
    assert lumen_assets._assembly_state(dict(spec, geometry_sha256="edited"), updated) is updated
    for change in (dict(z=2.0), dict(rate_lps=0.2), dict(name="shower")):
        other = {"liquid:shapes": [oil, dict(jet, **change)], "visible:lamp": True}
        assert lumen_assets._assembly_state(spec, other) is other


def test_pack_rejects_stale_request_index_without_rewriting_it(tmp_path, monkeypatch):
    row = dict(id="S01-01", robot="g1", ordinal=0, sha256="current")
    monkeypatch.setattr(lumen_bundle.catalog, "requests", lambda: [row])
    path = tmp_path / "openings.json"
    old = {"s01-01": dict(robot="g1", episode=0, sha256="before", layout="a" * 64)}
    path.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="Unindexed opening"):
        lumen_bundle.read_openings(tmp_path)
    assert json.loads(path.read_bytes()) == old
    path.write_text("{}")
    with pytest.raises(ValueError, match="opening list"):
        lumen_bundle.read_openings(tmp_path)


def test_installed_openings_match_each_catalog_request():
    from pathlib import Path

    from robocare import catalog

    folder = Path(paths.ASSETS) / "visual"
    if not (folder / "openings.json").is_file():
        pytest.skip("requires installed visual openings")
    entries = lumen_bundle.read_openings(folder)
    rows = catalog.requests()
    assert set(entries) == {row["id"].lower() for row in rows}
    for row in rows:
        entry = entries[row["id"].lower()]
        fields = {"layout"} if row["scene"] == "home" else {"layout", "full_home"}
        assert entry.keys() == fields | lumen_bundle._identity(row).keys()
        for field in fields:
            assert (folder / "layouts" / (entry[field] + ".json.zst")).is_file()


def test_liquid_lookup_only_allows_one_axis_rounding_unit():
    old = dict(shape="body", kind="water", name="water_spare1_water", axis=[-0.0024, 0.0003, 1.0], height=0.1)
    current = dict(old, axis=[-0.0023, 0.0003, 1.0])
    assert lumen_assets._same_liquid_bindings([old], [current])
    for change in (dict(height=0.1001), dict(axis=[-0.0022, 0.0003, 1.0]), dict(name="other"), dict(kind="oil")):
        assert not lumen_assets._same_liquid_bindings([old], [dict(current, **change)])


def test_liquid_lookup_allows_one_rounding_unit_at_a_running_outlet():
    old = dict(shape="jet", kind="water", name="shower_hand", top=[-4.8085, 1.8446, 0.4638], z=0.45, rate_lps=0.08)
    current = dict(old, top=[-4.8085, 1.8445, 0.4638])
    assert lumen_assets._same_liquid_bindings([old], [current])
    assert lumen_assets._same_liquid_bindings([old], [dict(current, z=0.3)])
    for change in (dict(top=[-4.8085, 1.8444, 0.4638]), dict(top=None), dict(rate_lps=0.1), dict(name="tap")):
        assert not lumen_assets._same_liquid_bindings([old], [dict(current, **change)])


def test_lamp_colour_and_switch_changes_invalidate_static_identity():
    from robocare.render import standard

    spec = dict(objects=[], skins=[], look=dict(assets=[]))

    def key(value):
        return standard.layout(spec, {"emission:s06/ceiling_main_glow": value})[1]

    assert len({key([1, 1, 0.9, 0.75]), key([1, 1, 0.72, 0.4]), key([0, 1, 0.72, 0.4])}) == 3
