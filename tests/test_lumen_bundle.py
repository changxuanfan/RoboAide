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
        asset = root / "assets" / "chair.blend"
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


def test_lumen_subset_checks_every_non_blender_input(tmp_path, monkeypatch):
    (tmp_path / "manifest.json").write_text("{}")
    files = {name: {"sha256": hashlib.sha256(b"ok").hexdigest()} for name in ("look.blend", "collision.npz")}
    monkeypatch.setattr(fetch, "read_pack_manifest", lambda *a, **kw: dict(files=files))
    (tmp_path / "collision.npz").write_bytes(b"ok")
    assert fetch.check_manifest(tmp_path)
    assert not fetch.check_manifest(tmp_path, lumen_only=True)
    (tmp_path / "collision.npz").write_bytes(b"changed")
    assert fetch.check_manifest(tmp_path, lumen_only=True)


@pytest.mark.parametrize("item", [{"/export": 1}, {"input": "/export/file"},
                                  {"path": "C:/export/file"}, {"path": "file:///export"}])
def test_machine_paths_rejected_in_release(tmp_path, item):
    (tmp_path / "lumen-meta.json").write_text(json.dumps(item))
    with pytest.raises(ValueError, match="Non-portable"):
        lumen_bundle.publish(tmp_path, tmp_path / "dist", "test")
