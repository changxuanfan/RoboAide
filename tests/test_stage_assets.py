"""The authoring path should reproduce the same bytes on a second machine."""

import hashlib
import json

import pytest

from roboaide.physics import asset_index
from tools.pack_assets import pack
from tools.stage_assets import stage


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "assets"
    obj = d / "objects" / "cup"
    obj.mkdir(parents=True)
    (obj / "object.json").write_text('{"about":{"kind":"vessel","licence":"CC0-1.0"}}')
    asset_index.write(d)
    files = {}
    for f in d.rglob("*"):
        if f.is_file():
            files[f.relative_to(d).as_posix()] = dict(
                bytes=f.stat().st_size,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                licence="CC0-1.0",
                attribution="Fixture",
            )
    (d / "manifest.json").write_text(json.dumps(dict(version="1", files=files)))
    return d


def test_preview_then_apply(root, tmp_path):
    previous = (root / "manifest.json").read_bytes()
    name = "objects/cup/object.json"
    (root / name).write_text('{"about":{"kind":"mug","licence":"CC0-1.0"}}')
    (root / "readme.txt").write_text("New work")
    edits = {name: {}, "readme.txt": {"licence": "MIT", "attribution": "Test"}}
    digest = stage(root, "2", edits)
    assert previous == (root / "manifest.json").read_bytes()
    assert asset_index.check(root)
    assert stage(root, "2", edits, apply=True) == digest
    assert not asset_index.check(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    assert manifest["parent_manifest_sha256"] == hashlib.sha256(previous).hexdigest()
    assert pack(root, tmp_path / "archive")["manifest_sha256"] == digest
    (root / "readme.txt").rename(root / "description.txt")
    stage(root, "3", {"readme.txt": None, "description.txt": {"from": "readme.txt"}}, apply=True)
    assert pack(root, tmp_path / "revised")["version"] == "3"


@pytest.mark.parametrize("failure", ["missing", "unreviewed", "extra", "symlink", "uncredited", "version", "rename"])
def test_unapproved_edits_leave_metadata_untouched(root, failure):
    saved = {name: (root / name).read_bytes() for name in ("objects_index.json", "manifest.json")}
    name = "objects/cup/object.json"
    edits = {}
    if failure == "missing":
        (root / name).unlink()
    if failure == "unreviewed":
        (root / name).write_text('{"about":{"kind":"bowl","licence":"CC0-1.0"}}')
    if failure == "symlink":
        (root / "link").symlink_to(root / name)
    if failure in ("extra", "uncredited", "rename"):
        (root / "extra").write_text("different")
        if failure != "extra":
            edits["extra"] = {"from": name} if failure == "rename" else {}
    with pytest.raises(ValueError):
        stage(root, "1" if failure == "version" else "2", edits, apply=True)
    for path, content in saved.items():
        assert (root / path).read_bytes() == content
