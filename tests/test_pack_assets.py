"""A source pack must have identical shards across machines and worker counts."""

import hashlib
import json
import os

import pytest

from roboaide.harness import fetch
from tools.pack_assets import pack


def _pack(tmp_path):
    root = tmp_path / "source"
    (root / "visual").mkdir(parents=True)
    data = b"fixture"
    (root / "visual/a.bin").write_bytes(data)
    row = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), licence="MIT", attribution="Test")
    (root / "manifest.json").write_text(json.dumps(dict(version="1", files={"visual/a.bin": row})))
    return root


def test_reproducible_shards(tmp_path):
    root = _pack(tmp_path)
    a = pack(root, tmp_path / "first", workers=1)
    os.utime(root / "visual/a.bin", (123, 456))
    (root / "visual/a.bin").chmod(0o600)
    b = pack(root, tmp_path / "second", workers=4)
    assert a == b
    shard, = a["shards"]
    path = tmp_path / "first" / shard["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == shard["sha256"]
    assert fetch._unpack(str(path), str(tmp_path / "copy")) == 2
    assert (tmp_path / "copy/visual/a.bin").read_bytes() == b"fixture"


@pytest.mark.parametrize("change", ["extra", "link", "changed", "uncredited"])
def test_incomplete_pack_is_never_published(tmp_path, change):
    root = _pack(tmp_path)
    file = root / "visual/a.bin"
    if change == "extra":
        (root / "private").touch()
    elif change == "link":
        external = file.rename(tmp_path / "external")
        file.symlink_to(external)
    elif change == "changed":
        file.write_bytes(b"changed")
    else:
        manifest = root / "manifest.json"
        obj = json.loads(manifest.read_bytes())
        del obj["files"]["visual/a.bin"]["attribution"]
        manifest.write_text(json.dumps(obj))
    dest = tmp_path / "out"
    with pytest.raises(ValueError):
        pack(root, dest)
    assert not dest.exists()
