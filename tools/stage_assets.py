"""Refresh a development copy's object index and manifest from reviewed edits."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from roboaide.physics import asset_index

MANIFEST = "manifest.json"


def stage(root, version, changes, *, apply=False):
    """Check all files before writing. Each key names a payload relative to the pack."""
    root = Path(root).resolve(strict=True)
    if root == (Path(__file__).resolve().parents[1] / "assets").resolve():
        raise ValueError("Use a separate staging copy of the installed pack")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.+_-]*", version):
        raise ValueError("Expected a version suitable for a directory name")
    if not isinstance(changes, dict) or {MANIFEST, asset_index.INDEX}.intersection(changes):
        raise ValueError("Use a mapping of payload paths. The manifest and object index are generated.")

    names = set()
    for path in root.rglob("*"):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("Expected only regular files and folders")
        if path.is_file():
            names.add(path.relative_to(root).as_posix())
    raw = (root / MANIFEST).read_bytes()
    previous = json.loads(raw)
    if previous["version"] == version:
        raise ValueError("Choose a different version for the revised pack")
    original = previous["files"]
    names.remove(MANIFEST)
    expected = set(original)
    for name, edit in changes.items():
        if edit is None:
            if name not in original:
                raise ValueError(f"Unknown removal {name}")
            expected.remove(name)
        elif isinstance(edit, dict):
            expected.add(name)
        else:
            raise ValueError(f"Expected a credit record or null for {name}")
    if names != expected:
        raise ValueError(f"Unexpected or missing files {sorted(names ^ expected)}")

    index = asset_index.build(root)
    for name, obj in index["objects"].items():
        if not obj["category"] or not obj["licence"]:
            raise ValueError(f"Missing object category or licence for {name}")
    index_bytes = (json.dumps(index, indent=1, ensure_ascii=False) + "\n").encode()
    rows = {}
    for name in sorted(names):
        edit = changes.get(name, {})
        source = edit.get("from", name)
        if "from" in edit and source not in original:
            raise ValueError(f"Unknown source for {name}")
        row = dict(original.get(source, {}))
        row.update({k: v for k, v in edit.items() if k != "from"})
        if not row.get("licence") or not row.get("attribution"):
            raise ValueError(f"Missing credits for {name}")
        if name == asset_index.INDEX:
            size, digest = len(index_bytes), hashlib.sha256(index_bytes).hexdigest()
        else:
            with (root / name).open("rb") as file:
                size = os.fstat(file.fileno()).st_size
                digest = hashlib.file_digest(file, "sha256").hexdigest()
        row.update(bytes=size, sha256=digest)
        if name != asset_index.INDEX and name not in changes and row != original[name]:
            raise ValueError(f"Unreviewed change to {name}")
        if "from" in edit and row["sha256"] != original[source]["sha256"]:
            raise ValueError(f"Only unchanged content can inherit credits from {source}")
        rows[name] = row

    manifest = dict(previous, version=version, parent_manifest_sha256=hashlib.sha256(raw).hexdigest(), files=rows)
    encoded = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if apply:
        # Publish the manifest last so a partial edit cannot pass the packer.
        with TemporaryDirectory(dir=root) as tmp:
            for name, data in ((asset_index.INDEX, index_bytes), (MANIFEST, encoded)):
                path = Path(tmp) / name
                path.write_bytes(data)
                path.replace(root / name)
    return hashlib.sha256(encoded).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("version")
    parser.add_argument("changes", type=Path, help="Reviewed JSON edits outside the asset directory")
    parser.add_argument("--apply", action="store_true", help="Write the two generated files after checking the pack")
    args = parser.parse_args()
    digest = stage(args.assets, args.version, json.loads(args.changes.read_bytes()), apply=args.apply)
    print("Written" if args.apply else "Preview", args.version, digest)
