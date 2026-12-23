"""Rebuild deterministic, offline-installable shards from a complete, attributed source pack."""

import argparse
import hashlib
import io
import json
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import zstandard


def _shards(root, manifest):
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Expected a self-contained asset directory without symlinks")
    entries = json.loads(manifest)["files"]
    names = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if "manifest.json" in entries or names != set(entries) | {"manifest.json"}:
        raise ValueError("Manifest and asset tree differ")
    entries["manifest.json"] = dict(bytes=len(manifest), sha256=hashlib.sha256(manifest).hexdigest())
    groups, size = [[]], 0
    for name, row in sorted(entries.items()):
        if name != "manifest.json" and not (row.get("licence") and row.get("attribution")):
            raise ValueError(f"Missing credits for {name}")
        if groups[-1] and size + row["bytes"] > 180 << 20:
            groups.append([])
            size = 0
        groups[-1].append((name, row))
        size += row["bytes"]
    return groups


def pack(root, dest, workers=4):
    root, dest = Path(root).resolve(), Path(dest).absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(root):
        raise ValueError("Choose a new output directory outside the source pack")
    manifest = (root / "manifest.json").read_bytes()
    groups = _shards(root, manifest)

    def write(item):
        number, group = item
        target = stage / f"assets-{number:03d}.tar.zst"
        with target.open("xb") as out, zstandard.ZstdCompressor(level=10).stream_writer(out) as stream, \
                tarfile.open(mode="w|", fileobj=stream, format=tarfile.PAX_FORMAT) as archive:
            for name, row in group:
                data = (root / name).read_bytes()
                if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError(f"Source mismatch for {name}")
                # TarInfo resets ownership, modes and timestamps on every host.
                info = tarfile.TarInfo("assets/" + name)
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))
                del data
        with target.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        return dict(file=target.name, bytes=target.stat().st_size, sha256=digest, files=len(group))

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "shards"
        stage.mkdir()
        with ThreadPoolExecutor(workers) as pool:
            shards = list(pool.map(write, enumerate(groups)))
        release = dict(version=json.loads(manifest)["version"],
                       manifest_sha256=hashlib.sha256(manifest).hexdigest(), shards=shards)
        (stage / "release.json").write_text(json.dumps(release, indent=1) + "\n")
        stage.rename(dest)
    return release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    result = pack(args.assets, args.dest, args.workers)
    print(f"{len(result['shards'])} shards for {result['version']} at {args.dest}")
