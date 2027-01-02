"""Check every declared file against a pinned RoboCare-style manifest, without extracting or writing."""

import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def check(root, pin):
    root = root.resolve(strict=True)
    manifest = root / "manifest.json"
    if manifest.is_symlink() or not manifest.is_file():
        raise ValueError("expected a regular manifest.json")
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError("wrong manifest digest")
    files = json.loads(raw, object_pairs_hook=unique)["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("expected a nonempty files object")
    size = 0
    for name, entry in files.items():
        rel = PurePosixPath(name)
        if (
            not rel.parts
            or rel.is_absolute()
            or rel.as_posix() != name
            or ".." in rel.parts
            or "\\" in name
            or ":" in name
            or name == "manifest.json"
        ):
            raise ValueError(f"invalid pack path: {name!r}")
        f = root
        for component in rel.parts:
            f = f / component
            if f.is_symlink():
                raise ValueError(f"linked member: {name!r}")
        if not f.is_file() or not f.resolve(strict=True).is_relative_to(root):
            raise ValueError(f"missing member: {name!r}")
        n = entry["bytes"]
        if type(n) is not int or n != f.stat().st_size:
            raise ValueError(f"wrong size: {name!r}")
        h = entry["sha256"]
        with f.open("rb") as stream:
            if not re.fullmatch("[a-f0-9]{64}", h) or hashlib.file_digest(stream, "sha256").hexdigest() != h:
                raise ValueError(f"wrong digest: {name!r}")
        size += n
    return dict(verified=len(files), bytes=size, manifest_sha256=pin)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--sha256", required=True, help="trusted digest of manifest.json")
    args = ap.parse_args()
    try:
        result = check(args.root, args.sha256)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2))
