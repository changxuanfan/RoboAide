"""Install RoboAide data82 on Linux with Python 3.11+ and zstandard. No application import required."""

from __future__ import annotations

import argparse
import collections
import csv
import ctypes
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

DATASET = "https://huggingface.co/datasets/fanchangxuan/roboaide-assets"
BASE = "464d9bbdd3587b9970c3caa4707617bc70e03249"
PREFIX = "__releases__/data82"
RELEASE = "5237b74b0fddca10a7eb236d35bde3b33332bf0346d3287db6b773ecfb9e8f5e"
PATCH = "049479af9231f6496c48c1fe8db50b53d522b46249834149d35361182544cacb"
TARGET = "480d418b894fe8d8082661111a60d9712bee3a020bfb0321bc6e2430a99e98f5"
META = ("licences.json", "objects_index.json")


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def raw(path, pin):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 4 << 20,
        f"Invalid metadata: {path.name}",
    )
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == pin, f"Wrong checksum for {path.name}")
    return data


def name(s):
    require(
        type(s) is str
        and "\\" not in s
        and "\0" not in s
        and all(part not in ("", ".", "..") for part in s.split("/")),
        "Invalid asset name",
    )
    return s


def inputs(root):
    base = root / "base"
    release = json.loads(raw(base / "release.json", RELEASE))
    spec = json.loads(raw(root / "PATCH.json", PATCH))
    target = json.loads(raw(root / "manifest.json", TARGET))
    rows = target["files"]
    require(
        spec["manifest_sha256"] == TARGET
        and spec["version"] == target["version"] == "0.3.1+data82"
        and len(rows) == 11026,
        "Target mismatch",
    )
    shards = []
    old = {}
    for record in release["shards"]:
        entries = {}
        data = raw(base / name(record["file_list"]), record["file_list_sha256"])
        for row in csv.DictReader(io.StringIO(data.decode("utf-8")), delimiter="\t"):
            key = name(row["path"])
            require(key.startswith("assets/"), "Unexpected prefix")
            key = key[7:]
            require(key not in old, "Duplicate public member")
            old[key] = entries[key] = (int(row["bytes"]), row["sha256"])
        require(
            len(entries) == record["files"] and sum(n for n, _ in entries.values()) == record["unpacked_bytes"],
            "Public inventory totals",
        )
        shards.append((record, entries))
    require(
        len(shards) == 5 and len(old) == 11067 and old["manifest.json"][1] == target["parent_manifest_sha256"],
        "Unexpected base release",
    )
    keep = set()
    delta = collections.defaultdict(list)
    for key, v in rows.items():
        name(key)
        size, sha = v["bytes"], v["sha256"]
        require(re.fullmatch("[a-f0-9]{64}", sha) and type(size) is int and size >= 0, "Bad target record")
        if key in META:
            raw(root / key, sha)
        elif old.get(key) == (size, sha):
            keep.add(key)
        else:
            delta[sha].append(key)
    require(
        len(keep) == 10112 and len(delta) == 903 and sum(map(len, delta.values())) == 912,
        "Delta accounting mismatch",
    )
    return rows, spec["archives"], shards, keep, delta


def copy_member(stream, size, sha, out, paths):
    digest = hashlib.sha256()
    left = size
    dst = None
    try:
        if out is not None and paths:
            first = out / name(paths[0])
            first.parent.mkdir(parents=True, exist_ok=True)
            dst = first.open("xb")
        while left:
            chunk = stream.read(min(4 << 20, left))
            require(chunk, "Truncated asset")
            digest.update(chunk)
            left -= len(chunk)
            if dst:
                dst.write(chunk)
        require(not stream.read(1) and digest.hexdigest() == sha, "Asset checksum mismatch")
    finally:
        if dst:
            dst.close()
    if out is not None:
        for alias in paths[1:]:
            dest = out / name(alias)
            dest.parent.mkdir(parents=True, exist_ok=True)
            with first.open("rb") as src, dest.open("xb") as f:
                shutil.copyfileobj(src, f)


def checked(path, record):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size == record["bytes"],
        f"Missing or wrong size: {path.name}",
    )
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == record["sha256"], f"SHA-256 mismatch: {path.name}")


def apply_delta(root, rows, records, delta, out=None):
    consumed = set()
    for group, spec in sorted(records.items()):
        path = root / "delta" / (name(group) + ".zip")
        checked(path, spec)
        with zipfile.ZipFile(path) as z:
            members = z.infolist()
            require(
                len(members) == spec["count"] and sum(m.file_size for m in members) == spec["unpacked"],
                "Wrong ZIP totals",
            )
            for m in members:
                h = m.filename
                require(h in delta and h not in consumed and not m.is_dir(), "Unknown or duplicate delta member")
                targets = delta[h]
                require(
                    all(rows[p]["bytes"] == m.file_size and rows[p]["sha256"] == h for p in targets),
                    "Wrong target record",
                )
                with z.open(m) as stream:
                    copy_member(stream, m.file_size, h, out, targets)
                consumed.add(h)
    require(consumed == delta.keys(), "Delta is incomplete")


def apply_base(folder, shards, keep, out, say):
    import zstandard

    for record, expected in shards:
        p = folder / name(record["file"])
        checked(p, record)
        seen = set()
        with (
            p.open("rb") as f,
            zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True) as stream,
            tarfile.open(fileobj=stream, mode="r|") as tar,
        ):
            for item in tar:
                key = name(item.name)
                require(item.isfile() and key.startswith("assets/"), "Unexpected archive member")
                key = key[7:]
                require(
                    key in expected and key not in seen and item.size == expected[key][0],
                    "Wrong or duplicate base member",
                )
                with tar.extractfile(item) as src:
                    copy_member(src, item.size, expected[key][1], out, [key] if key in keep else [])
                seen.add(key)
        require(seen == expected.keys(), "Incomplete base archive")
        say(f"{p.name}: {len(seen):,} members checked")


def finish(temp, dest):
    # Atomic no-replace. Refuse unsupported hosts instead of falling back to an overwrite.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = libc.renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(temp), -100, os.fsencode(dest), 1) != 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err), dest.name)


def build(root, folder, dest, say, *, lumen_only=False):
    rows, records, shards, keep, delta = inputs(root)
    require(not os.path.lexists(dest) and dest.parent.is_dir(), "Create a parent and use a NEW destination")
    require(
        shutil.disk_usage(dest.parent).free > sum(v["bytes"] for v in rows.values()) + (1 << 30),
        "Not enough free space",
    )
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".build-assets-") as work:
        out = Path(work) / "assets"
        out.mkdir(mode=0o700)
        apply_delta(root, rows, records, delta, out)
        for key in META:
            (out / key).write_bytes(raw(root / key, rows[key]["sha256"]))
        apply_base(folder, shards, keep, out, say)
        found = {f.relative_to(out).as_posix() for f in out.rglob("*") if f.is_file()}
        require(found == rows.keys(), "Wrong reconstructed inventory")
        for key, spec in rows.items():
            checked(out / key, spec)
        (out / "manifest.json").write_bytes(raw(root / "manifest.json", TARGET))
        if lumen_only:
            # Omit authoring inputs only in our private, fully verified stage.
            # Existing installations and the original archives stay untouched.
            for key in rows:
                if key.endswith(".blend"):
                    (out / key).unlink()
        finish(out, dest)
    say(f"{len(rows):,} payloads verified. Manifest: {TARGET}")


class HTTPSOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        require(urlsplit(newurl).scheme == "https", "Expected HTTPS for every redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def obtain(path, record, url, say):
    """Verify local inputs in place. Downloads go to a new temporary file first."""
    if os.path.lexists(path) or url is None:
        checked(path, record)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    say(f"assets: downloading {path.name} ({record['bytes']:,} bytes)")
    request = Request(url, headers={"Accept-Encoding": "identity"})
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / "data"
        with build_opener(HTTPSOnly()).open(request, timeout=600) as stream:
            copy_member(stream, record["bytes"], record["sha256"], Path(tmp), ["data"])
        os.link(staged, path)


def install(release, dest, source=None, say=print, *, lumen_only=False):
    """Use verified public downloads, an HTTPS mirror, or a fully offline directory."""
    dest = Path(dest).absolute()
    require(not os.path.lexists(dest), "Choose a NEW directory; the destination already exists")
    dest.parent.mkdir(parents=True, exist_ok=True)
    spec = release["composite"]
    require(
        release["version"] == "0.3.1+data82" and release["manifest_sha256"] == TARGET, "Source and asset release differ"
    )
    require(spec["base_revision"] == BASE and spec["path"] == PREFIX, "Unexpected data source")
    source = os.fspath(source) if source is not None else None
    if source is None:
        revision = spec["revision"]
        require(
            release["hf_uploaded"] and re.fullmatch("[0-9a-f]{40}", revision or ""),
            "Use a local mirror until a published revision is pinned",
        )
        data_url = f"{DATASET}/resolve/{revision}/"
        base_url = f"{DATASET}/resolve/{BASE}/"
    elif urlsplit(source).scheme:
        require(
            urlsplit(source).scheme == "https" and not urlsplit(source).query and not urlsplit(source).fragment,
            "Use a local folder or an HTTPS mirror root",
        )
        data_url = base_url = source.rstrip("/") + "/"
    else:
        require(source and Path(source).is_dir(), "Expected a local mirror directory")
        data_url = base_url = None
    mirror = dest.parent / ".cache" / "assets" / release["version"] if data_url else Path(source)
    for key, record in spec["files"].items():
        key = PREFIX + "/" + name(key)
        obtain(mirror / key, record, data_url + key if data_url else None, say)
    root = mirror / PREFIX
    shards = json.loads(raw(root / "base" / "release.json", RELEASE))["shards"]
    folder = mirror if data_url or not (mirror / "base" / shards[0]["file"]).is_file() else mirror / "base"
    for record in shards:
        key = name(record["file"])
        if base_url:
            obtain(folder / key, record, base_url + key, say)
    build(root, folder, dest, say, lumen_only=lumen_only)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--assets-from",
        help="Optional offline directory or HTTPS mirror containing the five archives and __releases__/data82/",
    )
    p.add_argument("--out", type=Path, required=True, help="New asset directory; never overwrites an existing path")
    args = p.parse_args()
    release = json.loads((Path(__file__).resolve().parents[1] / "data" / "asset_release.json").read_bytes())
    install(release, args.out, args.assets_from)


if __name__ == "__main__":
    os.umask(0o077)
    try:
        import zstandard
    except ImportError:
        sys.exit("Install the zstandard package first.")
    try:
        main()
    except (
        ValueError,
        KeyError,
        OSError,
        AttributeError,
        HTTPException,
        tarfile.TarError,
        zipfile.BadZipFile,
        zstandard.ZstdError,
    ) as exc:
        sys.exit(f"Data installation failed: {exc}")
