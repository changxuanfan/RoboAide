"""Opt-in RAD1 members of a finished development run. The log, not a glob, selects sensor output."""

import gzip
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import records
from .records import SealError

INDEX = "depth_archive/index.json"
MAX_INDEX = 16 << 20
MAX_IMAGE = 1 << 20  # largest sensor in cameras.depth_table is 424 x 240 float32


def _require(ok, message):
    if not ok:
        raise SealError(message)


@contextmanager
def _checked():
    try:
        yield
    except SealError:
        raise
    except Exception as exc:
        # Invalid tar, log, camera record or codec payload must all stop batch cleanup.
        raise SealError(f"Cannot verify depth archive: {exc}") from exc


def check_tree(folder):
    """Do not follow a replacement link or allow source files to shadow generated members."""

    def unreadable(exc):
        raise exc

    with _checked():
        _require(not Path(folder).is_symlink(), "Expected a local episode directory")
        for name in (records.MANIFEST, records.LOG, records.RESULT):
            _require(Path(folder, name).is_file(), f"Missing episode file: {name}")
        for root, dirs, files in os.walk(folder, onerror=unreadable):
            for name in dirs + files:
                p = Path(root, name)
                _require(
                    not p.is_symlink() and (p.is_dir() or (p.is_file() and p.stat().st_nlink == 1)),
                    f"Unsupported link or special file: {p}",
                )
        for name in ("depth_archive", records.LOG + ".gz", records.MOTION + ".gz"):
            _require(not os.path.lexists(Path(folder, name)), f"Reserved archive path: {name}")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _receipts(stream, manifest):
    """Read to EOF rather than using read_log's recovery semantics (stop on damaged lines)."""
    items = {}
    while line := stream.readline(64 << 20):
        row = records._parse_line(line[:-1]) if line.endswith(b"\n") else None
        if row is None:
            raise SealError("Torn depth log")
        args = row.get("args")
        depth = (
            row.get("k") == "call"
            and row.get("tool") == "robot"
            and isinstance(args, dict)
            and args.get("op") == "depth"
        )
        if not depth or row["response"]["result"].get("ok") is not True:
            _require("depth_sha256" not in row, "Depth hash without successful depth call")
            continue
        from robocare.robots import cameras

        result = row["response"]["result"]
        cam = args["data"]["camera"]
        robot = manifest["scene"]["options"]["robot"]
        w, h, near, _, model, _ = cameras.depth_table(robot)[cameras.depth_stream(robot, cam)]
        # Old TIAGo archives used a co-named 320x240 Astra S stream.
        # Only the complete original device tuple is valid under that name.
        if (
            robot == "tiago_dual"
            and cam == "head_front_camera"
            and result.get("model") == "Orbbec Astra S depth (60 deg x 49.5 deg)"
        ):
            w, h, near, model = 320, 240, 0.4, result["model"]
        wrist = cameras.moves_with_hand(robot, cam)
        turns = result["turned_quarters"]
        _require(
            type(turns) is int and 0 <= turns < 4 and (wrist or turns == cameras.upright_turns(robot, cam)),
            "Invalid depth orientation",
        )
        if turns % 2:
            h, w = w, h
        path = result["path"]
        match = re.fullmatch(r"images/depth_([0-9]{4,12})_" + re.escape(cam) + r"\.npy", path)
        _require(match and int(match[1]) > 0 and f"{int(match[1]):04d}" == match[1], "Invalid depth path")
        source = "workspace/" + path
        _require(source not in items and len(items) < 16384, "Duplicate or excessive depth receipts")
        _require(
            type(row["call"]) is int
            and row["call"] > 0
            and re.fullmatch("[0-9a-f]{64}", row.get("depth_sha256", ""))
            and result["camera"] == cam
            and result["shape"] == [h, w]
            and all(type(n) is int for n in result["shape"])
            and type(result["valid_fraction"]) in (int, float)
            and result["dtype"] == "float32"
            and result["unit"] == "m (z along the optical axis)"
            and result["nearest_m"] == near
            and result["model"] == model
            and result["intrinsics"]["width"] == w
            and result["intrinsics"]["height"] == h,
            f"Invalid depth receipt: {source}",
        )
        items[source] = dict(
            source=source,
            member="depth_archive/" + Path(path).stem + ".rad",
            camera=cam,
            role="wrist" if wrist else "head",
            shape=[h, w],
            call=row["call"],
            source_sha256=row["depth_sha256"],
            receipt_sha256=_sha(line),
            valid_fraction=result["valid_fraction"],
        )
    return items


def _shape(data, item):
    import numpy as np

    from .depth_archive import depth

    array = depth(data)
    _require(
        list(array.shape) == item["shape"] and round(float(np.isfinite(array).mean()), 4) == item["valid_fraction"],
        "Depth shape or valid fraction differs from receipt",
    )


def _original(folder, item):
    p = Path(folder, item["source"])
    _require(
        p.is_file() and not p.is_symlink() and p.stat().st_nlink == 1 and p.stat().st_size <= MAX_IMAGE,
        f"Missing or invalid depth file: {p}",
    )
    data = p.read_bytes()
    _require(_sha(data) == item["source_sha256"], f"Depth bytes changed since capture: {p}")
    _shape(data, item)
    return data


def _index(items):
    # Reconstruct the canonical inventory on read. Never extract files using names from a side index.
    data = dict(format="robocare-depth-v1", depth_archive="quantized", files=[items[k] for k in sorted(items)])
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    _require(len(encoded) <= MAX_INDEX, "Depth index too large")
    return encoded


def _add(tar, name, payload):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    tar.addfile(info, io.BytesIO(payload))


def append(tar, folder, items):
    from . import depth_archive as codec

    for item in items.values():
        data = _original(folder, item)
        scale = codec.UNITS_PER_M[item["role"]]
        blob = codec.pack(data, scale)
        actual = codec.verify(data, blob, scale)
        item.update(units_per_m=actual, archive_sha256=_sha(blob))
        _add(tar, item["member"], blob)
    _add(tar, INDEX, _index(items))


def seal(folder, out, manifest):
    with _checked():
        parent = Path(out).resolve().parent
        _require(
            not parent.is_relative_to(Path(folder).resolve()) and not os.path.lexists(out),
            "Choose a new archive path outside the episode folder",
        )
        with open(Path(folder, records.LOG), "rb") as log:
            items = _receipts(log, manifest)
        with tempfile.NamedTemporaryFile(dir=parent) as tmp:
            records._write_tar(folder, tmp.name, items)
            os.link(tmp.name, out)  # publish only a complete archive; never replace an existing file
        return out


def _read(tar, name, limit):
    info = tar.getmember(name)
    _require(info.isfile() and 0 <= info.size <= limit, f"Invalid or oversized member: {name}")
    with tar.extractfile(info) as f:
        return f.read()


def check(tar_path, mode, folder=None):
    """With no source, validate the receipt chain and RAD1 integrity, not the original rounding error."""
    with _checked(), tarfile.open(tar_path, "r") as tar:
        names = set(tar.getnames())
        reserved = {n for n in names if os.path.normpath(n).split("/")[0] == "depth_archive"}
        _require(tar.getnames().count(records.MANIFEST) == 1, "Expected exactly one depth archive manifest")
        manifest = json.loads(_read(tar, records.MANIFEST, 4 << 20))
        records._depth_mode(manifest, mode)
        if mode == "raw":
            _require(not reserved, "Unexpected compact depth in raw run")
            return {}
        from . import depth_archive as codec

        _require(
            len(names) == len(tar.getmembers())
            and records.LOG not in names
            and records.RECORDING not in names
            and all(
                m.isfile()
                and str(Path(m.name)) == m.name
                and not m.name.startswith("/")
                and ".." not in Path(m.name).parts
                for m in tar
            ),
            "Ambiguous depth archive members",
        )
        with tar.extractfile(records.LOG + ".gz") as src, gzip.GzipFile(fileobj=src) as log:
            items = _receipts(log, manifest)
        _require(
            not names.intersection(items) and reserved == {INDEX, *(i["member"] for i in items.values())},
            "Missing, extra or conflicting depth member",
        )
        if folder is not None:
            check_tree(folder)
        for item in items.values():
            blob = _read(tar, item["member"], MAX_IMAGE)
            scale = codec.UNITS_PER_M[item["role"]]
            if folder is not None:
                actual = codec.verify(_original(folder, item), blob, scale)
            else:
                data = codec.unpack(blob)
                _shape(data, item)
                actual = codec.HEADER.unpack_from(blob)[1]
                if actual == 0:
                    _require(_sha(data) == item["source_sha256"], "Lossless depth fallback has changed")
                    codec.verify(data, blob, scale)
                _require(actual in (0, scale), "Wrong depth scale")
            item.update(units_per_m=actual, archive_sha256=_sha(blob))
        _require(_read(tar, INDEX, MAX_INDEX) == _index(items), "Depth index or payload has changed")
        return items
