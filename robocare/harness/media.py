"""Debug copies of successful camera reads. Never collect files from the agent workspace."""

import hashlib
import io
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from . import records

ARCHIVE = "cameras.zip"
_STAGE = ".camera-inputs"
_NAME = re.compile(r"(?:depth_\d+_[a-zA-Z0-9_.-]+\.npy|\d+_[a-zA-Z0-9_.-]+\.jpg)")


def _check(value):
    if not value:
        raise records.SealError("Incomplete or invalid Debug camera capture")


def capture(log, relative, data, t):
    """Keep original bytes outside the mutable workspace until the recording is committed."""
    if log.mute or not log.dir:
        return
    name = Path(relative).name
    _check(_NAME.fullmatch(name) and relative == "images/" + name)
    directory = Path(log.dir) / _STAGE
    directory.mkdir(mode=0o700, exist_ok=True)
    _check(not directory.is_symlink())
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        stream.write(data)
    os.replace(stream.name, directory / name)
    log.image(dict(camera_file=name, t=t, sha256=hashlib.sha256(data).hexdigest()))


def depth(log, relative, z, t):
    import numpy as np

    stream = io.BytesIO()
    np.save(stream, z, allow_pickle=False)
    capture(log, relative, stream.getvalue(), t)


def _delivered(folder):
    """Match every delivered path against the current call's immutable capture receipts."""
    call = []
    for row in records.read_log(folder):
        if row["k"] == "image" and "camera_file" in row:
            call.append({k: row[k] for k in ("camera_file", "t", "sha256")})
        elif row["k"] == "call":
            # A terminal reply exposes no observations, even if part of a
            # multi-camera request completed before the budget expired.
            if not row.get("over"):
                reply = (row.get("response") or {}).get("result") or {}
                expected = [image["path"] for image in reply.get("images", ())]
                args = row.get("args")
                if (
                    row.get("tool") == "robot"
                    and isinstance(args, dict)
                    and args.get("op") == "depth"
                    and reply.get("ok")
                    and "path" in reply
                ):
                    expected.append(reply["path"])
                if expected or row.get("tool") == "look" or "images" in reply:
                    _check(sorted(expected) == sorted("images/" + image["camera_file"] for image in call))
                yield from call
            call.clear()


def archive(folder, manifest, *, committed=None):
    """Pack Debug observations and bind the temporary inventory before compacting the live journal."""
    path = Path(folder)
    destination = path / ARCHIVE
    if not records.debug_mode(manifest):
        _check(not destination.exists() and committed is None)
        return
    stage = path / _STAGE
    _check(not stage.is_symlink() and not destination.is_symlink())
    pending = stage / "committed.json"
    _check(not pending.is_symlink())
    if committed is not None:
        # Projection drops the per-image receipts. A missing or shortened
        # staging list must never be mistaken for an episode without images.
        _check(pending.is_file())
        data = pending.read_bytes()
        _check(hashlib.sha256(data).hexdigest() == committed)
        rows = json.loads(data)
        _check(isinstance(rows, list) and rows)
    else:
        rows = list(_delivered(folder))
    if not rows:
        _check(not destination.exists() and not pending.exists())
        return
    _check(stage.is_dir())
    index = []
    names = set()
    with tempfile.NamedTemporaryFile(dir=stage, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with ZipFile(tmp, "w", allowZip64=True) as out:
            for row in rows:
                name = row["camera_file"]
                _check(_NAME.fullmatch(name) and name not in names)
                names.add(name)
                src = stage / name
                _check(not src.is_symlink() and src.is_file() and src.stat().st_nlink == 1)
                data = src.read_bytes()
                _check(hashlib.sha256(data).hexdigest() == row["sha256"])
                method = ZIP_STORED
                member = name
                if name.endswith(".npy"):
                    if manifest.get("depth_archive") == "quantized":
                        from .depth_archive import UNITS_PER_M, pack, verify

                        scale = UNITS_PER_M["wrist" if "wrist" in name else "head"]
                        encoded = pack(data, scale)
                        verify(data, encoded, scale)
                        data, member = encoded, name[:-4] + ".rad"
                    else:
                        method = ZIP_DEFLATED
                out.writestr(
                    ZipInfo(member), data, compress_type=method, compresslevel=3 if method == ZIP_DEFLATED else None
                )
                index.append(dict(name=member, t=row["t"], sha256=hashlib.sha256(data).hexdigest()))
            out.writestr(ZipInfo("index.json"), json.dumps(index, allow_nan=False), compress_type=ZIP_DEFLATED)
        with ZipFile(tmp) as archive:
            _check(archive.testzip() is None)
        with tmp.open("rb") as stream:
            os.fsync(stream.fileno())
        if committed is None:
            from .agent.serialization import write_json

            write_json(pending, rows)
            data = pending.read_bytes()
            _check(json.loads(data) == rows)
            committed = hashlib.sha256(data).hexdigest()
        os.replace(tmp, destination)
        # Sync once per finalization, never per captured frame.
        for directory in (stage, path):
            records._sync_directory(directory)
        return committed
    finally:
        tmp.unlink(missing_ok=True)


def cleanup(folder):
    path = Path(folder) / _STAGE
    _check(not path.is_symlink())
    if path.exists():
        shutil.rmtree(path)
