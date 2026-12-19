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

ARCHIVE = 'cameras.zip'
_STAGE = '.camera-inputs'
_NAME = re.compile(r'(?:depth_\d+_[a-zA-Z0-9_.-]+\.npy|\d+_[a-zA-Z0-9_.-]+\.jpg)')


def _check(value):
    if not value:
        raise records.SealError('Incomplete or invalid Debug camera capture')


def capture(log, relative, data, t):
    """Keep original bytes outside the mutable workspace until the recording is committed."""
    if log.mute or not log.dir:
        return
    name = Path(relative).name
    _check(_NAME.fullmatch(name) and relative == 'images/' + name)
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


def archive(folder, manifest):
    """Pack only receipts from committed calls. An interrupted call may have produced extra frames."""
    path = Path(folder)
    destination = path / ARCHIVE
    if not records.debug_mode(manifest):
        _check(not destination.exists())
        return
    stage = path / _STAGE
    _check(not stage.is_symlink() and not destination.is_symlink())
    index = []
    names = set()
    with tempfile.NamedTemporaryFile(dir=path, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        with ZipFile(tmp, 'w', allowZip64=True) as out:
            for row in records.records(folder, 'image'):
                name = row.get('camera_file')
                if name is None:
                    continue
                _check(_NAME.fullmatch(name) and name not in names)
                names.add(name)
                src = stage / name
                _check(not src.is_symlink() and src.is_file() and src.stat().st_nlink == 1)
                data = src.read_bytes()
                _check(hashlib.sha256(data).hexdigest() == row['sha256'])
                method = ZIP_STORED
                member = name
                if name.endswith('.npy'):
                    if manifest.get('depth_archive') == 'quantized':
                        from .depth_archive import UNITS_PER_M, pack
                        scale = UNITS_PER_M['wrist' if 'wrist' in name else 'head']
                        data, member = pack(data, scale), name[:-4] + '.rad'
                    else:
                        method = ZIP_DEFLATED
                out.writestr(ZipInfo(member), data, compress_type=method, compresslevel=3 if method == ZIP_DEFLATED else None)
                index.append(dict(name=member, t=row['t'], sha256=hashlib.sha256(data).hexdigest()))
            out.writestr(ZipInfo('index.json'), json.dumps(index, allow_nan=False), compress_type=ZIP_DEFLATED)
        if not index:
            # Retrying after log compaction must leave the prior committed archive intact.
            return
        with ZipFile(tmp) as archive:
            _check(archive.testzip() is None)
        with tmp.open('rb') as stream:
            os.fsync(stream.fileno())
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


def cleanup(folder):
    path = Path(folder) / _STAGE
    _check(not path.is_symlink())
    if path.exists():
        shutil.rmtree(path)
