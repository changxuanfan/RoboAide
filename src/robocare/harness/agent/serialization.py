"""JSON persistence and file fingerprints for clients and the simulator."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


def to_plain(v):
    """Turns numpy scalars and arrays into plain Python values (arrays become lists). For logs and RPC."""
    t = type(v).__module__
    if isinstance(v, dict):
        return {str(k): to_plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [to_plain(x) for x in v]
    if t == "numpy":
        import numpy as np

        if isinstance(v, np.ndarray):
            return v.tolist()
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, np.integer):
            return int(v)
        if isinstance(v, np.floating):
            return float(v)
    return v


def canon(v):
    """Canonical JSON text (sorted keys, no spaces), for hashing and comparing."""
    return json.dumps(to_plain(v), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha(data):
    if isinstance(data, str):
        data = data.encode()
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sha_tree(root, skip=("__pycache__",)):
    """Hash of a directory: files sorted by relative path, the (path, content hash) of each hashed once more. Returns (total hash, {relative path: hash})."""
    files = {}
    for d, dirs, names in os.walk(root):
        dirs[:] = sorted(x for x in dirs if x not in skip)
        for n in sorted(names):
            p = os.path.join(d, n)
            files[os.path.relpath(p, root)] = sha_file(p)
    return sha(canon(files)), files


@contextmanager
def atomic_text(path, *, replace=True):
    """Publish a closed UTF-8 file. Exclusive publication also handles racing writers."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            if replace:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, obj, indent=1):
    """Create the parent directory and publish the complete JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with atomic_text(path) as stream:
        json.dump(to_plain(obj), stream, ensure_ascii=False, indent=indent)


def read_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)
