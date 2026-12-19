"""Portable, read-only Lumen inputs. Geometry shared across openings is stored once."""

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath

from roboaide import paths

_REQUIRED = {"lumen.json", "lumen-meta.json", "heads.npz", "bindings.json"}
_ASSET = "@roboaide/assets/"


def _absolute(value):
    return value.startswith(("/", "\\", "file:")) or PureWindowsPath(value).is_absolute()


def _relocate(obj, *, publishing):
    if isinstance(obj, list):
        return [_relocate(x, publishing=publishing) for x in obj]
    if isinstance(obj, dict):
        if any(_absolute(k) for k in obj):
            raise ValueError("Non-portable Lumen key")
        return {k: _relocate(v, publishing=publishing) for k, v in obj.items()}
    if not isinstance(obj, str):
        return obj
    if publishing:
        if obj.startswith(paths.ASSETS + os.sep):
            relative = os.path.relpath(obj, paths.ASSETS)
            if ".." in Path(relative).parts:
                raise ValueError("Invalid asset path in Lumen inputs")
            return _ASSET + relative
        # The receiver regenerates these by screen key in Scene.picture.
        if os.path.isabs(obj) and "/screens/intercom/" in obj:
            return ""

    elif obj.startswith(_ASSET):
        relative = Path(obj[len(_ASSET):])
        if _absolute(str(relative)) or ".." in relative.parts:
            raise ValueError("Invalid asset path in Lumen inputs")
        return str(Path(paths.ASSETS) / relative)
    if _absolute(obj):
        raise ValueError("Non-portable Lumen input")
    return obj


def _digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _valid(name):
    return name in _REQUIRED or re.fullmatch(r"lumen[0-9]+\.glb|[a-f0-9]{64}\.png", name)


def publish(pack, destination, key):
    """Publish one opening atomically, without any native editor assets."""
    blobs = destination / "files"
    blobs.mkdir(parents=True, exist_ok=True)
    files = {}
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        for source in sorted(pack.iterdir()):
            name = source.name
            if not _valid(name):
                continue
            if name.endswith(".json"):
                raw = json.loads(source.read_bytes())
                data = _relocate(raw, publishing=True)
                if name == "bindings.json":
                    source = Path(tmp) / name
                    source.write_text(json.dumps(data))
                elif data != raw:
                    raise ValueError(f"Non-portable Lumen metadata in {name}")
            digest = _digest(source)
            target = blobs / digest
            if not target.exists() or _digest(target) != digest:
                staged = Path(tmp) / digest
                shutil.copyfile(source, staged)
                staged.replace(target)
            files[name] = digest
        if not _REQUIRED.issubset(files) or not any(n.endswith(".glb") for n in files):
            raise ValueError("Incomplete Lumen export")
        index = Path(tmp) / (key + ".json")
        index.write_text(json.dumps(files, indent=2))
        return index.replace(destination / index.name)


def mount(folder, source, key):
    """Resolve trusted published assets without invoking Blender or writing to the release."""
    index = source / (key + ".json")
    if not index.is_file():
        raise FileNotFoundError(f"Missing published Lumen opening {index}. Export the same task and version on the asset host.")
    files = json.loads(index.read_bytes())
    if not _REQUIRED.issubset(files):
        raise ValueError("Incomplete published Lumen assets")
    for name, digest in files.items():
        if not _valid(name) or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Invalid Lumen asset entry")
        blob = source / "files" / digest
        if _digest(blob) != digest:
            raise ValueError(f"Damaged Lumen asset {name}")
        path = folder / name
        if name == "bindings.json":
            path.write_text(json.dumps(_relocate(json.loads(blob.read_bytes()), publishing=False)))
        else:
            path.symlink_to(blob.resolve(strict=True))
    chunks = json.loads((folder / "lumen.json").read_bytes())["chunks"]
    if not chunks or any(name not in files or not name.endswith(".glb") for name in chunks):
        raise ValueError("Incomplete Lumen geometry")
