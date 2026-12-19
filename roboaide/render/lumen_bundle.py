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


def validate_entry(name, digest):
    if not _valid(name) or not re.fullmatch("[a-f0-9]{64}", digest):
        raise ValueError("Invalid Lumen asset entry")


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


def source_revision():
    """Portable inputs and UE packages share one approved asset release."""
    release = paths.pack_release()
    return dict(version=release["version"], manifest_sha256=release["manifest_sha256"])


def check_revision(folder):
    marker = folder / "source.json"
    if marker.exists() and json.loads(marker.read_bytes()) != source_revision():
        raise ValueError("Unreal assets and this checkout use different asset releases. Rebuild into a new directory.")


def record_revision(folder):
    check_revision(folder)
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        marker = Path(tmp) / "source.json"
        marker.write_text(json.dumps(source_revision(), sort_keys=True))
        marker.replace(folder / marker.name)


def native_version():
    from .lumen import installation

    editor, _ = installation()
    modules = json.loads(editor.with_suffix(".modules").read_bytes())
    return dict(format="roboaide-native-1", engine=modules["BuildId"])


def check_native(source):
    if json.loads((source / "library.json").read_bytes()) != native_version():
        raise ValueError("This native library requires the matching Unreal build")


def preload(source, folder, hint):
    """An optional prediction for I/O overlap. Never select a layout by task name."""
    hints = source / "preload.json"
    key = json.loads(hints.read_bytes()).get(hint) if hints.is_file() else None
    if key and re.fullmatch("[0-9a-f]{64}", key):
        index = source / (key + ".json")
        if index.is_file():
            raw = index.read_bytes()
            layout = json.loads(raw)
            _check_meshes(source, layout)
            (folder / "preload.json").write_text(json.dumps(sorted(set(layout["meshes"].values()))))
            (folder / "verified").write_text(hashlib.sha256(raw).hexdigest())


def _check_meshes(source, layout):
    check_native(source)
    allowed = set()
    for group, digest in layout["groups"].items():
        if not re.fullmatch("B[0-9a-f]{24}", group):
            raise ValueError("Invalid native mesh group")
        base = source / "Online" / group
        receipt = base / "receipt.json"
        if _digest(receipt) != digest:
            raise ValueError("Damaged native mesh receipt")
        metadata = json.loads(receipt.read_bytes())
        allowed.update(metadata["meshes"].values())
        for name, expected in metadata["files"].items():
            if _absolute(name) or ".." in Path(name).parts or _digest(base / name) != expected:
                raise ValueError(f"Damaged native mesh asset {name}")
    if not layout["meshes"]:
        raise ValueError("Missing native geometry")
    for name in layout["meshes"].values():
        if name not in allowed or not re.fullmatch(r"/Game/Online/B[0-9a-f]{24}/StaticMeshes/\w+\.\w+", name):
            raise ValueError("Unregistered Unreal asset")


def mount(folder, source, key):
    """Resolve trusted published assets without invoking Blender or writing to the release."""
    check_revision(source)
    index = source / (key + ".json")
    if not index.is_file():
        raise FileNotFoundError(f"Missing published Lumen opening {index}. Export the same task and version on the asset host.")
    raw = index.read_bytes()
    files = json.loads(raw)
    native = (source / "library.json").is_file()
    if native:
        verified = folder / "verified"
        if not verified.exists() or verified.read_text() != hashlib.sha256(raw).hexdigest():
            _check_meshes(source, files)
        (folder / "aliases.json").write_text(json.dumps(files["aliases"]))
        (folder / "meshes.json").write_text(json.dumps(files["meshes"]))
        files = files["files"]
    if not _REQUIRED.issubset(files):
        raise ValueError("Incomplete published Lumen assets")
    for name, digest in files.items():
        validate_entry(name, digest)
        blob = source / "files" / digest
        if _digest(blob) != digest:
            raise ValueError(f"Damaged Lumen asset {name}")
        path = folder / name
        if name == "bindings.json":
            path.write_text(json.dumps(_relocate(json.loads(blob.read_bytes()), publishing=False)))
        else:
            path.symlink_to(blob.resolve(strict=True))
    chunks = json.loads((folder / "lumen.json").read_bytes())["chunks"]
    if native:
        return
    if not chunks or any(name not in files or not name.endswith(".glb") for name in chunks):
        raise ValueError("Incomplete Lumen geometry")
