"""Portable, read-only Lumen inputs. Geometry shared across openings is stored once."""

import ast
import functools
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PureWindowsPath

from roboaide import catalog, paths

_REQUIRED = {"lumen.json", "lumen-meta.json", "heads.npz", "bindings.json"}
_ASSET = "@roboaide/assets/"


class MissingOpening(FileNotFoundError):
    """The selected immutable library does not contain this scene."""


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


def publish(pack, destination, key, *, consume=False):
    """Publish one opening atomically, without any native editor assets."""
    if (destination / "library.json").exists() or (destination / "Online").exists():
        raise ValueError("Choose a separate directory for portable Lumen inputs")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", key):
        raise ValueError("Invalid Lumen opening key")
    record_revision(destination)
    blobs = destination / "files"
    blobs.mkdir(parents=True, exist_ok=True)
    files = {}
    with tempfile.TemporaryDirectory(dir=destination) as tmp:
        for source in sorted(pack.iterdir()):
            name = source.name
            if not _valid(name):
                continue
            # Only a private scratch assembly can reuse a previously published
            # blob from this build. Normal callers always hash their inputs.
            if consume and name.endswith(".glb") and source.is_symlink():
                target = source.resolve(strict=True)
                validate_entry(name, target.name)
                if target.parent != blobs.resolve():
                    raise ValueError("Invalid shared Lumen chunk")
                files[name] = target.name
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
                if consume:
                    source.replace(target)
                else:
                    staged = Path(tmp) / digest
                    shutil.copyfile(source, staged)
                    staged.replace(target)
            files[name] = digest
        if not _REQUIRED.issubset(files) or not any(n.endswith(".glb") for n in files):
            raise ValueError("Incomplete Lumen export")
        index = Path(tmp) / (key + ".json")
        index.write_text(json.dumps(files, indent=2))
        return index.replace(destination / index.name)


@functools.cache
def _compiler():
    digest = hashlib.sha256()
    for name in ("standard.py", "gltf.py", "surface_detail.py", "rigs.py", "object_visuals.py", "visual_lights.py"):
        # Formatting and comments do not change baked geometry.
        path = Path(__file__).with_name(name)
        if path.exists():
            digest.update(ast.dump(ast.parse(path.read_bytes())).encode())
    digest.update(Path(__file__).with_name("detail_maps.json").read_bytes())
    return digest


def published_key(layout):
    """A release layout includes the resident variant, objects, bindings and initial display state."""
    digest = _compiler().copy()
    digest.update(paths.pack_release()["manifest_sha256"].encode())
    digest.update(b"layout-v1")
    digest.update(bytes.fromhex(layout))
    return digest.hexdigest()


def source_revision():
    """Portable inputs and UE packages share one approved asset release."""
    release = paths.pack_release()
    return dict(version=release["version"], manifest_sha256=release["manifest_sha256"])


def check_revision(folder, *, required=False):
    marker = folder / "source.json"
    if required and not marker.is_file():
        raise ValueError("Missing source.json for Lumen assets. Rebuild into a new directory.")
    if marker.exists() and json.loads(marker.read_bytes()) != source_revision():
        raise ValueError("Unreal assets and this checkout use different asset releases. Rebuild into a new directory.")


def record_revision(folder):
    check_revision(folder)
    if (folder / "source.json").is_file():
        return
    if any(folder.glob("?" * 64 + ".json")):
        raise ValueError("Missing source.json for existing Lumen assets. Rebuild into a new directory.")
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        marker = Path(tmp) / "source.json"
        marker.write_text(json.dumps(source_revision(), sort_keys=True))
        marker.replace(folder / marker.name)


def native_version():
    from .lumen import installation

    editor, _ = installation()
    modules = json.loads(editor.with_suffix(".modules").read_bytes())
    if not isinstance(modules.get("BuildId"), str) or not modules["BuildId"]:
        raise ValueError("Missing Unreal BuildId")
    return dict(format="roboaide-native-1", engine=modules["BuildId"])


def check_native(source):
    check_revision(source, required=True)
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


def registered_meshes(group, meshes, files):
    """Verify every Unreal mesh address names a saved package in its group."""
    paths = set(meshes.values())
    for path in paths:
        match = re.fullmatch(rf"/Game/Online/{group}/StaticMeshes/(\w+)\.\1", path)
        if not match or f"StaticMeshes/{match[1]}.uasset" not in files:
            raise ValueError("Unregistered Unreal asset")
    return paths


def _check_meshes(source, layout, checked=None):
    check_native(source)
    allowed = set()
    if checked is None:
        checked = {}
    for group, digest in layout["groups"].items():
        if not re.fullmatch("B[0-9a-f]{24}", group):
            raise ValueError("Invalid native mesh group")
        base = source / "Online" / group
        receipt = base / "receipt.json"
        if (group, digest) not in checked:
            if _digest(receipt) != digest:
                raise ValueError("Damaged native mesh receipt")
            metadata = json.loads(receipt.read_bytes())
            for name, expected in metadata["files"].items():
                if _absolute(name) or ".." in Path(name).parts or _digest(base / name) != expected:
                    raise ValueError(f"Damaged native mesh asset {name}")
            checked[group, digest] = registered_meshes(group, metadata["meshes"], metadata["files"])
        allowed.update(checked[group, digest])
    if not layout["meshes"]:
        raise ValueError("Missing native geometry")
    if not allowed.issuperset(layout["meshes"].values()) or not layout["meshes"].keys() >= layout["aliases"].keys():
        raise ValueError("Unregistered Unreal asset")


def validate_opening(source, key, *, checked=None, verified=None):
    """Check a selection once per immutable blob or native group, even across many openings."""
    check_revision(source)
    index = source / (key + ".json")
    if not index.is_file():
        raise MissingOpening(f"Missing published Lumen opening {key}. Prepare the same task and version on the asset host.")
    check_revision(source, required=True)
    raw = index.read_bytes()
    listing = json.loads(raw)
    native = (source / "library.json").is_file()
    if checked is None:
        checked = {}
    try:
        if native:
            if verified is None or verified != hashlib.sha256(raw).hexdigest():
                _check_meshes(source, listing, checked)
            else:
                check_native(source)
        files = listing["files"] if native else listing
        if not _REQUIRED.issubset(files):
            raise ValueError("Incomplete published Lumen assets")
        for name, digest in files.items():
            validate_entry(name, digest)
            if digest not in checked:
                if _digest(source / "files" / digest) != digest:
                    raise ValueError(f"Damaged Lumen asset {name}")
                checked[digest] = True
        scene = json.loads((source / "files" / files["lumen.json"]).read_bytes())
        if native:
            if "instances" in scene and set(scene["objects"]) - set(scene["instances"]) != listing["meshes"].keys():
                raise ValueError("Incomplete native geometry")
        elif not scene["chunks"] or set(scene["chunks"]) != {name for name in files if name.endswith(".glb")}:
            raise ValueError("Incomplete Lumen geometry")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"Malformed Lumen opening {index}") from exc
    return files, listing if native else None


def _identity(row):
    return dict(robot=row["robot"], episode=row["ordinal"], sha256=row["sha256"])


# The revised requests use the same 120 physical setups and layouts as data90.
# Pin both complete indexes so future edits still require a new opening index.
_DATA90_OPENINGS = "77e73d194aced571a5ec30dfc068a59b0cee1cd6c2c416c5d2cff63c12f823b3"
_CARE_OPENINGS = "4ed0ba5e3038404d8e5e886f4b27a77c8dbeb9bd1616a32d97da48fa2d339f8d"


def read_openings(folder, rows=None):
    """Read the installed release index without modifying the shared scene pack."""
    payload = (folder / "openings.json").read_bytes()
    index = json.loads(payload)
    if hashlib.sha256(payload).hexdigest() != _DATA90_OPENINGS:
        return index

    if rows is None:
        rows = {row["id"].lower(): row for row in catalog.requests()}
    if rows.keys() != index.keys():
        raise ValueError("The data90 opening list differs from the request catalog")
    revised = {key: dict(entry, sha256=rows[key]["sha256"]) for key, entry in index.items()}
    encoded = (json.dumps(revised, sort_keys=True, indent=2) + "\n").encode()
    if hashlib.sha256(encoded).hexdigest() != _CARE_OPENINGS:
        raise ValueError("Unknown request revision for data90. Rebuild the visual opening index.")
    return revised


def _selection(plan):
    # The authoring index selects what to *prepare*. At runtime the live
    # opening's resolved layout key must independently select the same files.
    root = Path(paths.ASSETS) / "visual"
    rows = {row["id"].lower(): row for row in catalog.requests()}
    index = read_openings(root, rows)
    result = {}
    for raw, episodes in plan:
        for episode in episodes:
            task = episode["task"].lower()
            row, entry = rows.get(task), index.get(task)
            if (
                row is None or not isinstance(entry, dict) or raw["scene"] != row["scene"]
                or any(entry.get(k) != v for k, v in _identity(row).items())
                or any(entry[k] != episode[k] for k in ("robot", "episode"))
            ):
                raise ValueError(f"Unindexed opening for {task}. Update the release index or use --no-lumen-cache.")
            layout = entry.get("layout")
            if not isinstance(layout, str) or not re.fullmatch("[a-f0-9]{64}", layout) or not (
                root / "layouts" / (layout + ".json.zst")
            ).is_file():
                raise ValueError(f"Missing visual layout for {task}")
            if layout not in result:
                hint = dict(scene=raw["scene"], robot=episode["robot"])
                result[layout] = (published_key(layout), task, hint)
    return result


def _verify(source, key, task, checked):
    try:
        validate_opening(source, key, checked=checked)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Incomplete Lumen assets for {task}. Rebuild the requested selection. {exc}") from exc


def check(plan, source, *, checked=None):
    """Fail before launching the agent if even one selected opening is unavailable."""
    check_revision(source, required=True)
    if (source / "library.json").exists():
        check_native(source)
    if checked is None:
        checked = {}
    for key, task, _ in _selection(plan).values():
        _verify(source, key, task, checked)


def mount(folder, source, key):
    """Resolve trusted published assets without writing to the release."""
    verified = folder / "verified"
    files, native = validate_opening(source, key, verified=verified.read_text() if verified.exists() else None)
    if native:
        (folder / "aliases.json").write_text(json.dumps(native["aliases"]))
        (folder / "meshes.json").write_text(json.dumps(native["meshes"]))
    for name, digest in files.items():
        blob = source / "files" / digest
        path = folder / name
        if name == "bindings.json":
            path.write_text(json.dumps(_relocate(json.loads(blob.read_bytes()), publishing=False)))
        else:
            path.symlink_to(blob.resolve(strict=True))
