"""Compile portable Lumen exports into an incremental, shared Unreal mesh library.

Run with the project's Python. Only the authoring host reads GLBs. Keep per-opening
transforms, live device bindings and stable Unreal object addresses separate.
"""
import argparse
import copy
import fcntl
import hashlib
import json
import mmap
import re
import shutil
import struct
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide.render import lumen_bundle as bundle


def _slots(material):
    for slot in (material["pbrMetallicRoughness"].get("baseColorTexture"), material.get("emissiveTexture")):
        if slot is not None:
            yield slot


class Chunk:
    """The constrained GLB format emitted by lumen_stage. All views are tightly packed."""

    def __init__(self, path):
        with path.open("rb") as stream:
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        magic, version, size, n, kind = struct.unpack_from("<4sIII4s", self.data)
        if magic != b"glTF" or version != 2 or size != len(self.data) or kind != b"JSON":
            raise ValueError("Invalid Lumen GLB")
        self.doc = json.loads(self.data[20:20 + n])
        self.start = n + 28
        images = [hashlib.sha256(self.view(im["bufferView"])).hexdigest() for im in self.doc.get("images", [])]
        self.materials = []
        for source in self.doc["materials"]:
            mat = copy.deepcopy(source)
            mat.pop("name")
            for slot in _slots(mat):
                slot["index"] = images[self.doc["textures"][slot["index"]]["source"]]
            self.materials.append(json.dumps(mat, sort_keys=True).encode())

    def view(self, index):
        row = self.doc["bufferViews"][index]
        start = self.start + row.get("byteOffset", 0)
        return memoryview(self.data)[start:start + row["byteLength"]]

    def signature(self, mesh):
        # Match topology, UVs, PBR values and actual texture bytes before
        # allowing the exporter's float32 transform roundoff on local vectors.
        key = hashlib.sha256()
        vectors, names = [], []
        for part in mesh["primitives"]:
            mid = part["material"]
            names.append(self.doc["materials"][mid]["name"])
            key.update(self.materials[mid])
            if not names[-1].startswith("Surface"):
                key.update(names[-1].encode())
            for field, index in [("indices", part["indices"]), *sorted(part["attributes"].items())]:
                a = self.doc["accessors"][index]
                v = a["bufferView"]
                key.update(json.dumps([field, a["componentType"], a["type"], a["count"]]).encode())
                if field in ("POSITION", "NORMAL"):
                    vectors.append(v)
                else:
                    key.update(self.view(v))
        # A single UE material slot may never drive two independent channels.
        key.update(str([names.index(n) for n in names]).encode())
        return key.hexdigest(), vectors, names

    def matches(self, vectors, other, refs):
        for a, b in zip(vectors, refs, strict=True):
            x = np.frombuffer(self.view(a), "<f4")
            y = np.frombuffer(other.view(b), "<f4")
            if x.shape != y.shape or not np.max(np.abs(x - y), initial=0) <= 1e-5:
                return False
        return True

    def subset(self, meshes):
        """Copy only views reachable from new mesh parts. Preserve slot names."""
        g = self.doc
        out = dict(asset=g["asset"], scenes=[dict(nodes=list(range(len(meshes))))],
                   nodes=[dict(name=m["name"], mesh=i) for i, m in enumerate(meshes)], meshes=copy.deepcopy(meshes))
        indices = defaultdict(dict)
        data = bytearray()

        def take(table, i):
            if i in indices[table]:
                return indices[table][i]
            row = copy.deepcopy(g[table][i])
            target = out.setdefault(table, [])
            indices[table][i] = index = len(target)
            target.append(row)
            if table == "bufferViews":
                row["byteOffset"] = len(data)
                data.extend(self.view(i))
                data.extend(b"\0" * (-len(data) % 4))
            elif table in ("accessors", "images"):
                row["bufferView"] = take("bufferViews", row["bufferView"])
            elif table == "textures":
                row["source"] = take("images", row["source"])
            elif table == "materials":
                for slot in _slots(row):
                    slot["index"] = take("textures", slot["index"])
            return index

        for mesh in out["meshes"]:
            for p in mesh["primitives"]:
                p["material"] = take("materials", p["material"])
                p["indices"] = take("accessors", p["indices"])
                p["attributes"] = {k: take("accessors", i) for k, i in p["attributes"].items()}
        out["buffers"] = [dict(byteLength=len(data))]
        head = json.dumps(out, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 4)
        return struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + len(data), len(head), b"JSON") + head + struct.pack("<I4s", len(data), b"BIN\0") + data


def plan(source, indexes, stage, catalog):
    """Build a delta against the authoring catalog, including other rooms in this invocation."""
    chunks, planned, jobs = {}, {}, []
    for index in indexes:
        # Within an opening the exporter already decides which actors share
        # geometry. Keep every other actor separate (especially displays).
        meshes, aliases, files, additions = {}, {}, {}, []
        listing = json.loads(index.read_bytes())
        for name, digest in sorted(listing.items()):
            bundle.validate_entry(name, digest)
            path = source / "files" / digest
            if digest not in chunks and bundle._digest(path) != digest:
                raise ValueError(f"Damaged input {name}")
            if not name.endswith(".glb"):
                files[name] = digest
                continue
            if digest not in chunks:
                chunks[digest] = Chunk(path)
            chunk = chunks[digest]
            new, rows = [], []
            for mesh in chunk.doc["meshes"]:
                label = mesh["name"]
                if label in meshes:
                    raise ValueError("Duplicate actor label")
                key, vectors, names = chunk.signature(mesh)
                candidates = catalog.setdefault(key, [])
                positions = hashlib.sha256()
                for v in vectors:
                    positions.update(chunk.view(v))
                exact = positions.hexdigest()
                # Keep each unchanged label on its original asset if a scene
                # contains several interchangeable meshes (e.g. drawer pulls).
                def priority(candidate):
                    return (candidate.get("exact") != exact, candidate["label"] != label, candidate["names"] != names)

                for candidate in sorted(candidates, key=priority):
                    other = candidate["source"]
                    same = candidate.get("exact") == exact
                    if not same and other not in chunks:
                        ref = source / "files" / other
                        if not ref.exists():
                            continue
                        if bundle._digest(ref) != other:
                            raise ValueError("Damaged reference chunk")
                        chunks[other] = Chunk(ref)
                    if same or chunk.matches(vectors, chunks[other], candidate["vectors"]):
                        meshes[label] = candidate
                        if names != candidate["names"]:
                            aliases[label] = dict(zip(candidate["names"], names, strict=True))
                        break
                else:
                    row = dict(source=digest, exact=exact, vectors=vectors, names=names, label=label)
                    new.append(mesh)
                    rows.append(row)
                    additions.append((candidates, row))
                    meshes[label] = row
            if new:
                if len(new) == len(chunk.doc["meshes"]):
                    target = stage / ("B" + digest[:24] + ".glb")
                    target.symlink_to(path.resolve())
                else:
                    data = chunk.subset(new)
                    target = stage / ("B" + hashlib.sha256(data).hexdigest()[:24] + ".glb")
                    target.write_bytes(data)
                jobs.append(target)
                for row in rows:
                    row["group"] = target.stem
        if not bundle._REQUIRED.issubset(files) or not meshes:
            raise ValueError("Incomplete scene export")
        for candidates, row in additions:
            candidates.append(row)
        planned[index.stem] = dict(meshes=meshes, aliases=aliases, files=files, input=bundle._digest(index))
    return planned, jobs


def compile_groups(work, jobs):
    from roboaide.render.lumen import Editor

    editor = Editor(work, build=jobs)
    try:
        deadline = time.monotonic() + 600 + len(jobs) * 300
        while not (work / "built.json").is_file():
            error = work / "error.json"
            if error.exists():
                raise RuntimeError(json.loads(error.read_text())["error"])
            if editor.proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Unreal build failed: " + (work / "console.log").read_text(errors="replace")[-1600:])
            time.sleep(.25)
    finally:
        editor.close()


def install_groups(work, jobs, destination):
    """Commit immutable groups independently. A failed build can resume at the next group."""
    for job in jobs:
        group = job.stem
        meshes = json.loads((work / (job.name + ".json")).read_text())
        folder = work / "RaFrame/Content/Online" / group
        files = {}
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                files[path.relative_to(folder).as_posix()] = bundle._digest(path)
        if not files or not meshes:
            raise ValueError("Empty Unreal group")
        (folder / "receipt.json").write_text(json.dumps(dict(meshes=meshes, files=files)))
        folder.rename(destination / "Online" / group)


def publish(source, dest, stage, planned):
    groups = {}
    for key, layout in planned.items():
        for digest in layout["files"].values():
            blob = dest / "files" / digest
            if not blob.exists():
                temp = stage / digest
                shutil.copyfile(source / "files" / digest, temp)
                temp.replace(blob)
        paths, receipts = {}, {}
        for label, row in layout["meshes"].items():
            group = row["group"]
            if group not in groups:
                receipt = dest / "Online" / group / "receipt.json"
                groups[group] = (bundle._digest(receipt), json.loads(receipt.read_bytes())["meshes"])
            receipts[group], meshes = groups[group]
            # Interchange renames a single-mesh file to its source stem.
            paths[label] = meshes[group] if len(meshes) == 1 and group in meshes else meshes[row["label"]]
        index = stage / (key + ".json")
        index.write_text(json.dumps(dict(files=layout["files"], meshes=paths, groups=receipts, aliases=layout["aliases"], input=layout["input"])))
        index.replace(dest / index.name)


def build(source, dest):
    if source.resolve() == dest.resolve():
        raise ValueError("Choose a separate native library directory")
    bundle.check_revision(source)
    indexes = [f for f in source.glob("*.json") if re.fullmatch("[a-f0-9]{64}", f.stem)]
    if not indexes:
        raise ValueError("Expected a portable Lumen release directory")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            _update(source, indexes, dest, Path(tmp))


def _update(source, indexes, dest, stage):
    bundle.check_revision(dest)
    identity = bundle.native_version()
    version = dest / "library.json"
    if version.exists():
        if json.loads(version.read_text()) != identity:
            raise ValueError("Choose a new library directory for this Unreal build")
    elif any(f.name not in (".build.lock", stage.name) for f in dest.iterdir()):
        raise ValueError("Expected a new destination or a matching native library")
    else:
        version.write_text(json.dumps(identity))
    if (source / "source.json").exists():
        bundle.record_revision(dest)
    for sub in ("Online", "files"):
        (dest / sub).mkdir(exist_ok=True)
    # Larger openings generally contain most of the smaller rooms.
    def size(index):
        total = 0
        for name, digest in json.loads(index.read_bytes()).items():
            bundle.validate_entry(name, digest)
            if name.endswith(".glb"):
                total += (source / "files" / digest).stat().st_size
        return total

    inventory = dest / ".objects.json"
    catalog = json.loads(inventory.read_bytes()) if inventory.exists() else {}
    changed = []
    for index in indexes:
        old = dest / index.name
        if not old.is_file() or json.loads(old.read_bytes()).get("input") != bundle._digest(index):
            changed.append(index)
    planned, jobs = plan(source, sorted(changed, key=lambda f: (-size(f), f.name)), stage, catalog)
    pending = [job for job in jobs if not (dest / "Online" / job.stem / "receipt.json").exists()]
    print(f"{len(planned)} openings, {len(pending)} new batches", flush=True)
    for i in range(0, len(pending), 16):
        batch = pending[i:i + 16]
        with tempfile.TemporaryDirectory(dir=stage) as workspace:
            compile_groups(Path(workspace), batch)
            install_groups(Path(workspace), batch, dest)
    publish(source, dest, stage, planned)
    hints = dest / "preload.json"
    table = json.loads(hints.read_bytes()) if hints.exists() else {}
    for index in indexes:
        key = index.stem
        hint = source / "hints" / (key + ".json")
        if hint.exists():
            pair = json.loads(hint.read_bytes())
            table[pair['scene'] + "/" + pair['robot']] = key
    (stage / hints.name).write_text(json.dumps(table))
    (stage / hints.name).replace(hints)
    written = stage / inventory.name
    written.write_text(json.dumps(catalog))
    written.replace(inventory)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, help="Portable release created by prepare-lumen --lumen-assets")
    parser.add_argument("destination", type=Path, nargs="?", default=Path("out/lumen-library"),
                        help="Native library for the selected Unreal build (default out/lumen-library)")
    args = parser.parse_args()
    try:
        build(args.source.resolve(), args.destination.resolve())
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
