"""A robot's collision pieces in one file, <package>/collision.npz (format: roboaide/physics/collision_pack.py), instead of hundreds
of small OBJ files.

Each piece keeps the path it had as a file, relative to the package ("fit/base_f00.obj", "hulls/arm_left_1_c00.obj"). MuJoCo
reads it from memory (MjSpec.assets) under that same absolute path, as the OBJ text written back from the arrays (the same vertex
and face lines as the published files), so the compiled model is the same, byte for byte, as with the loose files.

    pack = meshpack.load(npz_path)          # {absolute virtual path: OBJ bytes}, cached per process
    meshpack.meta(npz_path)                 # the JSON stored with the pieces (rby1a: its fit manifest), or None
    meshpack.listdir(pack, folder)          # names of the pieces in that virtual folder, sorted
    meshpack.add_mesh(spec, name, path)     # spec.add_mesh(file=path) with the bytes put into spec.assets
    meshpack.read(path)                     # bytes of a piece (any loaded pack) or of a real file

    python -m roboaide.robots.meshpack pack <package dir> [--meta file.json] <subdir>...   loose OBJ files -> <package dir>/collision.npz
    python -m roboaide.robots.meshpack unpack <npz> <dest dir>                            the pieces as OBJ files (for the fitting tools)
"""
import json
import os
import sys

from roboaide.physics import collision_pack as CP

_PACKS = {}          # npz path -> {absolute virtual path: bytes}
_META = {}           # npz path -> meta
_FILES = {}          # absolute virtual path -> bytes (every loaded pack)


def load(npz_path):
    """{absolute virtual path: OBJ bytes} of the archive; the virtual paths lie in the archive's folder."""
    npz_path = os.path.abspath(npz_path)
    got = _PACKS.get(npz_path)
    if got is None:
        root = os.path.dirname(npz_path)
        got, meta = {}, None
        if os.path.exists(npz_path):
            pieces, meta = CP.read(npz_path)
            got = {os.path.join(root, p.name): CP.obj_text(p).encode() for p in pieces}
        _PACKS[npz_path], _META[npz_path] = got, meta
        _FILES.update(got)
    return got


def meta(npz_path):
    load(npz_path)
    return _META[os.path.abspath(npz_path)]


def listdir(pack, folder):
    """Names of the pieces directly in `folder` (absolute), sorted."""
    folder = os.path.abspath(folder) + os.sep
    return sorted(p[len(folder):] for p in pack if p.startswith(folder) and os.sep not in p[len(folder):])


def read(path):
    """The bytes of a piece or, if no loaded pack has it, of the file on disk."""
    data = _FILES.get(os.path.abspath(path))
    if data is not None:
        return data
    with open(path, "rb") as f:
        return f.read()


def add_mesh(spec, name, path, **attrs):
    """spec.add_mesh(name, file=path), the piece coming from memory (MuJoCo looks in spec.assets first)."""
    data = _FILES.get(os.path.abspath(path))
    if data is not None:
        spec.assets[path] = data
    m = spec.add_mesh(name=name, file=path)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m


def attach(parent, child, **kw):
    """parent.attach(child, **kw) for a robot spec that holds pieces in memory: the pieces move to the parent's assets first.
    (MuJoCo renames the files of a child that brings its own assets with the attach prefix, which would lose the vendor meshes
    read from disk.)"""
    moved = dict(child.assets)
    child.assets.clear()
    parent.assets.update(moved)
    return parent.attach(child, **kw)


def pack(pkg_dir, subdirs, meta_file=None, out="collision.npz"):
    """Writes <pkg_dir>/<out> from every .obj file of the given subfolders (pieces named by their relative paths)."""
    texts = []
    for sub in subdirs:
        for f in sorted(os.listdir(os.path.join(pkg_dir, sub))):
            if f.endswith(".obj"):
                with open(os.path.join(pkg_dir, sub, f), encoding="utf-8") as fh:
                    texts.append((f"{sub}/{f}", fh.read()))
    meta_doc = None
    if meta_file:
        with open(meta_file, encoding="utf-8") as fh:
            meta_doc = json.load(fh)
    path = os.path.join(pkg_dir, out)
    CP.write(path, [CP.from_obj_text(n, t) for n, t in texts], meta=meta_doc)
    return path, len(texts)


def unpack(npz_path, dest):
    pieces, meta_doc = CP.read(npz_path)
    for pc in pieces:
        p = os.path.join(dest, pc.name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(CP.obj_text(pc))
    if meta_doc is not None:
        with open(os.path.join(dest, "meta.json"), "w") as fh:
            json.dump(meta_doc, fh, indent=1)
    return len(pieces)


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 3 and a[0] == "pack":
        m = None
        if "--meta" in a:
            i = a.index("--meta")
            m = a[i + 1]
            del a[i:i + 2]
        print(*pack(a[1], a[2:], m))
    elif len(a) == 3 and a[0] == "unpack":
        print(unpack(a[1], a[2]), "pieces")
    else:
        sys.exit(__doc__)
