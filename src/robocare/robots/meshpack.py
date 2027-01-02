"""A robot's collision pieces in one file, <package>/collision.npz (format: src/robocare/physics/collision_pack.py), instead of hundreds
of small OBJ files.

Each piece keeps the path it had as a file, relative to the package ("fit/base_f00.obj", "hulls/arm_left_1_c00.obj"). MuJoCo
reads it from memory (MjSpec.assets) under that same absolute path, as the OBJ text written back from the arrays (the same vertex
and face lines as the published files), so the compiled model is the same, byte for byte, as with the loose files.

    pack = meshpack.load(npz_path)          # {absolute virtual path: OBJ bytes}, cached per process
    meshpack.meta(npz_path)                 # the JSON stored with the pieces (rby1a: its fit manifest), or None
    meshpack.listdir(pack, folder)          # names of the pieces in that virtual folder, sorted
    meshpack.add_mesh(spec, name, path)     # spec.add_mesh(file=path) with the bytes put into spec.assets
    meshpack.attach(parent, child, ...)     # parent.attach(child, ...) keeping the pieces: every spec attach goes through it
    meshpack.attach_body(spec, frame, body) # frame.attach_body(body, ...) keeping the pieces: every body attach goes through it
    meshpack.carry(spec)                    # puts into spec.assets the pieces its meshes name and it does not hold
    meshpack.read(path)                     # bytes of a piece (any loaded pack) or of a real file

    python -m robocare.robots.meshpack pack <package dir> [--meta file.json] <subdir>...   loose OBJ files -> <package dir>/collision.npz
    python -m robocare.robots.meshpack unpack <npz> <dest dir>                            the pieces as OBJ files (for the fitting tools)
"""

import hashlib
import json
import os
import sys

import numpy as np

from robocare.physics import collision_pack

_PACKS = {}  # npz path -> {absolute virtual path: bytes}
_META = {}  # npz path -> meta
_FILES = {}  # absolute virtual path -> bytes (every loaded pack)


def load(npz_path):
    """{absolute virtual path: OBJ bytes} of the archive; the virtual paths lie in the archive's folder."""
    npz_path = os.path.abspath(npz_path)
    got = _PACKS.get(npz_path)
    if got is None:
        root = os.path.dirname(npz_path)
        got, meta = {}, None
        if os.path.exists(npz_path):
            pieces, meta = collision_pack.read(npz_path)
            got = {os.path.join(root, p.name): collision_pack.obj_text(p).encode() for p in pieces}
        _PACKS[npz_path], _META[npz_path] = got, meta
        _FILES.update(got)
    return got


def meta(npz_path):
    load(npz_path)
    return _META[os.path.abspath(npz_path)]


def fit_data(npz_path):
    """The fit document stored with a robot's fitted pieces (the archive's meta), each {"$piece": name} in it replaced by that
    piece's vertex list (metres, [[x, y, z], ...], the stored float64 values). Used for pieces MuJoCo gets as vertices (MjSpec
    mesh uservert), not as OBJ files."""
    pieces, doc = collision_pack.read(npz_path)
    verts = {p.name: np.asarray(p.verts, np.float64).tolist() for p in pieces}

    def fill(o):
        if isinstance(o, dict):
            return verts[o["$piece"]] if set(o) == {"$piece"} else {k: fill(v) for k, v in o.items()}
        if isinstance(o, list):
            return [fill(v) for v in o]
        return o

    return fill(doc)


def listdir(pack, folder):
    """Names of the pieces directly in `folder` (absolute), sorted."""
    folder = os.path.abspath(folder) + os.sep
    return sorted(p[len(folder) :] for p in pack if p.startswith(folder) and os.sep not in p[len(folder) :])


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
    """Attach a robot and carry its in-memory pieces alongside its disk meshes."""
    if child.modelname == "tiago_dual":
        if child.assets:
            return _attach_packed_meshes(parent, child, **kw)
        # Both vendor XMLs are disk-only STL. An empty dictionary with OBJ references is not a raw model.
        if any(mesh.file.lower().endswith(".obj") for mesh in child.meshes):
            raise ValueError("Missing TIAGo packed mesh dictionary")
    if child.modelname == "rby1":
        if child.assets:
            return _attach_packed_meshes(parent, child, **kw)
        # RB-Y1's raw XML also uses OBJ. Only patch._hulls adds the rby1a_ pieces.
        if any(mesh.name.startswith("rby1a_") for mesh in child.meshes):
            raise ValueError("Missing RB-Y1 packed mesh dictionary")
    moved = dict(child.assets)
    child.assets.clear()
    parent.assets.update(moved)
    out = parent.attach(child, **kw)
    carry(parent)
    return out


def _vfs_name(path):
    return os.path.basename(path).casefold()


def _packed_names(parent, child):
    """Disambiguate virtual robot pieces from independently located disk meshes.

    MuJoCo falls back to a case-insensitive basename when searching its VFS,
    even for absolute paths. A robot's base_c10.obj can replace a chair's
    base_c10.obj. Never rename a conflict at the same logical path.
    """
    packed = {}
    for path in child.assets:
        key = _vfs_name(path)
        if key in packed:
            raise ValueError(f"Ambiguous packed robot asset: {path}")
        packed[key] = path
    virtual = set(packed)
    for path in parent.assets:
        key = _vfs_name(path)
        virtual.add(key)
        other = packed.get(key)
        if other is not None and (other != path or parent.assets[path] != child.assets[path]):
            raise ValueError(f"Conflicting robot asset: {path}")

    aliases = {}
    for mesh in parent.meshes:
        path = mesh.file
        piece = packed.get(_vfs_name(path))
        if piece is None or path in parent.assets:
            continue
        if (
            piece in parent.assets
            or not os.path.isabs(path)
            or not os.path.isabs(piece)
            or not os.path.isfile(path)
            or os.path.realpath(path).casefold() == os.path.realpath(piece).casefold()
        ):
            raise ValueError(f"Packed asset shadows parent disk mesh: {path}")
        if piece not in aliases:
            digest = hashlib.sha256(child.assets[piece]).hexdigest()
            aliases[piece] = os.path.join(os.path.dirname(piece), f"robocare_{digest}_{os.path.basename(piece)}")
    if aliases:
        occupied = virtual | {_vfs_name(m.file) for spec in (parent, child) for m in spec.meshes}
        for alias in aliases.values():
            if _vfs_name(alias) in occupied:
                raise ValueError(f"Conflicting robot asset: {alias}")
    return aliases, virtual


def _attach_packed_meshes(parent, child, *, prefix="", suffix="", **kw):
    """Attach packed OBJ pieces alongside the vendor's disk meshes, preserving the reusable child."""
    from mujoco import mjtConflict, mjtIntegrator

    tiago = child.modelname == "tiago_dual"
    if child.textures or child.hfields or child.skins or child.flexes or child.plugins:
        raise ValueError(f"{child.modelname} attachment requires a mesh-only asset set")
    aliases, virtual = _packed_names(parent, child)
    names = {mesh.name for mesh in parent.meshes}
    paths = {}
    for mesh in child.meshes:
        name = prefix + mesh.name + suffix
        if mesh.name and name in names:
            raise ValueError(f"Duplicate attached mesh: {name}")
        names.add(name)
        path = mesh.file
        if not path:
            continue
        if not tiago and mesh.name.startswith("rby1a_") != (path in child.assets):
            raise ValueError(f"RB-Y1 packed mesh mismatch: {path}")
        if path in child.assets:
            resolved = path.lower().endswith(".obj") and child.assets[path]
        else:
            if _vfs_name(path) in virtual:
                raise ValueError(f"Parent asset shadows disk mesh: {path}")
            # An attached mesh retains its own compiler directory. Never resolve a relative path via cwd.
            # RB-Y1 keeps meshdir="assets" relative to its original XML, not the scene XML.
            disk = os.path.join("" if tiago else child.modelfiledir, mesh.compiler.meshdir, path)
            resolved = (
                path.lower().endswith(".stl" if tiago else ".obj") and os.path.isabs(disk) and os.path.isfile(disk)
            )
        if not mesh.name or not resolved:
            raise ValueError(f"Unresolved {child.modelname} mesh: {path}")
        paths[name] = path
    if set(child.assets) - set(paths.values()):
        raise ValueError(f"Unexpected {child.modelname} mesh dictionary: orphan keys")
    assets = dict(parent.assets)
    for path, data in child.assets.items():
        assets[aliases.get(path, path)] = data

    # Native attachment can rewrite the input spec. The scene owns the integrator, not this temporary copy.
    part = child.copy()
    if (
        tiago
        and parent.compiler.conflict == mjtConflict.mjCONFLICT_WARNING
        and parent.option.integrator == mjtIntegrator.mjINT_DISCRETE
        and part.option.integrator == mjtIntegrator.mjINT_IMPLICITFAST
    ):
        part.option.integrator = parent.option.integrator
    out = parent.attach(part, prefix=prefix, suffix=suffix, **kw)
    # Native attachment affixes filenames even for meshes that only exist at the original disk paths.
    # Restore the file references and their dictionary keys together. MjSpec.assets assignment alone merges.
    for name, path in paths.items():
        mesh = parent.mesh(name)
        if mesh is None:
            raise ValueError(f"{child.modelname} attachment missing mesh: {name}")
        mesh.file = aliases.get(path, path)
    for alias in set(parent.assets) - assets.keys():
        del parent.assets[alias]
    parent.assets.update(assets)
    # Preserve the lookup for any later attach_body / carry operation.
    for path, alias in aliases.items():
        if path in _FILES:
            _FILES[alias] = assets[alias]
    carry(parent)
    return out


def attach_body(spec, frame, body, prefix="", suffix=""):
    """frame.attach_body(body, prefix, suffix), frame being in `spec`, keeping the robot's in-memory pieces: MuJoCo copies the
    meshes of the attached tree (they name their pieces by path) but not the bytes, which stay in the source spec's assets, so
    the new spec would not compile ("Error opening file .../hulls/....obj")."""
    out = frame.attach_body(body, prefix, suffix)
    carry(spec)
    return out


def carry(spec):
    """Puts into spec.assets every piece of a loaded pack that a mesh of the spec names and the spec does not hold yet (after an
    attach). The bytes are the pack's, so the compiled model is the one built from the source spec. Returns how many it added."""
    n = 0
    for m in spec.meshes:
        f = m.file
        if f and f not in spec.assets:
            data = _FILES.get(os.path.abspath(f))
            if data is not None:
                spec.assets[f] = data
                n += 1
    return n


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
    collision_pack.write(path, [collision_pack.from_obj_text(n, t) for n, t in texts], meta=meta_doc)
    return path, len(texts)


def unpack(npz_path, dest):
    pieces, meta_doc = collision_pack.read(npz_path)
    for pc in pieces:
        p = os.path.join(dest, pc.name)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as fh:
            fh.write(collision_pack.obj_text(pc))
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
            del a[i : i + 2]
        print(*pack(a[1], a[2:], m))
    elif len(a) == 3 and a[0] == "unpack":
        print(unpack(a[1], a[2]), "pieces")
    else:
        sys.exit(__doc__)
