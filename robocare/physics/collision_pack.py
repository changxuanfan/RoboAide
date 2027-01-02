"""collision.npz: all convex collision pieces of one object (or one robot) in one file.

Format "robocare-collision/1" (numpy .npz, compressed):
    format        str        "robocare-collision/1"
    names         str[n]     piece names (the OBJ file name a piece had: "body_c0.obj", or "fit/base_f00.obj" for a robot)
    vert_counts   int32[n]   vertices per piece
    verts         float64[V, 3]  vertices in the piece's frame (metres), pieces one after the other
    face_counts   int32[n]   faces per piece
    face_sizes    int32[F]   corners per face (3: triangle, 4: quad, ...)
    face_index    int32[sum face_sizes]  the faces' corners, 0-based, local to their piece
    decimals      int32[n]   how the piece's vertices are written as text: d >= 0 fixed with d decimals, -1 the shortest form
                             that reads back as the same number
    header        str[n]     the comment lines a piece's text starts with ("" when none)
    trailer       str[n]     the blank or comment lines after its last vertex or face line ("" when none)
    obj_crc32     uint32[n], obj_bytes int64[n]   CRC-32 and size of each piece's OBJ text (a cache key without writing the text)
    meta          str        optional: a JSON document that goes with the pieces (a robot's fit manifest)

Fixed-precision triangles can be given to MuJoCo directly in MJCF. Other pieces use OBJ text on disk or through MjSpec.assets.
Both paths retain the published vertex rounding and the exact order of vertices and faces.

    pieces, meta = read(path)                 # [Piece(name, verts, faces, decimals, header)], dict or None
    write(path, pieces, meta=None)
    from_obj_text(name, text) -> Piece        # the arrays of a published OBJ text (Piece.exact: obj_text gives the text back)
    obj_text(piece) -> str
"""

import io
import json
import zlib
from dataclasses import dataclass

import numpy as np

FORMAT = "robocare-collision/1"


@dataclass
class Piece:
    name: str
    verts: np.ndarray  # float64 (n, 3)
    faces: list  # [[corner, ...], ...] 0-based
    decimals: int = 6
    header: str = ""
    trailer: str = ""
    exact: bool = True  # obj_text(piece) == the text it was made from


def _num(x, decimals):
    if decimals >= 0:
        return "%.*f" % (decimals, x)
    r = repr(float(x))
    return r[:-2] if r.endswith(".0") else r


def obj_text(p):
    out = [p.header]
    verts = np.asarray(p.verts, np.float64)
    # Keep Python's %f rounding, including signed zero. Only batch regular xyz rows
    # with fixed precision; other inputs retain the scalar formatter and its errors.
    if verts.ndim == 2 and verts.shape[1] == 3 and type(p.decimals) is int and 0 <= p.decimals <= 17:
        line = "v" + f" %.{p.decimals}f" * 3 + "\n"
        for i in range(0, len(verts), 1024):
            block = verts[i : i + 1024]
            out.append((line * len(block)) % tuple(block.ravel().tolist()))
    else:
        out += ["v %s %s %s\n" % tuple(_num(x, p.decimals) for x in v) for v in verts]
    for face in p.faces:
        if isinstance(face, (list, tuple)) and len(face) == 3:
            a, b, c = face
            out.append(f"f {a + 1} {b + 1} {c + 1}\n")
        else:
            out.append("f " + " ".join(str(i + 1) for i in face) + "\n")
    out.append(p.trailer)
    return "".join(out)


def from_obj_text(name, text):
    """The piece of an OBJ text of "v x y z" and "f a b c ..." lines (with leading comment lines). Its decimals are those every
    coordinate is written with, or -1 when they differ. Raises ValueError when the vertex and face lines do not come back."""
    header, v, f, places = [], [], [], set()
    lines = text.splitlines(keepends=True)
    k = 0
    while k < len(lines) and lines[k].startswith("#"):
        header.append(lines[k])
        k += 1
    e = len(lines)
    while e > k and (not lines[e - 1].split() or lines[e - 1].lstrip().startswith("#")):
        e -= 1
    for line in lines[k:e]:
        p = line.split()
        if not p or p[0] == "#":
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
            places |= {len(x.split(".")[1]) if "." in x and "e" not in x.lower() else -1 for x in p[1:4]}
        elif p[0] == "f":
            f.append([int(x.split("/")[0]) - 1 for x in p[1:]])
        else:
            raise ValueError(f"{name}: OBJ line kind {p[0]!r} is not stored")
    dec = places.pop() if len(places) == 1 and -1 not in places else -1
    piece = Piece(name, np.array(v, np.float64).reshape(-1, 3), f, dec, "".join(header), "".join(lines[e:]))

    def data(t):
        return [" ".join(x.split()) for x in t.splitlines() if x.split() and x.split()[0] in ("v", "f")]

    back = obj_text(piece)
    same_numbers = [tuple(map(float, x.split()[1:])) if x.startswith("v ") else x for x in data(back)] == [
        tuple(map(float, x.split()[1:])) if x.startswith("v ") else " ".join(t.split("/")[0] for t in x.split())
        for x in data(text)
    ]
    if not same_numbers:
        raise ValueError(f"{name}: its vertex and face lines do not come back from the arrays")
    piece.exact = back == text
    return piece


def write(path, pieces, meta=None):
    texts = [obj_text(p).encode() for p in pieces]
    faces = [f for p in pieces for f in p.faces]
    extra = {} if meta is None else dict(meta=np.array(json.dumps(meta)))
    np.savez_compressed(
        path,
        format=np.array(FORMAT),
        names=np.array([p.name for p in pieces], dtype=str),
        vert_counts=np.array([len(p.verts) for p in pieces], np.int32),
        verts=np.concatenate([np.asarray(p.verts, np.float64).reshape(-1, 3) for p in pieces])
        if pieces
        else np.zeros((0, 3)),
        face_counts=np.array([len(p.faces) for p in pieces], np.int32),
        face_sizes=np.array([len(f) for f in faces], np.int32),
        face_index=np.array([i for f in faces for i in f], np.int32),
        decimals=np.array([p.decimals for p in pieces], np.int32),
        header=np.array([p.header for p in pieces], dtype=str),
        trailer=np.array([p.trailer for p in pieces], dtype=str),
        obj_crc32=np.array([zlib.crc32(t) for t in texts], np.uint32),
        obj_bytes=np.array([len(t) for t in texts], np.int64),
        **extra,
    )


def listing(path):
    """[(name, crc32, bytes)] of the pieces' OBJ texts, read without the arrays."""
    with np.load(path) as z:
        return [(str(n), int(c), int(b)) for n, c, b in zip(z["names"], z["obj_crc32"], z["obj_bytes"])]


def read(path):
    """([Piece], meta or None)."""
    with np.load(path) as z:
        if str(z["format"]) != FORMAT:
            raise ValueError(f"{path}: format {z['format']!s}, expected {FORMAT}")
        names, vc, V, fc, fs, fi = (
            z["names"],
            z["vert_counts"],
            z["verts"],
            z["face_counts"],
            z["face_sizes"],
            z["face_index"],
        )
        dec, hdr, trl = z["decimals"], z["header"], z["trailer"]
        meta = json.loads(str(z["meta"])) if "meta" in z.files else None
    tri = bool((fs == 3).all())
    starts = np.concatenate([[0], np.cumsum(fs)]).astype(np.int64)
    out, a, b = [], 0, 0
    for k, n in enumerate(names):
        if tri:  # all triangles: one reshape
            faces = fi[3 * b : 3 * (b + int(fc[k]))].reshape(-1, 3).tolist()
        else:
            faces = [fi[starts[j] : starts[j + 1]].tolist() for j in range(b, b + int(fc[k]))]
        out.append(Piece(str(n), V[a : a + int(vc[k])], faces, int(dec[k]), str(hdr[k]), str(trl[k])))
        a, b = a + int(vc[k]), b + int(fc[k])
    return out, meta


def triangle_meshes(data):
    """MJCF vertex/face strings by OBJ stem, or None for the OBJ importer.

    Fixed-precision triangles transfer directly with the original rounding
    and face order. Leave polygon triangulation and variable-precision text
    to the same OBJ import path used by robots and custom archives.
    """
    with np.load(io.BytesIO(data)) as z:
        if str(z["format"]) != FORMAT:
            raise ValueError(f"Expected {FORMAT}")
        decimals = z["decimals"]
        if not (z["face_sizes"] == 3).all() or not ((0 <= decimals) & (decimals <= 17)).all():
            return None
        names, counts, faces = z["names"], z["vert_counts"], z["face_counts"]
        vertices, indices = z["verts"], z["face_index"]
    out = {}
    v = f = 0
    for name, nv, nf, d in zip(names.tolist(), counts.tolist(), faces.tolist(), decimals.tolist(), strict=True):
        if not name.endswith(".obj") or name[:-4] in out:
            raise ValueError(f"Invalid collision piece {name}")
        if nv <= 0 or nf <= 0:
            return None
        if v + nv > len(vertices) or f + 3 * nf > len(indices):
            raise ValueError("Incomplete collision piece counts")
        # MJCF takes zero-based indices, exactly as stored. Format one whole
        # piece per operation rather than constructing a list per triangle.
        xyz = (f"%.{d}f " * (3 * nv)) % tuple(vertices[v : v + nv].ravel().tolist())
        tri = ("%d " * (3 * nf)) % tuple(indices[f : f + 3 * nf].tolist())
        out[name[:-4]] = (xyz[:-1], tri[:-1])
        v += nv
        f += 3 * nf
    if v != len(vertices) or f != len(indices):
        raise ValueError("Incomplete collision piece counts")
    return out
