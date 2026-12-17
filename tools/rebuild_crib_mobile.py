"""Build a private crib_mobile contact overlay from authorized stock assets, or verify one.

No renderer, simulation, scene, occupant, or controller. Nothing in the source or pack is edited.
Use one fresh process with pinned numpy/scipy/bpy and single-thread BLAS. The linked Blender file
is inspected as data, never opened as an executable startup document. Unknown inputs fail closed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

TABLE = "benchmark/s06/data/selfcollide.json"
MOBILE = "objects/crib_mobile"
OUTPUTS = {
    "assets/objects/crib_mobile/collision.npz": "0b2f50a62c2f5a08a48a9b8d82c6dd25f858abfbb15c364466c646fddfe32872",
    "assets/objects/crib_mobile/object.json": "42ebb823177f4d3966d33adf3e1a0834d6bd8e272d2ef4a352cda5a4dbaa56a4",
    "benchmark/s06/data/selfcollide.json": "74eb64de37fc36e09c8a96f64bf63b6020e6dc14859774cf083eff9068faa9f3",
}
INPUTS = {
    "objects/crib_mobile/collision.npz": "665fc52b807f5a5c6859894f41bf201bb2a53def668ba5986b5565dd0eb3a912",
    "objects/crib_mobile/look.blend": "49db5ee920e01a271bd7c8ded812fc92fe45e9e0b7b24834a766aae3bf24a669",
    "objects/crib_mobile/object.json": "e79d6cce046b417054208e8bd12c363fa1a2469c130a7851629e5d9c1e004a27",
    "objects/felt_bear/collision.npz": "9a4e1a84f8c2fa21f5f9f5cea71b3a2b9796a589918510e0e5b6055d1fe6094a",
    "objects/felt_bear/look.blend": "0a2ff0edcf72f8bd4ae316ccdef7a6c588f1706b396eef029bcf8052e0830ded",
    "objects/felt_bear/object.json": "44d9f8a29ec958b0a508c216202e0f42c32e60a1dfe69fd51325c689b14772f7",
    "objects/felt_bird/collision.npz": "6fd08eb0de38c4e6544530eaea8727948d6e074c93251c65fdb1fd785df03c3b",
    "objects/felt_bird/look.blend": "5ecafd7b4ac0c45ddb48bf311e77b55a76e7b56d5d9605dd7bd2df8801644f1a",
    "objects/felt_bird/object.json": "b6964657e6fb74d30669bcd4ac72cd5e3c7b537df019174c7e1272c0026fc4a8",
    "objects/felt_fox/collision.npz": "c4eb1cae097f2220d3326167f2e613ee110637f7e9bcef74e0832564bab19ee0",
    "objects/felt_fox/look.blend": "a0a0c52ecf2e2784776ab449b804500baea569dc9efb2ce6e8724966e5be075a",
    "objects/felt_fox/object.json": "e841912e9ce69ccb2953549f6dd033e75324a5eebef4186f82c55dd189d0ac51",
    "objects/felt_sheep/collision.npz": "b004a20169162d554b6c8a0dfa25cae825fe044d2554d5be7bd8c409d6779bad",
    "objects/felt_sheep/look.blend": "274f7ab7c8182df33468fa99a68e92538844cf61774d93b1f7d8396f885af290",
    "objects/felt_sheep/object.json": "81bd381b5bf40821d9d988cd4342a557131d2c966f097aadfee10fda8b9b0b06",
    "objects/felt_whale/collision.npz": "dbd195252a208baae03ff3af1b99b9d6d64b32488aa48639942bc6f66c0bc3e6",
    "objects/felt_whale/look.blend": "a7cc7d99fa2d6e0794e69ade0cf3f10c217f4df311992ca75f9df64a6e3eb4c6",
    "objects/felt_whale/object.json": "6049fc7806dcd93ef2f8b6de57a9b1d7293d28977c5e9b3983a37a86d69015a0",
}
ORIGINAL_TABLE = "54494557a6bee214eddd74d079e6348276f49855e62fc4c0c31db9a29019fb2d"
# Existing stock hub measured via mobile.parts and model.compile_scene. Principal mass
# frame in hanger coordinates. Preserve this component, not a fictitious full-hanger density.
HUB = {
    "ipos": [-9.598573235080598e-10, -0.34999999903083584, 0.45579781700618277],
    "iquat": [
        0.7071067811864775,
        3.1567856866473226e-07,
        3.1567856866473226e-07,
        0.7071067811864775,
    ],
    "inertia": [7.626444248140244e-07, 7.626442262012819e-07, 6.662466482743413e-07],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verify(output):
    """Return checked SHA-256 map. Refuse any missing, nonregular, or modified member."""
    root = Path(output)
    expected = {Path(name) for name in OUTPUTS}
    expected |= {parent for f in expected for parent in f.parents if parent != Path(".")}
    if not root.is_dir() or root.is_symlink():
        raise ValueError("expected a detached overlay directory")
    for item in root.rglob("*"):
        if item.is_symlink() or item.relative_to(root) not in expected:
            raise ValueError(f"unexpected overlay entry: {item.name}")
    for name, h in OUTPUTS.items():
        p = root / name
        if not p.is_file() or p.is_symlink() or sha(p) != h:
            raise ValueError(f"unexpected output: {name}")
    return OUTPUTS.copy()


def _mesh(blend, animals):
    import bpy
    import numpy as np

    def world(o):
        return (
            o.matrix_basis.copy()
            if o.parent is None
            else world(o.parent) @ o.matrix_parent_inverse @ o.matrix_basis
        )

    name = "crib_mobile__hanger_body"
    with bpy.data.libraries.load(str(blend), link=True) as (src, dst):
        if name not in src.collections:
            raise ValueError("missing hanger")
        dst.collections = [name]
    (col,) = dst.collections
    vs = []
    ts = []
    ns = []
    parts = []
    group = []
    vpart = []
    nv = 0
    for o in col.all_objects:
        if o.type != "MESH" or o.hide_render:
            continue
        if o.modifiers or o.constraints:
            raise ValueError("expected static link geometry")
        mesh = o.data
        G = np.array(world(o))
        G[:3, 3] -= np.array(col.instance_offset)
        u = np.empty((len(mesh.vertices), 3), np.float32)
        mesh.vertices.foreach_get("co", u.ravel())
        pts = u @ G[:3, :3].T + G[:3, 3]
        mesh.calc_loop_triangles()
        tri = np.empty((len(mesh.loop_triangles), 3), np.int32)
        mesh.loop_triangles.foreach_get("vertices", tri.ravel())
        i = len(ns)
        ns.append(o.name)
        vs.append(pts)
        ts.append(tri + nv)
        nv += len(pts)
        vpart.extend([i] * len(pts))
        parts.extend([i] * len(tri))
        group.extend(
            [animals.index(o.name[4:]) if o.name.startswith("fig_") else -1] * len(tri)
        )
    if nv != 78478 or len(ns) != 49 or len(parts) != 155432:
        raise ValueError("unexpected native visual mesh")
    return {
        "v": np.vstack(vs),
        "t": np.vstack(ts),
        "vpart": np.array(vpart, np.int16),
        "part": np.array(parts, np.int16),
        "part_names": ns,
        "group": np.array(group, np.int16),
        "pivot": np.array([0.0, -0.35, 0.464]),
    }


def _mass(n, x, A):
    """Volume moments by 0.25 mm voxel integration. Closed surfaces on depth rays occupancy;
    overlaps are assigned once, in hub / animals / wooden support / textile order.

    Animal masses come from their five independent same-scale assets. Structural material
    densities use midpoints of the engine's wood_finished (400..900) and fabric (80..700)
    kg/m³ bands. Decorative piping and open stitching are included in the carrier finish,
    not separate solid masses. Estimates, not measured loads. Return per-kg full tensor.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.transform import Rotation as Rot

    v = n["v"].astype(float)
    t = n["t"]
    names = n["part_names"]
    hub = HUB
    eye = np.eye(3)
    animals = x["figures"]
    HSTEP = 0.00025
    OFFSET = np.array([-0.1913901743, -0.515277187, 0.164671924])
    K = 2048

    # Vertical ray intersection at each cell centre, using half-open edges, distinct non-aligned grid origin.
    def occupied(tri):
        grid = (tri - OFFSET) / HSTEP
        low = np.ceil(grid[:, :, :2].min(1)).astype(int)
        high = np.floor(grid[:, :, :2].max(1)).astype(int)
        ext = high - low + 1
        count = ext.prod(1)
        assert np.all(count >= 0)
        samples = []
        for start in range(0, len(tri), 500):
            a = slice(start, start + 500)
            ii = np.repeat(np.arange(start, start + len(count[a])), count[a])
            if not len(ii):
                continue
            jj = np.arange(len(ii)) - np.repeat(
                np.cumsum(count[a]) - count[a], count[a]
            )
            X = low[ii, 0] + jj % ext[ii, 0]
            Y = low[ii, 1] + jj // ext[ii, 0]
            p = grid[ii]
            o = p[:, 0]
            b = p[:, 1] - o
            c = p[:, 2] - o
            den = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
            active = abs(den) > 1e-15
            den[~active] = 1.0
            qx = X - o[:, 0]
            qy = Y - o[:, 1]
            g = (qx * c[:, 1] - qy * c[:, 0]) / den
            f = (qy * b[:, 0] - qx * b[:, 1]) / den
            inside = active & (g >= 0) & (f >= 0) & (g + f <= 1)
            depth = (o[:, 2] + g * b[:, 2] + f * c[:, 2])[inside]
            samples.append(
                (X[inside] * K + Y[inside]) * K + np.ceil(depth).astype(np.int64)
            )
        if not samples:
            return np.array([], np.int64)
        a = np.sort(np.concatenate(samples))
        assert len(a) % 2 == 0 and np.all(a[::2] // K == a[1::2] // K), (
            "open vertical intervals"
        )
        cnt = a[1::2] - a[::2]
        return np.arange(cnt.sum()) + np.repeat(a[::2] - np.cumsum(cnt) + cnt, cnt)

    def cells(i):
        face = t[n["part"] == i]
        vs, ii = np.unique(v[face].reshape(-1, 3).round(8), axis=0, return_inverse=True)
        ii = ii.reshape(-1, 3)
        q = coo_matrix(
            (np.ones(ii.size), (ii.ravel(), np.roll(ii, 1, axis=1).ravel())),
            shape=(len(vs), len(vs)),
        )
        ns, lab = connected_components(q, directed=False)
        return np.unique(
            np.concatenate([occupied(v[face[lab[ii[:, 0]] == k]]) for k in range(ns)])
        )

    def parallel(c):
        return (c @ c) * eye - np.outer(c, c)

    def xyz(a):
        return OFFSET + HSTEP * np.column_stack((a // K // K, a // K % K, a % K))

    def sense(a, mass):
        z = xyz(a)
        ctr = z.mean(0)
        cov = (z - ctr).T @ (z - ctr) / len(z) + eye * HSTEP**2 / 12
        return ctr, mass * (np.trace(cov) * eye - cov)

    hubR = Rot.from_quat(hub["iquat"], scalar_first=True).as_matrix()
    allmass = []
    used = np.zeros((K**3 // 8,), np.uint8)
    legs = [1, 2, 13, *[i for i in range(15, 40) if (i - 15) % 5 != 4], 40, 41]
    textiles = [3, 5, 7, 9, 11, 19, 24, 29, 34, 39, 44, 45, 46, 47, 48]
    figs = [4, 6, 8, 10, 12]
    for i in [0, *figs, *legs, *textiles]:
        a = cells(i)
        ids8 = a >> 3
        bits = (1 << (a & 7)).astype(np.uint8)
        retain = a[(used[ids8] & bits) == 0]
        np.bitwise_or.at(used, ids8, bits)
        volume = len(retain) * HSTEP**3
        if i == 0:
            material = "original hub"
            mass = x["bodies"]["hanger_body"]["mass"]
            ctr = np.array(hub["ipos"])
            ic = hubR @ np.diag(hub["inertia"]) @ hubR.T
        elif i in figs:
            material = "published felt"
            f = "felt_" + animals[figs.index(i)]
            mass = read(A / "objects" / f / "object.json")["bodies"]["body"]["mass"]
            ctr, ic = sense(retain, mass)
        else:
            material = "wood_finished" if i in legs else "fabric"
            density = 650.0 if i in legs else 390.0
            mass = density * volume
            ctr, ic = sense(retain, mass)
        assert len(retain) and np.isfinite(ic).all()
        allmass.append(
            {
                "part": i,
                "name": names[i],
                "material": material,
                "volume": volume,
                "before": len(a) * HSTEP**3,
                "mass": mass,
                "pos": ctr,
                "Ic": ic,
            }
        )
    m = sum(s["mass"] for s in allmass)
    c = sum(s["pos"] * s["mass"] for s in allmass) / m
    I = sum(s["Ic"] + s["mass"] * parallel(s["pos"] - c) for s in allmass)
    p = n["pivot"]
    iz = sum(
        s["Ic"][2, 2] + s["mass"] * sum((s["pos"][:2] - p[:2]) ** 2) for s in allmass
    )
    assert abs(iz - (I + m * parallel(c - p))[2, 2]) < 1e-13
    check = np.linalg.eigvalsh(I)
    assert check.min() > 0 and 2 * check.max() < check.sum()
    massgroups = {
        k: sum(s["mass"] for s in allmass if s["material"] == k)
        for k in ["original hub", "wood_finished", "fabric", "published felt"]
    }
    return {
        "cell_m": HSTEP,
        "parts": allmass,
        "mass": m,
        "pos": c,
        "inertia": I,
        "full_inertia_per_kg": (I / m)[(0, 1, 2, 0, 0, 1), (0, 1, 2, 1, 2, 2)],
        "Ihinge": iz,
        "principal": check,
        "groups": massgroups,
        "trim": [14, 42, 43],
    }


def _fit(n, x, cp, J, pout):
    import numpy as np
    from scipy.spatial import ConvexHull, HalfspaceIntersection

    v = n["v"].astype(float)
    t = n["t"]
    ids = n["vpart"]
    assert len(v) == 78478 and len(t) == 155432
    body = x["bodies"]["hanger_body"]
    assert body["collision"] == ["hanger_body_c0"]
    parts, mdata = cp.read(J / "collision.npz")
    recipe = {
        "hanger_body_c0": {
            "feature": "stock hub",
            "group": 13,
            "material": "wood_finished",
        }
    }
    assert len(parts) == 11

    # Every triangle assigned whole to a single leaf. Each support fit constructed with <=33 facets (<=62 vertices): no engine mesh decimation.
    def split(f):
        a = v[t[f]]
        center = a.mean(1)
        mat = np.linalg.eigh(np.cov(center.T))[1]
        axes = np.vstack((mat[:, -1], mat[:, -2], np.eye(3)))
        best = None
        for ax in axes:
            z = center @ ax
            cut = z.mean()
            u = z < cut
            if min(u.sum(), (~u).sum()) < len(u) * 0.18:
                continue
            # Prefer a waist rather than chopping a limb. Cheap first-stage box proxy on split centroids.
            w = sum(np.prod(np.ptp(center[g] @ mat, axis=0)) for g in (u, ~u))
            score = w * (1 + 0.5 * abs(u.mean() - 0.5))
            if best is None or score < best[0]:
                best = score, u
        if best is None:
            u = np.arange(len(f)) < len(f) // 2
        else:
            u = best[1]
        return f[u], f[~u]

    def envelope(V):
        p = np.unique(V, axis=0)
        h = ConvexHull(p)
        p = p[h.vertices]
        c = p.mean(0)
        points = p - c  # greedy outward halfspace refinement
        dirs = list(np.vstack((np.eye(3), -np.eye(3))))
        for k in range(6, 34):
            M = np.asarray(dirs)
            hp = np.c_[M, -np.max(points @ M.T, axis=0) - 0.00002]
            verts = HalfspaceIntersection(hp, np.zeros(3)).intersections + c
            e = h.equations
            err = verts @ e[:, :3].T + e[:, 3]
            mx = float(err.max())
            if k == 33 or mx < 0.00016:
                break
            dirs.append(e[err.max(0).argmax(), :3])
        verts = np.unique(np.round(verts, 8), axis=0)
        a = ConvexHull(verts)
        assert len(verts) <= 62
        faces = a.simplices.copy()
        q = verts[faces]
        z = (
            np.einsum(
                "ij,ij->i",
                np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]),
                a.equations[:, :3],
            )
            < 0
        )
        faces[z] = faces[z, ::-1]
        assert np.max(p @ a.equations[:, :3].T + a.equations[:, 3]) < -0.000017
        return verts, faces, float(mx)

    assign = np.full(len(t), -1, np.int16)
    body["geom_material"] = {}
    proxies = {}
    for i, name in enumerate(x["figures"]):
        groups = [np.flatnonzero(n["group"] == i)]
        for level in range(3):
            groups = [q for g in groups for q in split(g)]
        for idx, g in enumerate(groups):
            nm = f"hanger_body_{name}_{idx:02d}"
            vert, faces, mx = envelope(v[t[g]].reshape(-1, 3))
            parts.append(cp.Piece(nm + ".obj", vert, faces.tolist(), 8))
            body["collision"].append(nm)
            body["geom_material"][nm] = "fabric"
            recipe[nm] = {
                "feature": name,
                "group": i,
                "material": "fabric",
                "planes_gap_m": mx,
                "triangles": len(g),
            }
            assign[g] = idx
            proxies[nm] = vert

    body["prims"] = []

    def prim(typ, label, g, p, size, mat="wood_finished", z=(0.0, 0.0, 1.0)):
        z = np.array(z)
        z = z / np.linalg.norm(z)
        q = np.r_[1 + z[2], -z[1], z[0], 0.0]
        q = q / np.linalg.norm(q)
        key = "hanger_body_prim" + str(len(body["prims"]))
        body["prims"].append(
            {
                "type": typ,
                "pos": np.asarray(p),
                "size": np.asarray(size),
                "quat": q,
                "material": mat,
            }
        )
        recipe[key] = {"feature": label, "group": g, "material": mat}

    def line(a, b, r, label, g, mat="wood_finished", typ="capsule"):
        prim(typ, label, g, (a + b) / 2, [r, np.linalg.norm(b - a) / 2], mat, b - a)

    axis = np.array([0.0, -0.35, 0.0])
    K = 32
    # 120mm nominal swept torus; chords centred to halve sagitta. Include 1mm piping and stitches inside this same tube, no disc.
    L = axis + [0.0, 0.0, 0.45215]
    ring = np.array(
        [
            L
            + 0.12036
            * np.array(
                [math.cos(2 * math.pi * i / K), math.sin(2 * math.pi * i / K), 0.0]
            )
            for i in range(K)
        ]
    )
    for i in range(K):
        line(ring[i], ring[(i + 1) % K], 0.00408, "rim", 10)
    for i in range(2):
        a = math.radians(18 + 90 * i)
        u = np.array([math.cos(a), math.sin(a), 0.0])
        p = axis + [0, 0, 0.452 + 0.003 * i]
        line(
            p - 0.130 * u,
            p + 0.130 * u,
            0.00351,
            "stick" + str(i),
            11 + i,
            typ="cylinder",
        )
    for i in range(5):
        Q = v[ids == (3 + i * 2)]
        c = Q.mean(0)[:2]
        low = min(Q[:, 2])
        high = max(Q[:, 2])
        line(np.r_[c, low], np.r_[c, high], 0.00061, "thread", 5 + i, "fabric")
        line(np.r_[c, 0.397], np.r_[c, 0.448], 0.00116, "braid", 5 + i, "fabric")
        for k in range(4):
            a = v[ids == (15 + 5 * i + k)]
            s = np.ptp(a, axis=0) * 0.5
            p = (a.min(0) + a.max(0)) * 0.5
            scale = max(1.0, float(np.linalg.norm((a - p) / s, axis=1).max()))
            prim(
                "ellipsoid",
                "socket" if not k else "bead",
                5 + i,
                p,
                s * scale + 0.00001,
            )
        # Soft felt ornament thin in the radial direction, never a solid connection between cords.
        a = v[ids == 44 + i]
        center = a.mean(0)
        normal = np.linalg.eigh(np.cov(a.T))[1][:, 0]
        normal = normal if normal[0] >= 0 else -normal
        prim("cylinder", "star", 5 + i, center, [0.01225, 0.00242], "fabric", normal)
    prim(
        "ellipsoid", "finial", 13, axis + [0.0, 0.0, 0.440], [0.01103, 0.01103, 0.00803]
    )
    prim("cylinder", "collar", 13, axis + [0.0, 0.0, 0.446], [0.01391, 0.00281])
    cp.write(pout / "collision.npz", parts, mdata)
    return json.loads(
        json.dumps(
            body, sort_keys=True, allow_nan=False, default=lambda val: val.tolist()
        )
    )


def generate(assets, source, output):
    """assets: stock pack root. source: checkout. output: new directory, outside both."""
    if not __debug__:
        raise RuntimeError("Python -O is unsupported")
    A = Path(assets).resolve(strict=True)
    source = Path(source).resolve(strict=True)
    if Path(output).is_symlink():
        raise ValueError("a link cannot be used as the output directory")
    output = Path(output).resolve()
    if output.exists() or any(output.is_relative_to(p) for p in (A, source)):
        raise ValueError(
            "choose a new output directory outside the source and asset pack"
        )
    for name, h in INPUTS.items():
        if sha(A / name) != h:
            raise ValueError(f"unexpected asset: {name}")
    oldhash = sha(source / TABLE)
    if oldhash not in (ORIGINAL_TABLE, OUTPUTS[TABLE]):
        raise ValueError("unexpected self-collision table")
    for k in [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[k] = "1"
    sys.path.insert(0, str(source))
    from roboaide.physics import collision_pack as cp
    from roboaide.physics import selfcollide as sc

    for mod in (cp, sc):
        if not Path(mod.__file__).resolve().is_relative_to(source):
            raise RuntimeError("using an unexpected engine package")
    J = A / MOBILE
    x = read(J / "object.json")
    animals = x["figures"]
    n = _mesh(J / "look.blend", animals)
    u = _mass(n, x, A)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".mobile-") as work:
        out = Path(work) / "overlay"
        p = out / "assets" / MOBILE
        p.mkdir(parents=True)
        b = _fit(n, x, cp, J, p)
        b["inertial"] = {
            "pos": u["pos"].tolist(),
            "inertia": u["full_inertia_per_kg"].tolist(),
        }
        b["mass"] = u["mass"]
        b["volume"] = sum(e["volume"] for e in u["parts"])
        b["density"] = b["mass"] / b["volume"]
        x["bodies"]["hanger_body"] = b
        x["fit_skip"] = [
            v for v in x["fit_skip"] if v not in ("thread", "fig_", "stick")
        ]
        (p / "object.json").write_bytes(
            (json.dumps(x, indent=1, sort_keys=False, allow_nan=False) + "\n").encode()
        )
        f = out / TABLE
        f.parent.mkdir(parents=True)
        text = (source / TABLE).read_text(encoding="utf-8")
        row = json.loads(text)
        a = row["assets"]["crib_mobile"]
        assert a["pairs"] == [["base_c6", "button_body_c0", "collide"]]
        a.update(signature=sc.signature(x), n_geoms=len(sc.geom_names(x)))
        assert a["signature"] == "e49ad4ba95cdf793" and a["n_geoms"] == 122
        if oldhash == ORIGINAL_TABLE:
            start = text.index('"crib_mobile"')
            text = text[:start] + re.sub(
                r'("n_geoms":\s*)11\b',
                lambda z: z[1] + str(a["n_geoms"]),
                text[start:].replace("b4439398d64d175d", a["signature"]),
                count=1,
            )
        assert json.loads(text) == row
        f.write_bytes(text.encode())
        verify(out)
        if output.exists():
            raise FileExistsError(output)
        out.rename(output)
    return verify(output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path)
    p.add_argument("--source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    if a.verify:
        if a.assets or a.source:
            p.error("use --verify --out DIR alone")
        result = verify(a.out)
    else:
        if not a.assets or not a.source:
            p.error("both --assets and --source are required to build")
        result = generate(a.assets, a.source, a.out)
    print(json.dumps(result, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
