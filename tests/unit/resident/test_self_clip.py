"""Regression check for people clipping through themselves at every published opening (the drawn skin and clothes, not the collision
shapes). Each published record is put on its person in an empty scene (the record's joint angles; where the person stands does not
matter) and the drawn surfaces are skinned as the renderer skins them.

Rule (fixed before measuring, the people census's rule):
  - parts: head (neck, face), torso (spine, pelvis, clavicle, shoulder, breast), upperarm / forearm / hand (wrist, metacarpals) /
    finger1-5, thigh / shin / foot per side; a vertex belongs to the part of its bone with the largest skin weight;
  - every vertex of part A (skin and cloth layers; eyes, brows, lashes, hair and glasses left out) is tested against the surfaces of
    that person's parts that are neither A nor chain-adjacent to A (torso-head, torso-upperarm, upperarm-forearm, forearm-hand,
    hand-finger, torso-thigh, thigh-shin, shin-foot);
  - a hit on part B is dropped when the vertex has >= 0.05 skin weight on a bone of part B (the shared-weight fold zone);
  - signed distance: closest point on the triangle set, sign by the interpolated vertex normal, only |d| < 40 mm counted, hits whose
    closest point lies on an open garment edge dropped;
  - shoes: every shoe vertex against the whole body surface (the faces hidden under the shoe included): a shoe vertex inside the foot
    is the foot showing through the shoe.
FAIL when any vertex is more than 2 mm in (self) or any shoe vertex more than 2 mm inside the body.

Records: roboaide/resident/data/household_openings.json and old_person_openings.json, benchmark/s01/data/openings.json (the S01
resident's five states), the S04 seated records (benchmark/s04/data/room_state.json, people) and the S02 openings' settled people
(benchmark/s02/data/room_state.json, people).
Usage:
  .venv/bin/python tests/unit/resident/test_self_clip.py              # every record (16 processes, about 2 minutes)
  .venv/bin/python tests/unit/resident/test_self_clip.py KEY ...      # only these, e.g. s01/armchair household/child/desk_both
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
LIMIT = 0.002            # visible clipping
REACH = 0.04             # only |d| below this is counted
SHARED_W = 0.05          # a vertex with this much weight on a bone of the other part is in the fold zone
ADJACENT = {("torso", "head"), ("torso", "upperarm"), ("upperarm", "forearm"), ("forearm", "hand"), ("torso", "thigh"),
            ("thigh", "shin"), ("shin", "foot")}
TORSO = ("spine", "pelvis", "root", "breast", "clavicle", "shoulder", "chest")


def part_of(bone):
    side = bone[-2:] if bone.endswith((".L", ".R")) else ""
    b = bone.lower()
    if "finger" in b:
        return f"finger{b.split('finger')[1][0]}{side}"
    for key, name in (("metacarpal", "hand"), ("wrist", "hand"), ("hand", "hand"), ("palm", "hand"), ("lowerarm", "forearm"),
                      ("upperarm", "upperarm"), ("upperleg", "thigh"), ("lowerleg", "shin"), ("foot", "foot"), ("toe", "foot")):
        if key in b:
            return name + side
    return "torso" if any(k in b for k in TORSO) else "head"


def adjacent(a, b):
    if a == b:
        return True
    (pa, sa), (pb, sb) = (a[:-2], a[-2:]) if a[-2:] in (".L", ".R") else (a, ""), (b[:-2], b[-2:]) if b[-2:] in (".L", ".R") else (b, "")
    for x, y, s1, s2 in ((pa, pb, sa, sb), (pb, pa, sb, sa)):
        if (x, y) in ADJACENT and (x == "torso" or s1 == s2):
            return True
        if x == "hand" and y.startswith("finger") and s1 == s2:
            return True
    return False


def vertex_normals(V, F):
    import numpy as np
    N = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(N, F[:, k], fn)
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)


class Surface:
    """Signed distance (sign by the interpolated vertex normal) to a triangle set; on_boundary marks closest points on open edges."""

    def __init__(self, V, F, N, k=16):
        import numpy as np
        from scipy.spatial import cKDTree
        self.V, self.F, self.N, self.k = V, F, N, min(k, len(F))
        self.tree = cKDTree(V[F].mean(1))
        E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1)
        key = E[:, 0].astype(np.int64) * (len(V) + 1) + E[:, 1]
        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
        self.bnd = (cnt[inv] == 1).reshape(3, -1).T          # per face: edge 01, 12, 20 used by this face only

    def query(self, P, reach):
        import numpy as np

        from roboaide.resident.garments import _closest_bary
        dd, cand = self.tree.query(P, self.k, distance_upper_bound=reach + 0.05)
        far = np.isinf(dd)
        cand = np.where(far, 0, cand)
        F = self.F[cand]
        A, B, C = self.V[F[..., 0]], self.V[F[..., 1]], self.V[F[..., 2]]
        bc = _closest_bary(P[:, None, :], A, B, C)
        Q = bc[..., :1] * A + bc[..., 1:2] * B + bc[..., 2:] * C
        dist = np.where(far, np.inf, np.linalg.norm(Q - P[:, None, :], axis=2))
        j = dist.argmin(1)
        r = np.arange(len(P))
        f, b, q, dm = cand[r, j], bc[r, j], Q[r, j], dist[r, j]
        Fn = self.F[f]
        n = b[:, :1] * self.N[Fn[:, 0]] + b[:, 1:2] * self.N[Fn[:, 1]] + b[:, 2:] * self.N[Fn[:, 2]]
        s = np.sign(((P - q) * n).sum(1))
        ob = self.bnd[f]
        eps = 1e-6
        self.on_boundary = (ob[:, 0] & (b[:, 2] < eps)) | (ob[:, 1] & (b[:, 0] < eps)) | (ob[:, 2] & (b[:, 1] < eps))
        return np.where(np.isfinite(dm), s * dm, np.inf), f


def skinned(h, V, W):
    """Linear blend skinning as MuJoCo skins the drawn meshes (bind pose = the rest bone heads, identity bind rotation)."""
    import numpy as np
    m, d = h.model, h.data
    out = np.zeros_like(V)
    for i in h.kept:
        w = W[:, i]
        sel = w > 1e-4
        if not sel.any():
            continue
        b = m.body(h.prefix + h.labels[i]).id
        out[sel] += w[sel, None] * ((V[sel] - h.heads[i]) @ d.xmat[b].reshape(3, 3).T + d.xpos[b])
    return out


def measure(h):
    """Self-clip and shoe depths of built, posed person h. Returns dict(self_mm, self_n, pairs, shoe_mm, shoe_n)."""
    import mujoco
    import numpy as np
    mujoco.mj_kinematics(h.model, h.data)
    kept = np.asarray(h.kept)
    bone_part = {i: part_of(h.labels[i]) for i in h.kept}
    layers = [p for p in h.parts if p["look"].get("kind") in ("skin", "cloth")]
    Vs, Fs, cols, W5, names, offs = [], [], [], [], [], [0]
    for p in layers:
        used = np.unique(p["F"])
        remap = -np.ones(len(p["V"]), int)
        remap[used] = np.arange(len(used))
        W = p["W"][used]
        Vs.append(skinned(h, p["V"][used], W))
        Fs.append(remap[p["F"]] + offs[-1])
        cols.append(W[:, kept].argmax(1))                        # column (in kept) of the bone with the largest weight
        W5.append(W[:, kept] >= SHARED_W)
        names += [p["name"]] * len(used)
        offs.append(offs[-1] + len(used))
    V, F, domcol = np.concatenate(Vs), np.concatenate(Fs), np.concatenate(cols)
    part = np.array([bone_part[int(kept[c])] for c in domcol])
    shared = np.concatenate(W5)                                  # (n, kept): weight >= 0.05 on that bone
    names = np.array(names)
    N = vertex_normals(V, F)
    fpart = part[F[:, 0]]
    part_bones = {pn: np.unique(domcol[part == pn]) for pn in np.unique(part)}   # the bones a part's vertices belong to
    hits = []
    for A in np.unique(part):
        tgt = np.array([not adjacent(A, B) for B in fpart])
        if not tgt.any():
            continue
        surf = Surface(V, F[tgt], N)
        ia = np.nonzero(part == A)[0]
        sd, f = surf.query(V[ia], REACH)
        Bp = fpart[tgt][f]
        ok = (sd < 0) & (sd > -REACH) & ~surf.on_boundary
        for i, s_, B in zip(ia[ok], sd[ok], Bp[ok]):
            if shared[i, part_bones[B]].any():
                continue
            hits.append((float(-s_), A, B, names[i][len(h.prefix):] if names[i].startswith(h.prefix) else names[i]))
    pairs = {}
    for dep, A, B, lay in hits:
        k = f"{A}~{B} ({lay})"
        pairs[k] = max(pairs.get(k, 0.0), dep)
    res = dict(self_mm=round(max((x[0] for x in hits), default=0.0) * 1e3, 1), self_n=sum(x[0] > LIMIT for x in hits),
               pairs=sorted(([k, round(v * 1e3, 1)] for k, v in pairs.items() if v > LIMIT), key=lambda r: -r[1])[:8])
    shoes = [p for p in layers if "shoe" in p["name"]]
    res["shoe_mm"], res["shoe_n"] = 0.0, 0
    if shoes:
        body = h.parts[0]
        Fb = _body_faces()
        Vb = skinned(h, body["V"], body["W"])
        S = Surface(Vb, Fb, vertex_normals(Vb, Fb))
        for p in shoes:
            used = np.unique(p["F"])
            sd, _ = S.query(skinned(h, p["V"][used], p["W"][used]), REACH)
            inside = (sd < 0) & (sd > -REACH)
            if inside.any():
                res["shoe_mm"] = max(res["shoe_mm"], round(float(-sd[inside].min()) * 1e3, 1))
            res["shoe_n"] += int((inside & (sd < -LIMIT)).sum())
    res["passed"] = res["self_mm"] <= LIMIT * 1e3 and res["shoe_mm"] <= LIMIT * 1e3
    return res


def _body_faces():
    """All faces of the body's own mesh (Anny's quads split; the faces hidden under clothes and shoes included)."""
    import numpy as np

    from roboaide.resident import body_model
    Q = body_model._anny().faces.numpy()
    F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
    return F[(F < 13380).all(1)]


# ---------------------------------------------------------------- records
def records():
    """[(key, source)] of every published opening per person."""
    from roboaide import paths
    from roboaide.resident import household_poses, resident_in_home
    out = [(f"household/{k}", "household") for k in sorted(household_poses.load_openings())]
    out += [(f"old_person/{k.split('/', 1)[1]}", "old_person") for k in sorted(resident_in_home.load_openings())]
    with open(paths.room_data("s01", "openings.json")) as f:
        out += [(f"s01/{k}", "s01") for k in json.load(f)]
    with open(paths.room_data("s04", "room_state.json")) as f:
        out += [(f"s04/{k}", "s04") for k in (json.load(f).get("people") or {}).get("openings", {})]
    with open(paths.room_data("s02", "room_state.json")) as f:
        out += [(f"s02/{k}", "s02") for k in (json.load(f).get("people") or {}).get("openings", {})]
    return out


def _set_joints(h, joints_deg):
    import numpy as np
    io, d = h.jio, h.data
    for bone, ax in joints_deg.items():
        d.qpos[io.qpos_idx(bone)] = np.radians([ax[n] for n in io.dof_names(bone)])


def posed(key):
    """The person of record key built alone in an empty scene and put into the record's joint angles."""
    from roboaide import paths
    from roboaide.physics.model import build
    src, rest = key.split("/", 1)
    floor = '<geom name="floor" type="plane" size="4 4 0.1"/>'
    if src == "household":
        from roboaide.resident import household, household_poses
        role, opening = rest.split("/")
        h = household.make_member(role, "ma_", opening=opening)
        rec = household_poses.load_openings()[rest]
    else:
        if src in ("old_person", "s02"):
            from roboaide.resident import resident_in_home
            h = resident_in_home.make_old_person("p_")
        else:
            from benchmark.s01 import room as s01room
            h = s01room.make_resident(rest if src == "s01" else "wheelchair")
        if src == "old_person":
            from roboaide.resident import resident_in_home
            rec = resident_in_home.load_openings()[f"old_person/{rest}"]
        elif src == "s01":
            with open(paths.room_data("s01", "openings.json")) as f:
                rec = json.load(f)[rest]
        elif src == "s04":
            with open(paths.room_data("s04", "room_state.json")) as f:
                rec = json.load(f)["people"]["openings"][rest]
        else:
            with open(paths.room_data("s02", "room_state.json")) as f:
                rec = dict(qpos=json.load(f)["people"]["openings"][rest]["person"])
    build(dict(assets="", world=floor), [h])
    if "joints_deg" in rec:
        _set_joints(h, rec["joints_deg"])
    else:
        import numpy as np
        m = h.model
        for name, q in rec["qpos"].items():
            j = m.joint(name)
            if int(m.jnt_type[j.id]) == 0:          # the free root: where he is does not matter
                continue
            q = np.atleast_1d(np.asarray(q, float))
            h.data.qpos[m.jnt_qposadr[j.id]:m.jnt_qposadr[j.id] + len(q)] = q
    return h


def one(keys):
    for key in keys:
        try:
            r = dict(key=key, **measure(posed(key)))
        except Exception as e:                 # reported as a failure of that record
            r = dict(key=key, error=f"{type(e).__name__}: {e}")
        print("SC_RESULT " + json.dumps(r), flush=True)


def run(keys):
    env = dict(os.environ, PYTHONPATH=ROOT)
    env.setdefault("MUJOCO_GL", "egl")
    p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--one", *keys], cwd=ROOT, env=env, capture_output=True, text=True)
    got = {}
    for line in p.stdout.splitlines():
        if line.startswith("SC_RESULT "):
            r = json.loads(line[len("SC_RESULT "):])
            got[r["key"]] = r
    return [got.get(k) or dict(key=k, error=(p.stderr or p.stdout)[-2000:]) for k in keys]


def main(keys, procs=16):
    sys.path.insert(0, ROOT)
    keys = keys or [k for k, _ in records()]
    chunks = [keys[i::procs] for i in range(min(procs, len(keys)))]
    with ThreadPoolExecutor(len(chunks)) as ex:
        res = sorted((r for rs in ex.map(run, chunks) for r in rs), key=lambda r: r["key"])
    print(f"{'record':44s} self mm  n>2mm  shoe mm  worst pairs")
    for r in res:
        if "error" in r:
            print(f"{r['key']:44s} error: {r['error'].splitlines()[-1] if r['error'] else ''}")
            continue
        print(f"{r['key']:44s} {r['self_mm']:7.1f} {r['self_n']:6d} {r['shoe_mm']:8.1f}  " + "; ".join(f"{k} {v}" for k, v in r["pairs"][:4]))
    print()
    for r in res:
        ok = "error" not in r and r["passed"]
        print(f"{'PASS' if ok else 'FAIL'}  {r['key']}: no visible self-clipping, no foot through a shoe  "
              + (f"[self {r['self_mm']} mm, shoe {r['shoe_mm']} mm]" if "error" not in r else "[could not be examined]"))
    return 0 if all("error" not in r and r["passed"] for r in res) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--one":
        sys.path.insert(0, ROOT)
        one(sys.argv[2:])
    else:
        sys.exit(main(sys.argv[1:]))
