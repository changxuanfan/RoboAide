"""The soft things of the S01 room at run time: the soft-body definitions (benchmark/s01/data/soft.json), which instances they
replace (plan), the pre-settled shapes (benchmark/s01/data/soft_shapes.npz), and the plain tier the room is built with.

Every soft thing in the room is in the plain tier; a built episode has no flex bodies (nflex == 0):
  - the mattress and the armchair seat / back cushions (their hard pads are removed from the furniture) are spring-column surfaces
    hung on the furniture sections (add_mount_proxies -> add_spring_mount), shaped by the unloaded pre-settled shape of the flex
    cushion (lying state for every state, MOUNT_SHAPE_STATE);
  - the wheelchair cushion and the pillow become spring columns when s01.Scene.put places them (after_put); the semi-recline pillow
    is a free body on the backrest surface (move_semi_pillow); the shaped quilt shell does not collide with the columns (quilt_excludes);
  - every other soft object is its rigid asset, untouched.
Run-time callers: benchmark/s01/room.py (Scene.put -> after_put, place_bed / furniture -> add_mount_proxies, move_semi_pillow,
quilt_excludes), roboaide/resident (small scenes through s01.place_bed / add_mount_proxies).

Data. soft.json has one entry per soft thing; its field `id` is the name the definition has
in the model and in the shapes, and is what definitions() returns as `_file`. soft_shapes.npz holds the shapes the room reads: the
unloaded lying-state shape of each furniture cushion, under "<thing>/<array>" ("mattress/verts_free"). The other pre-settled shapes
(the flex tier, the semi-recline state, joint settles) belong to the offline settling tools, which are not part of this tree:
SETTLED_DIR is None here and is set by those tools, which also write both kinds.

The flex ("fine") tier, the offline pre-settling that produces the published shapes, the measurements, the soft contact hook and
the command line live in those offline tools, which import this module; this module never imports them.
Volume soft goods use the edge strain equality for their elasticity (instance_spec / strain_tau, time constants in the
volume_strain field of their soft.json entries).
"""
import copy
import hashlib
import json
import os
import re
import sys

import numpy as np

from roboaide.paths import ROOT

DATA_DIR = os.path.join(ROOT, "benchmark", "s01", "data")


SOFT_FILE = os.path.join(DATA_DIR, "soft.json")              # every soft-thing definition, one top-level key per thing


SHAPES_FILE = os.path.join(DATA_DIR, "soft_shapes.npz")      # the pre-settled shapes the room reads ("<thing>/<array>")


SETTLED_DIR = None                  # offline tools: directory of the other pre-settled shapes (<state>/<instance>.npz)


STANDING_BAG_M = 0.10                                                # a bag whose bounding box is taller than this counts as standing (kept rigid as a container)


# ------------------------------------------------------------------------------------------------ definitions
_ENTRIES = {}


def _entries():
    """soft.json as soft_surface.load_all returns it ({key: entry} in file order, contact defaults filled in), read once per file
    version; callers get a deep copy."""
    from roboaide.physics import soft_surface as soft
    k = (SOFT_FILE, os.stat(SOFT_FILE).st_mtime_ns)
    if k not in _ENTRIES:
        _ENTRIES.clear()
        _ENTRIES[k] = {n: _contact_class(e) for n, e in soft.load_all(SOFT_FILE).items()}
    return copy.deepcopy(_ENTRIES[k])


def _contact_class(entry):
    """An entry whose contact names a contact_class takes solref, solimp and solmix from the shared table materials.CONTACT:
    the values written in soft.json are copies for the reader, the table wins."""
    from roboaide.physics.materials import CONTACT
    c = entry.get("contact") or {}
    if c.get("contact_class"):
        row = CONTACT[c["contact_class"]]
        c.update(solref=row["solref"], solimp=row["solimp"], solmix=row["solmix"])
    return entry


def _definition(entry):
    """An entry of soft.json as the room uses it: without the two data fields id and volume_strain, with _file = id."""
    i = entry.pop("id")
    entry.pop("volume_strain", None)
    entry["_file"] = i
    return entry


def definitions():
    """Every soft-thing definition, in file order: the definition (contact defaults filled in) with _file = its id."""
    return [_definition(e) for e in _entries().values()]


def definition(name):
    """One definition as definitions() gives it, by its key in soft.json ("mattress") or its id ("mattress")."""
    for k, e in _entries().items():
        if name in (k, e["id"]):
            return _definition(e)
    raise KeyError(f"[s01_soft] no soft definition {name!r} in {SOFT_FILE}")


def thing_key(file_id):
    """The soft.json key of the definition with this id ("mattress" -> "mattress")."""
    return next(k for k, e in _entries().items() if e["id"] == file_id)


def _item(spec, instance, asset):
    """This instance's own mass and size (looked up in items by asset or instance name; otherwise the definition's representative values)."""
    for it in spec.get("items") or []:
        if it.get("asset") in (asset, instance):
            return it
    return {}


def _strain_table():
    """{definition id: its volume_strain calibration row} (the volume soft goods)."""
    return {e["id"]: e["volume_strain"] for e in _entries().values() if "volume_strain" in e}


ROOM_GRID = {}               # whole-room grid spacing {definition id: grid_m}, e.g. a coarser quilt grid saves time on the bed island


ROOM_CONTACT = {}            # contact fields added in the whole room {definition id: {margin: ...}}


def instance_spec(spec, instance, asset):
    """The definition + this instance's mass and size + the representation of volume soft goods + the whole-room grid and contact
    adjustments (ROOM_GRID / ROOM_CONTACT). Returns a new dict."""
    s = copy.deepcopy(spec)
    it = _item(spec, instance, asset)
    for k in ("mass_kg", "size_m"):
        if k in it:
            s[k] = it[k]
    f = spec.get("_file") or spec.get("name")
    if f in ROOM_GRID:
        s["grid_m"] = float(ROOM_GRID[f])
    if f in ROOM_CONTACT:
        s["contact"] = dict(s["contact"], **ROOM_CONTACT[f])
    if s["kind"] == "volume":
        tau = strain_tau(spec, s)
        if tau:
            row = _strain_table().get(spec.get("_file") or spec.get("name")) or {}
            dr = float((spec.get("strain") or {}).get("dampratio") or row.get("dampratio") or 1.0)
            s["strain"] = dict(spec.get("strain") or {}, tau=tau / dr, dampratio=dr)       # solref time constant: the same stiffness at damping ratio dr
            s["_strain_tau"] = tau / dr
            s["_strain_dr"] = dr
    return s


def strain_tau(spec, s=None):
    """Time constant of the strain equality of a volume soft good: strain.tau of the definition when present, otherwise the
    calibration table. When this instance's size or mass differs from the calibration it is scaled by tau ~ L*sqrt(rho/E) (the
    strain equality's stiffness scales with the node mass), with L the cube root of the volume."""
    s = s or spec
    row = dict(_strain_table().get(spec.get("_file") or spec.get("name")) or {})
    st = spec.get("strain") or {}
    # strain.tau in the definition is the solref time constant (already divided by the damping ratio)
    base = (float(st["tau"]) * float(st.get("dampratio", 1.0))) if st.get("tau") else row.get("tau")
    if not base:
        return None
    cal = st.get("calibrated_against") or row.get("calibrated_against") or {}
    now = dict(young=float((spec.get("elasticity") or {}).get("young", 0)), cellcount=spec.get("cellcount"))
    if cal and cal.get("cellcount") != now["cellcount"]:
        print(f"[s01_soft] {spec.get('_file') or spec.get('name')}: the definition's cellcount differs from the calibration; the strain time constant needs recalibrating (volume_strain in soft.json)", file=sys.stderr)
    e_scale = (float(cal["young"]) / now["young"]) ** 0.5 if cal.get("young") and now["young"] > 0 else 1.0   # stiffness ~ E ~ 1/tau^2
    size0, size1 = [float(v) for v in cal.get("size_m", spec["size_m"])], [float(v) for v in s["size_m"]]
    v0, v1 = float(np.prod(size0)), float(np.prod(size1))
    rho0, rho1 = float(cal.get("mass_kg", spec["mass_kg"])) / v0, float(s["mass_kg"]) / v1
    return float(base) * e_scale * (v1 / v0) ** (1 / 3) * (rho1 / rho0) ** 0.5


def grid_count(s):
    """Point counts of the flexcomp grid (the same computation as soft.flex_xml)."""
    size, g = [float(v) for v in s["size_m"]], float(s["grid_m"])
    if s["kind"] == "cloth":
        return (int(round(size[0] / g)) + 1, int(round(size[1] / g)) + 1, 1)
    if s["kind"] == "volume":
        return tuple(max(int(round(v / g)) + 1, 2) for v in size)
    return (int(round(size[0] / g)) + 1, 1, 1)


# ------------------------------------------------------------------------------------------------ finding instances, choosing the placement
PENDING = {
    "mount": "a mattress on the bed frame: it replaces collision pieces of the bed boards in bed and must be pinned to or follow the board sections (interface _mount)",
    "subpart": "it replaces parts of a fixed asset (curtain fabric, power cord): these bodies must be taken out of the asset and pinned to the rail or plug (interface _subpart)",
}


def plan(scene, which=None):
    """Returns (targets, misses).
    targets: [dict(instance, asset, file, place, spec)]; misses: [dict(file, entry, reason)] (entries that match no instance or are
    not replaced by rule). which: None = all; otherwise a list of instance names or definition ids (prefix match)."""
    specs = definitions()
    info = scene["info"]
    by_asset = {}
    for k, v in info.items():
        by_asset.setdefault(v["asset"], []).append(k)
    targets, misses, taken = [], [], set()
    for spec in specs:
        if spec.get("mount"):                         # cushions mounted on furniture (mattress, armchair seat and back): they replace collision pieces of the furniture asset
            mt = spec["mount"]
            pieces = sorted({p for e in spec.get("replaces") or [] for p in re.findall(r"([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*_c\d+(?:_\d+)?)", e)})
            insts = by_asset.get(mt["asset"], [])
            if not insts:
                misses.append(dict(file=spec["_file"], entry=mt["asset"], reason="the scene has no such furniture"))
            for inst in insts:
                if which and not any(inst == w or spec["_file"].startswith(w) for w in which):
                    continue
                key = f"{inst}__{spec['_file']}"
                targets.append(dict(instance=inst, key=key, asset=mt["asset"], file=spec["_file"], place="mount", spec=instance_spec(spec, inst, mt["asset"]),
                                    extent=[float(v) for v in spec["size_m"]], remove_geoms=[f"{inst}_{p}" for p in pieces]))
            continue
        for entry in spec.get("replaces") or []:
            if " (" in entry:                               # "name (when it appears)": not in the opening scene
                misses.append(dict(file=spec["_file"], entry=entry, reason="not in the opening scene: it only appears during a task (%s); the task code adds it with flex_xml when it is created" % entry[entry.index(" (") + 2:].rstrip(")")))
                continue
            if "/" in entry or " " in entry:
                misses.append(dict(file=spec["_file"], entry=entry, reason=PENDING["mount" if spec.get("mount") else "subpart"]))
                continue
            hits = [entry] if entry in info else by_asset.get(entry, [])
            if not hits:
                misses.append(dict(file=spec["_file"], entry=entry, reason="the scene has no instance of this name and no instance of this asset (not placed in this state, or the name does not match)"))
                continue
            for inst in hits:
                if inst in taken:
                    continue
                if which and not any(inst == w or spec["_file"].startswith(w) for w in which):
                    continue
                asset = info[inst]["asset"]
                a = scene["used"].get(inst)
                lo, hi = (np.array(a.bounds[0]), np.array(a.bounds[1])) if a is not None else (np.zeros(3), np.zeros(3))
                ext = hi - lo
                if inst.startswith("alt") and asset.startswith("quilt_"):
                    misses.append(dict(file=spec["_file"], entry=entry, instance=inst, reason="the quilt of another state: only for switching the rendered look, does not collide, not replaced"))
                    continue
                place = _place(spec, inst, asset, ext)
                if place in ("container", "mount"):
                    misses.append(dict(file=spec["_file"], entry=entry, instance=inst,
                                       reason=("a standing bag holding things (bounding box %.2f m tall): a rigid thin-walled container per the yaml container" % ext[2]) if place == "container" else PENDING["mount"]))
                    continue
                if place == "rope":
                    misses.append(dict(file=spec["_file"], entry=entry, instance=inst, reason=PENDING["subpart"]))
                    continue
                taken.add(inst)
                sp = instance_spec(spec, inst, asset)
                if place == "stack":
                    sp = stack_spec(sp, ext)
                targets.append(dict(instance=inst, asset=asset, file=spec["_file"], place=place, spec=sp, extent=ext.tolist()))
    return targets, misses


STACK_TEMPLATE = "folded_shirt"          # folded or crumpled cloth: a volume soft good shaped as a stack, with the material parameters of this one (folded clothes)


def stack_spec(cloth, ext):
    """Folded or crumpled cloth (defined as one sheet) becomes a volume soft good shaped as a stack: size from the bounding box of
    the original rigid body, mass of this item, material parameters of the folded clothes, contact parameters and air drag from the
    cloth definition. Self-collision between layers is too slow to compute (a towel folded in 4 layers takes 2.2 s per step), so
    layered cloth is not used."""
    t = definition(STACK_TEMPLATE)
    out = copy.deepcopy(t)
    out.update(name=cloth["name"], mass_kg=float(cloth["mass_kg"]), size_m=[float(max(e, 0.01)) for e in ext], contact=copy.deepcopy(cloth["contact"]),
               _cloth_file=cloth.get("_file"), _stack_of=STACK_TEMPLATE)
    out["grid_m"] = max(float(max(ext)) / 2, 0.02)
    if cloth.get("air_damping_Ns_m"):
        out["air_damping_Ns_m"] = cloth["air_damping_Ns_m"]
    out.pop("_strain_tau", None)
    return instance_spec(dict(out, _file=STACK_TEMPLATE), None, None)


def _place(spec, inst, asset, ext):
    if spec.get("container") and ext[2] > STANDING_BAG_M:
        return "container"
    if spec.get("mount"):
        return "mount"
    if spec.get("hang"):
        return "hang"
    if spec["kind"] == "rope":
        return "rope"
    if spec["kind"] == "volume":
        return "pillow" if asset in ("pillow", "pillow_dented") else "volume"
    if asset.startswith("quilt_"):
        return "quilt"
    if asset.startswith("hung_"):
        return "hanger"
    if asset.startswith("towel_hung"):
        return "bar"
    it = _item(spec, inst, asset)
    size = [float(v) for v in it.get("size_m", spec["size_m"])]
    if "belt" in asset:
        # A rolled belt: 2D flex bending is computed against a flat rest shape, so a belt rolled into a spiral (whether the rest shape
        # is flat or rolled) vibrates at high frequency (3-4 m/s measured); it is placed as a stacked volume soft good. A 1D elastic
        # rod with a square section would be the proper model (the engine supports a curved rest shape for those).
        return "stack"
    foot = max(ext[0] * ext[1], 1e-4)
    if size[0] * size[1] > 1.6 * foot:
        return "stack"
    return "flat"


def K(t):
    """The key of a soft item: usually the instance name; a cushion mounted on furniture is "<furniture instance>__<definition>" (one
    piece of furniture can carry two: the armchair's seat and back cushions)."""
    return t.get("key", t["instance"])


def published(state, t, group=None):
    """True when this item's pre-settled shape is one the room reads, i.e. lives in SHAPES_FILE: a furniture cushion settled
    alone in the MOUNT_SHAPE_STATE state. Every other shape is a file of the offline tools (settled_file)."""
    return state == MOUNT_SHAPE_STATE and not (group and len(group) > 1) and t["place"] == "mount"


def published_shape(thing):
    """The arrays stored in SHAPES_FILE for this thing ({array name: array}, in stored order), or None."""
    if not os.path.exists(SHAPES_FILE):
        return None
    z = np.load(SHAPES_FILE, allow_pickle=False)
    pre = thing + "/"
    out = {k[len(pre):]: z[k] for k in z.files if k.startswith(pre)}
    return out or None


def settled_file(state, inst, group=None):
    """Shape file of the offline tools (SETTLED_DIR must be set; the published shapes are in SHAPES_FILE, see published()).
    group=None: settled with this item alone as a soft body among the original rigid bodies (settle);
    group=[keys of several items]: these items soft at the same time, touching each other, settled jointly in order
    (settle_group), stored under <state>/group_<key+...>/."""
    if SETTLED_DIR is None:
        raise RuntimeError("[s01_soft] SETTLED_DIR is not set: these shapes are provided by the offline settling tools")
    if group and len(group) > 1:
        return os.path.join(SETTLED_DIR, state, "group_" + "+".join(sorted(group)), f"{inst}.npz")
    return os.path.join(SETTLED_DIR, state, f"{inst}.npz")


def shape_arrays(state, t, group=None):
    """The stored arrays of this item's pre-settled shape ({name: array}), unchecked, or None when there is none: from
    SHAPES_FILE for a published shape, otherwise from the offline tools' file (none at run time, where SETTLED_DIR is None)."""
    if published(state, t, group):
        return published_shape(thing_key(t["file"]))
    if SETTLED_DIR is None:
        return None
    p = settled_file(state, K(t), group)
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=False)
    return {k: z[k] for k in z.files}


def spec_hash(s):
    keys = ("kind", "size_m", "grid_m", "radius_m", "dof", "cellcount", "mass_kg")
    return hashlib.sha1(json.dumps({k: s.get(k) for k in keys}, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _ctx(group):
    return "+".join(sorted(group)) if group and len(group) > 1 else "solo"


def _frame_from_file(state, t, group=None, quiet=False):
    """Read this item's settled file; return its contents when it matches (grid, mass and placement of the definition unchanged, and
    the same group as when it was settled), otherwise None."""
    z = shape_arrays(state, t, group)
    if z is None:
        return None
    why = None
    if str(z["hash"]) != spec_hash(t["spec"]) or str(z["deffile"]) != t["file"] or str(z["place"]) != t["place"]:
        why = "the definition or placement changed"
    elif ("ctx" not in z) or str(z["ctx"]) != _ctx(group):
        why = f"settled with group {str(z['ctx']) if 'ctx' in z else 'old format (sequential settling of proxies)'}, now {_ctx(group)}"
    if why:
        if not quiet:
            print(f"[s01_soft] {K(t)}: settled file out of date ({why}); run settle-tiers {state} --tiers ... again", file=sys.stderr)
        return None
    return z


def settled_vertices(t):
    """All vertices of the settled cloth (pinned points included) or the nodes of a volume soft good, in world coordinates, in grid
    order."""
    s, z = t["spec"], t["_settled"]
    P = np.asarray(z["pos"])
    if s["kind"] != "cloth":
        return P
    nx, ny, _ = grid_count(s)
    pins = sorted(int(p) for p in np.atleast_1d(z["pins"]) if p >= 0)
    if len(P) == nx * ny:
        return P
    g = float(s["grid_m"])
    R = _quat2mat(z["quat"])
    ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    local = np.stack([(ix.ravel() - (nx - 1) / 2) * g, (iy.ravel() - (ny - 1) / 2) * g, 0 * ix.ravel()], 1)
    full = np.asarray(z["anchor"]) + local @ R.T
    free = [i for i in range(nx * ny) if i not in set(pins)]
    full[free] = P
    return full


def _patches(t, block=1):
    """The settled cloth shape cut into small convex pieces: one per block x block grid cells, the cells' vertices offset by +-radius
    along the normal (MuJoCo collides meshes as convex hulls, so each piece is one convex piece)."""
    s = t["spec"]
    V = settled_vertices(t)
    nx, ny, _ = grid_count(s)
    r = max(float(s.get("radius_m", 0.003)), 0.0015)
    V = V.reshape(nx, ny, 3)
    out = []
    for i in range(0, nx - 1, block):
        for j in range(0, ny - 1, block):
            Q = V[i:min(i + block, nx - 1) + 1, j:min(j + block, ny - 1) + 1].reshape(-1, 3)
            c = Q.mean(0)
            u, sv, vt = np.linalg.svd(Q - c)
            n = vt[2] if len(Q) >= 3 else np.array([0, 0, 1.0])
            out.append(np.concatenate([Q + n * r, Q - n * r]))
    return out


PROXY_MAX_PIECES = 120        # at most this many convex hulls per volume soft-good proxy (mattress 41x19x4 vertices: one piece per 3x3 cells, 84 pieces)


MOUNT_PIECE_M = 0.15          # minimum width of each piece of a mounted furniture cushion proxy: the sink of the seating rule depends on the number of
                              # contacts (acceleration-based contact softness, shared between contacts)


def _volume_hulls(s, z, piece_m=None):
    """The settled vertex grid of a volume soft good cut into convex pieces: whole along the thinnest axis, k x k cells per piece
    along the other two (k the smallest value that keeps the count <= PROXY_MAX_PIECES).
    Returns the list of vertex indices of each piece; None when the settled file has no vertex grid.
    Convex hulls rather than oriented bounding boxes: a box takes the highest point of its patch, which fills in the head hollow
    in the pillow and the body imprint in the mattress, so the head and spine capsules end up 50-66 mm inside the proxy (and the
    lying body blows up); a hull's top follows the plane through the vertices and only fills in the bit under the chord."""
    if "verts" not in z:
        return None
    n = grid_count(s)
    V = np.asarray(z["verts"])
    if len(V) != int(np.prod(n)):
        return None
    I = np.arange(len(V)).reshape(*n)
    thin = int(np.argmin([float(v) for v in s["size_m"]]))
    a, b = [i for i in range(3) if i != thin]
    I = np.moveaxis(I, (a, b, thin), (0, 1, 2))
    na, nb = I.shape[0], I.shape[1]
    k = max(1, int(round(piece_m / float(s["grid_m"])))) if piece_m else 1
    while -(-(na - 1) // k) * -(-(nb - 1) // k) > PROXY_MAX_PIECES:
        k += 1
    return [I[i:min(i + k, na - 1) + 1, j:min(j + k, nb - 1) + 1].ravel() for i in range(0, max(na - 1, 1), k) for j in range(0, max(nb - 1, 1), k)]


def _inflate(Q, r):
    """Inflate a convex piece's vertices by r along the piece's own principal axes (flex vertices have collision radius r; the proxy
    surface must be where the flex touches other things)."""
    c = Q.mean(0)
    _, _, vt = np.linalg.svd(Q - c)
    L = (Q - c) @ vt.T
    L += np.sign(L) * r
    return c + L @ vt


def proxy_pieces(t, piece_m=None):
    """The proxy's convex pieces: [("mesh", vertices (n,3) world) | ("box", centre, 3x3 orientation, half sizes)]. Cloth: one thin
    box per cell of the settled surface (following the surface, 2 x radius thick); volume soft goods: convex hulls of the vertex
    grid (_volume_hulls), falling back to oriented bounding boxes fitted to the control nodes for an old settled file without a
    vertex grid."""
    s = t["spec"]
    r = max(float(s.get("radius_m", 0.003)), 0.0015)
    out = []
    if s["kind"] == "volume":
        hulls = _volume_hulls(s, t["_settled"], piece_m)
        if hulls:
            V = np.asarray(t["_settled"]["verts"])
            for ix in hulls:
                Q = _inflate(V[ix], r)
                ext = np.ptp((Q - Q.mean(0)) @ np.linalg.svd(Q - Q.mean(0))[2].T, axis=0)
                if ext.min() > 0.003:
                    out.append(("mesh", Q))
                else:                                     # a hull too flat to have a volume becomes a box
                    c0 = Q.mean(0)
                    R = np.linalg.svd(Q - c0)[2].T
                    if np.linalg.det(R) < 0:
                        R[:, 2] *= -1
                    L = (Q - c0) @ R
                    lo, hi = L.min(0), L.max(0)
                    out.append(("box", c0 + R @ ((lo + hi) / 2), R, np.maximum((hi - lo) / 2, 0.0015)))
            return out
        P = np.asarray(t["_settled"]["pos"])          # old settled file without a vertex grid: one oriented bounding box for the whole item
        c0 = P.mean(0)
        R = np.linalg.svd(P - c0)[2].T
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
        L = (P - c0) @ R
        lo, hi = L.min(0), L.max(0)
        return [("box", c0 + R @ ((lo + hi) / 2), R, np.maximum((hi - lo) / 2, 0.002))]
    for Q in _patches(t):
        c0 = Q.mean(0)
        u, sv, vt = np.linalg.svd(Q - c0)
        R = vt.T
        if np.linalg.det(R) < 0:
            R[:, 2] *= -1
        L = (Q - c0) @ R
        lo, hi = L.min(0), L.max(0)
        out.append(("box", c0 + R @ ((lo + hi) / 2), R, np.maximum((hi - lo) / 2, 0.001)))
    return out


def _attach_targets(t, z):
    """The bodies the proxy hangs on: [(body name, world position of that body when settled (3,), world orientation 3x3, point
    used to assign convex pieces by nearness (3,))]. A cushion mounted on furniture (mattress, armchair cushions) has one per
    section (the centre of that section's removed collision piece); an item that was a fixed child of another body (the pillow on
    the backrest in the semi-reclined state) has one. Returns [] when the settled file lacks this information (old file); the
    proxy is then fixed to the world."""
    if z is None or "attach_names" not in z:
        return []
    names = [str(x) for x in np.atleast_1d(z["attach_names"])]
    P = np.asarray(z["attach_pose"]).reshape(-1, 12)
    pts = np.asarray(z["attach_pts"]).reshape(-1, 3)
    box = np.asarray(z["attach_box"]).reshape(-1, 15) if "attach_box" in z else None
    return [(n, P[i, :3], P[i, 3:].reshape(3, 3), pts[i], None if box is None else box[i]) for i, n in enumerate(names) if n]


def _dist_to(tg, p):
    """Distance from a point to this section (the oriented bounding box of the removed collision piece; its centre when there is no box)."""
    if tg[4] is None:
        return float(np.linalg.norm(p - tg[3]))
    b = tg[4]
    L = b[3:12].reshape(3, 3).T @ (p - b[:3])
    return float(np.linalg.norm(np.maximum(np.abs(L) - b[12:15], 0.0)))


def _insert_into_bodies(world, inserts):
    """Insert geoms into existing bodies of the XML (right after the opening tag <body name="..." ...>)."""
    for name, g in inserts.items():
        i = world.find(f'<body name="{name}"')
        if i < 0:
            raise KeyError(f"[s01_soft] the scene has no body {name} to hang the proxy on")
        j = world.index(">", i) + 1
        world = world[:j] + g + world[j:]
    return world


# Shape of the mounted cushion pieces: every state uses the unloaded settled shape with all sections flat (verts_free of the
# lying-state settled file), not the state's own. The semi-recline shape is settled bent with the backrest raised; with the bed
# flat, the pieces near the hinge come 31.8 mm off the boards. The flat shape hung on the sections neither penetrates nor separates
# (<= 2 mm) over backrest 0-70°, knee 35° and the full lift travel. Tasks move the bed, so the flat shape is always used. The
# armchair does not change with the state and uses the lying-state shape too.
MOUNT_SHAPE_STATE = "lying"


# Set only by the pre-settle commands (the items listed to settle / settle-group; all of them for settle-all / settle-tiers).
# When a cushion definition changes, the settled files of the armchair seat and back cushions go out of date at once, and the
# room cannot be built (mounted proxies need a valid settled file), so nothing could be settled. While pre-settling, out-of-date
# files may serve as the room proxies of the other items (this is printed); the item being settled has no proxy of its own in its
# small scene, and the supports in the small scene accept only valid files, so the result does not depend on out-of-date files.
# When both changed, one command settles both (settle <state> instance1 instance2) from the bottom up: the first lacks one
# out-of-date support around it, the second uses the freshly settled shape.
PROXY_STALE_OK = ()                 # instance keys allowed ("*" = all); set only by the pre-settle commands


def mount_proxy_file(state, t):
    """Which single-item settled file the mounted pieces of this furniture cushion use: the MOUNT_SHAPE_STATE (flat) one first,
    otherwise this state's own. Returns (contents, state used) or (None, None). When the item is in PROXY_STALE_OK (set only by the
    pre-settle commands, for the items being settled again), an old file that does not match is used too."""
    for st in (MOUNT_SHAPE_STATE, state):
        if st:
            z = _frame_from_file(st, t, None, quiet=True)
            if z is not None:
                return z, st
    if "*" in PROXY_STALE_OK or K(t) in PROXY_STALE_OK or t["instance"] in PROXY_STALE_OK:
        for st in (MOUNT_SHAPE_STATE, state):
            z = shape_arrays(st, t) if st else None
            if z is not None:
                print(f"[s01_soft] {K(t)}: settled file out of date; used as the room proxy while pre-settling (this item must be settled again)", file=sys.stderr)
                return z, st
    return None, None


def add_mount_proxies(S, state, files=None):
    """The plain tier of the furniture cushions (mattress, armchair seat and back): spring-column surfaces (add_spring_mount) inserted
    straight into an s01.Scene (the room and the resident's small scene both come here). files: only these definitions (None =
    every cushion the furniture in the scene can carry). The shape and the split into sections come from the unloaded pre-settled shape
    (mount_proxy_file); a cushion without a usable settled file, or whose definition has no spring section, is an error (no mattress otherwise).
    Returns [proxy description] and records them in S.soft_proxies and S.soft_mounts ({furniture instance__definition: "proxy"})."""
    targets, _ = plan(dict(info=S.info, used=S.used))
    out = []
    sdefs = spring_defs()
    for t in targets:
        if t["place"] != "mount" or (files is not None and t["file"] not in files):
            continue
        z, st = mount_proxy_file(state, t)
        r = add_spring_mount(S, t, z, sdefs[t["file"]]) if (z is not None and t["file"] in sdefs) else None
        if r is None:
            raise RuntimeError(f"[s01_soft] {K(t)}: no usable pre-settled file with mount data for {state} (or no spring section in {t['file']}.yaml), "
                               f"the cushion cannot be mounted. Settle it first: settle {state} {K(t)} (offline settling tools)")
        r["settled_state"] = st
        out.append(r)
    S.soft_proxies = list(getattr(S, "soft_proxies", None) or []) + out
    S.soft_mounts = dict(getattr(S, "soft_mounts", None) or {}, **{r["instance"]: "proxy" for r in out})
    return out


# ------------------------------------------------------------------------------------------------ spring-column soft surfaces
# The mattress, the armchair seat and back cushions (where the hung pads were), the wheelchair cushion and the pillow are spring-column
# surfaces (roboaide/assets/soft_surface.column_surface): every column is a child body of the body that carries it, on a slide joint
# with a real spring (N/m, independent of the mass pressing on it). Parameters are in the spring section of each definition
# (benchmark/s01/data/soft.json: mattress etc.; the wheelchair cushion and the pillow in the mattress entry's spring_extra). spring is not
# part of spec_hash and does not invalidate the pre-settled files.
_SPRING_DEFS = {}


def spring_defs():
    """{definition id: spring parameters}, including the items in spring_extra that have no flex definition (wheelchair_cushion,
    pillow). Cached."""
    if "" not in _SPRING_DEFS:
        _SPRING_DEFS[""] = _spring_defs()
    return copy.deepcopy(_SPRING_DEFS[""])


def _spring_defs():
    out = {}
    for d in _entries().values():
        if d.get("spring"):
            out[d["id"]] = dict(d["spring"])
        for k, v in (d.get("spring_extra") or {}).items():
            out[k] = dict(v)
    return out


def _surface_frame(V, normal, xdir):
    """Surface frame of a set of points (world): z = normal (normalised), x = xdir without its z component, y = z x x. Returns
    (R 3x3 with columns x y z, local coordinates (n,3))."""
    z = np.asarray(normal, float)
    z = z / np.linalg.norm(z)
    x = np.asarray(xdir, float) - z * float(np.dot(xdir, z))
    x = x / np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], 1)
    return R, np.asarray(V) @ R


def spring_mount_xml(t, key, sp, scene_bodies=()):
    """Spring-column version of the mounted cushions (mattress, armchair seat and back): shape and sections from the same settled
    file as the mounted pieces (the unloaded shape). Each convex piece goes to the nearest section; each section takes a surface
    frame in its world orientation when settled: normal sp["normal"] (world), length direction sp["xdir"] (world); the section's
    surface extent is the extent of its pieces' vertices, the top surface the median of the ring of top vertices, and the columns
    reach down to the bottom. Sections are sorted along the length; the boundary between neighbours is the middle of their extents
    (the pieces overlap a little at the folds).
    Returns (asset, inserts, info, excludes). scene_bodies: bodies excluded from collision with every column (all bodies of the
    furniture itself)."""
    from roboaide.physics import soft_surface as SS
    z = dict(t["_settled"])
    if "verts_free" in z:
        z["verts"] = z["verts_free"]
    targets = _attach_targets(t, z)
    if not targets:
        return None
    pieces = proxy_pieces(dict(t, _settled=z), MOUNT_PIECE_M)
    per = {}
    for p in pieces:
        Q = np.asarray(p[1]) if p[0] == "mesh" else None
        if Q is None:
            _, cc, R, h = p
            Q = np.asarray(cc) + (np.array([[i, j, l] for i in (-1, 1) for j in (-1, 1) for l in (-1, 1)]) * h) @ R.T
        ctr = Q.mean(0)
        k = int(np.argmin([_dist_to(tg, ctr) for tg in targets]))
        k = next(i for i, tg in enumerate(targets) if tg[0] == targets[k][0])      # sections on the same body (the bed seat board has two removed collision pieces) merge into one
        per.setdefault(k, []).append(Q)
    normal = np.asarray(sp.get("normal", [0, 0, 1]), float)
    xdir = np.asarray(sp.get("xdir", [1, 0, 0]), float)
    segs = []
    for k, Qs in per.items():
        V = np.concatenate(Qs)
        Rs, L = _surface_frame(V, normal, xdir)
        top = L[:, 2].max()
        ztop = float(np.median(L[L[:, 2] > top - float(sp.get("top_band_m", 0.006)), 2]))
        segs.append(dict(k=k, L=L, Rs=Rs, ztop=ztop, zbot=float(L[:, 2].min()), x=(float(L[:, 0].min()), float(L[:, 0].max())),
                         y=(float(L[:, 1].min()), float(L[:, 1].max()))))
    segs.sort(key=lambda s: s["x"][0])
    ylo = min(s["y"][0] for s in segs)
    yhi = max(s["y"][1] for s in segs)
    shrink = float(sp.get("edge_inset_m", 0.0))
    for a, b in zip(segs[:-1], segs[1:]):
        mid = 0.5 * (a["x"][1] + b["x"][0])
        a["x"], b["x"] = (a["x"][0], mid), (mid, b["x"][1])
    segs[0]["x"] = (segs[0]["x"][0] + shrink, segs[0]["x"][1])
    segs[-1]["x"] = (segs[-1]["x"][0], segs[-1]["x"][1] - shrink)
    ztop = float(np.median([s["ztop"] for s in segs])) + float(sp.get("top_offset_m", 0.0))
    seg_xml = []
    for s in segs:
        name, P0, R0 = targets[s["k"]][0], targets[s["k"]][1], targets[s["k"]][2]
        Rs = s["Rs"]
        origin_w = Rs @ np.array([0.0, 0.0, ztop])                    # origin of the surface frame (world): surface coordinates (0, 0, ztop)
        pos = R0.T @ (origin_w - P0)
        Rl = R0.T @ Rs                                                  # orientation of the surface frame in this section's body
        seg_xml.append(dict(body=name, pos=pos.tolist(), quat=_mat2quat(Rl).tolist(), x=s["x"], y=(ylo + shrink, yhi - shrink),
                            depth=float(ztop - s["zbot"]) - float(sp.get("bottom_gap_m", 0.002))))
    p = dict(sp)
    nx_fixed = p.pop("nx", None)
    if nx_fixed:
        for s, n in zip(seg_xml, nx_fixed):
            s["nx"] = int(n)
    kw = {k: float(p[k]) for k in ("k_area", "tau", "mass_area", "couple", "travel", "over_in", "over_seam", "chamfer", "edge_over", "solmix", "knee", "k2_ratio") if k in p}
    kw.update({k: p[k] for k in ("solref", "solimp", "condim", "gravcomp", "couple_across", "limit_solref", "limit_solimp", "shape", "priority") if k in p})
    if "friction" in p:
        kw["friction"] = tuple(float(v) for v in str(p["friction"]).split())
    if p.get("k_edge"):                                                # edge binding: stiffness of the outer ring of cells times this factor (mattress sides are firmer than the middle)
        ke = float(p["k_edge"])
        nys = int(p["ny"])
        nxs = [s.get("nx") or max(1, round((s["x"][1] - s["x"][0]) / float(p["pitch_x"]))) for s in seg_xml]
        er = int(p.get("edge_rows", 1))                               # how many columns on each side count as edge
        kw["k_scale"] = lambda si, i, j: ke if (j < er or j >= nys - er or (si == 0 and i == 0) or (si == len(seg_xml) - 1 and i == nxs[si] - 1)) else 1.0
    out = SS.column_surface(key, seg_xml, int(p["ny"]), float(p["pitch_x"]), **kw)
    exc = SS.column_excludes(out["info"], list(scene_bodies))
    return out["asset"], out["inserts"], out["info"], exc


def add_spring_mount(S, t, z, sp):
    """Insert the spring-column version of one furniture cushion into an s01.Scene (called by add_mount_proxies). Returns the proxy
    description (instance, file, place, n, bodies, seat_geoms, remove_geoms, spring=True), or None when the settled file has no mount data."""
    bodies = [f"{t['instance']}_{b}" for b in S.used[t["instance"]].meta["bodies"]]
    r = spring_mount_xml(dict(t, _settled=z), K(t), sp, bodies)
    if r is None:
        return None
    asset, inserts, info, exc = r
    for k0, i0 in spring_info(S).items():                             # columns already on this furniture (armchair seat and back meet at the lower edge) do not collide with these
        if set(c["parent"] for c in i0["cols"]) <= set(bodies):
            exc += "".join(f'<exclude body1="{a["body"]}" body2="{b["body"]}"/>' for a in info["cols"] for b in i0["cols"])
    inserts = {b: _tree_base(S, b, f"{K(t)}_{b}", xml) for b, xml in inserts.items()}
    S.mesh += asset
    S.world = _insert_into_bodies(S.world, inserts)
    tx = _spring_tendon(info, sp)
    S.contact += exc + (f'</contact><tendon>{tx}</tendon><contact>' if tx else "")
    S.soft_springs = dict(getattr(S, "soft_springs", None) or {}, **{K(t): info})
    return dict(instance=K(t), file=t["file"], place="mount", n=len(info["cols"]), bodies=sorted(inserts), seat_geoms=[c["geom"] for c in info["cols"]],
                remove_geoms=t["remove_geoms"], spring=True)


def _static_body(S, body):
    """True when `body` (in S.world) and all its ancestors have no joint, i.e. it is welded to the world."""
    i = S.world.index(f'<body name="{body}"')
    head = S.world[:i]
    depth, chain = 0, []
    # walk backwards collecting the opening tags of the enclosing bodies
    for mm in reversed(list(re.finditer(r'<body\b[^>]*>|</body>', head))):
        if mm.group(0) == "</body>":
            depth += 1
        elif depth:
            depth -= 1
        else:
            chain.append(mm.end())
    starts = [i] + chain
    for st in starts:
        nxt = S.world.find("<body", st + 1)
        seg = S.world[st:nxt if nxt != -1 else len(S.world)]
        seg = seg.split("</body>")[0]
        if "<joint" in seg or "<freejoint" in seg:
            return False
    return True


def _tree_base(S, parent, name, xml):
    """Columns hung on a body welded to the world (the fixed armchair) would each be a kinematic tree of its own, coupled only
    by passive tendons; MuJoCo's islands ignore passive tendons, so single columns fall asleep while their tendon neighbours
    under the resident keep moving, and the resident never sleeps (the armchair opening fails `sleep`). Wrap them in one
    quasi-rigid base body (a slide joint with 1e7 N/m, damping 2e4 N s/m: < 0.1 mm under a person) so the cushion is one tree,
    like the mattress (children of the bed's jointed sections) and the wheelchair cushion (children of a free body)."""
    if not _static_body(S, parent):
        return xml
    return (f'<body name="{name}_base" gravcomp="1"><joint name="{name}_base_j" type="slide" axis="0 0 1" limited="true" range="-0.0001 0.0001" damping="2e4"/>'
            f'<inertial pos="0 0 0" mass="0.05" diaginertia="1e-5 1e-5 1e-5"/>{xml}</body>')


def _spring_tendon(info, sp):
    """The tendons column_surface generates (couple > 0). They are returned separately because world.build only puts the
    resident's tendons into the XML: the scene's tendons go in through the contact section string
    (</contact><tendon>...</tendon><contact>; MuJoCo allows the same section several times)."""
    out = []
    for a, b in (info["neighbors"] if float(sp.get("couple", 0)) > 0 else ()):
        ca, cb = info["cols"][a], info["cols"][b]
        kc = float(sp.get("couple", 0)) * 0.5 * (ca["k"] + cb["k"])
        # couple_tau (s): damping on the coupling tendon = couple_tau x its stiffness. Without it the modes carried by the tendons
        # (neighbouring columns moving against each other) are under-damped: a 0.4 kg hand released from 50 N was thrown 36 mm up.
        dmp = float(sp.get("couple_tau", 0.0)) * kc
        dx = f' damping="{dmp:.6g}"' if dmp > 0 else ""
        out.append(f'<fixed name="{info["name"]}_t{a}_{b}" stiffness="{kc:.6g}" springlength="0"{dx}>'
                   f'<joint joint="{ca["joint"]}" coef="1"/><joint joint="{cb["joint"]}" coef="-1"/></fixed>')
    kn, r2 = float(info.get("knee") or 0), float(info.get("k2_ratio") or 0)
    if kn > 0 and r2 > 0:                                              # dead-band tendons that stiffen with compression (see knee in soft_surface.column_surface)
        for a, c in enumerate(info["cols"]):
            out.append(f'<fixed name="{info["name"]}_d{a}" stiffness="{r2 * c["k"]:.6g}" springlength="{-kn:.4f} 1"><joint joint="{c["joint"]}" coef="1"/></fixed>')
    return "".join(out)


def _body_chunk(world, name):
    """(start, end) indices of body `name`'s XML in world (nested child bodies included)."""
    i = world.index(f'<body name="{name}"')
    depth, k = 0, i
    while True:
        a = world.find("<body", k + 1)
        b = world.find("</body>", k + 1)
        if a != -1 and a < b:
            depth += 1
            k = a
        else:
            if depth == 0:
                return i, b + len("</body>")
            depth -= 1
            k = b


def _replace_geoms(S, body, keep_re, insert):
    """Remove all geoms of `body` (not of its children) whose names do not match keep_re, then insert `insert` after the opening tag."""
    i, j = _body_chunk(S.world, body)
    chunk = S.world[i:j]
    h = chunk.index(">") + 1
    head, rest = chunk[:h], chunk[h:]
    rest = re.sub(r'<geom name="([^"]+)"[^>]*/>', lambda mm: mm.group(0) if re.search(keep_re, mm.group(1)) else "", rest)
    S.world = S.world[:i] + head + insert + rest + S.world[j:]


def _top_profile(S, body, pts, z_from, n=3, half=(0.0, 0.0)):
    """Heights (body frame z) of the top surface of `body` as it is now in S.world (before its geoms are replaced), at the
    points pts [(x, y)]: median over an n x n grid of vertical rays within +-half around each point (rays that miss are skipped;
    a point with no hit returns None). Compiles a model with only this body and the meshes it uses."""
    import mujoco

    from roboaide.physics import model as W
    i, j = _body_chunk(S.world, body)
    chunk = S.world[i:j]
    chunk = re.sub(r'(<body name="' + re.escape(body) + r'"[^>]*?)\s+pos="[^"]+"', r'\1 pos="0 0 0"', chunk, count=1)
    chunk = re.sub(r'(<body name="' + re.escape(body) + r'"[^>]*?)\s+quat="[^"]+"', r'\1 quat="1 0 0 0"', chunk, count=1)
    chunk = re.sub(r'<freejoint[^>]*/>', '', chunk)
    used = set(re.findall(r'mesh="([^"]+)"', chunk))
    meshes = "".join(mm.group(0) for mm in re.finditer(r'<mesh name="([^"]+)"[^>]*/>', S.mesh) if mm.group(1) in used)
    m = mujoco.MjSpec.from_string(W.head() + "<asset>" + meshes + "</asset><worldbody>" + chunk + "</worldbody></mujoco>").compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    gid = np.zeros(1, np.int32)
    out = []
    for (x, y) in pts:
        zs = []
        for dx in np.linspace(-half[0], half[0], n):
            for dy in np.linspace(-half[1], half[1], n):
                dist = mujoco.mj_ray(m, d, np.array([x + dx, y + dy, z_from]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
                if dist >= 0:
                    zs.append(z_from - dist)
        out.append(float(np.median(zs)) if zs else None)
    return out


def _add_columns(S, key, sp, segments, bodies):
    from roboaide.physics import soft_surface as SS
    p = dict(sp)
    kw = {k: float(p[k]) for k in ("k_area", "tau", "mass_area", "couple", "travel", "over_in", "over_seam", "chamfer", "edge_over", "solmix", "knee", "k2_ratio") if k in p}
    kw.update({k: p[k] for k in ("solref", "solimp", "condim", "gravcomp", "couple_across", "limit_solref", "limit_solimp", "shape", "priority") if k in p})
    if "friction" in p:
        kw["friction"] = tuple(float(v) for v in str(p["friction"]).split())
    if callable(sp.get("_drop")):
        kw["drop"] = sp["_drop"]
    if sp.get("_short_base") is not None:
        kw["short_base"] = float(sp["_short_base"])
    out = SS.column_surface(key, segments, int(p["ny"]), float(p["pitch_x"]), **kw)
    S.mesh += out["asset"]
    info = out["info"]
    tx = _spring_tendon(info, sp)
    S.contact += SS.column_excludes(info, bodies) + (f'</contact><tendon>{tx}</tendon><contact>' if tx else "")
    S.soft_springs = dict(getattr(S, "soft_springs", None) or {}, **{key: info})
    return out


def after_put(S, a, prefix):
    """Called by s01.Scene.put after each object: the wheelchair cushion and the pillow become spring columns.
    Wheelchair cushion: the body wheelchair_cushion_cushion (the name WheelchairState binds) and its free joint stay, the non-slip
    pad underneath (prim0) stays, and the foam box (prim1) becomes spring columns (children of this body). Pillow: the body
    pillow_body stays; all its convex pieces become a thin slab underneath plus spring columns on top."""
    name = a if isinstance(a, str) else a.name
    if name not in ("wheelchair_cushion", "pillow", "pillow_dented"):
        return
    inst = prefix or name
    a = S.used.get(inst, a)
    defs = spring_defs()
    if name == "wheelchair_cushion" and "wheelchair_cushion" in defs:
        sp = defs["wheelchair_cushion"]
        body = f"{inst}_cushion"
        i, j = _body_chunk(S.world, body)
        m = re.search(r'<geom name="' + re.escape(body) + r'_prim1" type="box" size="([^"]+)" pos="([^"]+)"', S.world[i:j])
        hx, hy, hz = (float(v) for v in m.group(1).split())
        px, py, pz = (float(v) for v in m.group(2).split())
        seg = dict(body=body, pos=[px, py, pz + hz], quat=[1, 0, 0, 0], x=(-hx, hx), y=(-hy, hy), depth=2 * hz - 0.001)
        # The columns are also excluded from the wheelchair's own bodies (put just before the cushion): a sunk column pokes below
        # the cushion and would land on the seat sling, stopping the pelvis at 9 mm whatever the stiffness.
        chair = [f"wheelchair_{b}" for b in S.used["wheelchair"].meta["bodies"]] if "wheelchair" in S.used and not isinstance(S.used["wheelchair"], str) else []
        out = _add_columns(S, f"{inst}_spring", sp, [seg], [body] + chair)
        # keep the non-slip base pad (prim0) and the underside runners (prims 2.., outboard of the seat rails; wheelchair v2):
        # only the foam box prim1 becomes columns
        _replace_geoms(S, body, r"_prim(?!1$)\d+$", "")
        S.world = _insert_into_bodies(S.world, out["inserts"])
    elif name in ("pillow", "pillow_dented") and "pillow" in defs:
        sp = defs["pillow"]
        body = f"{inst}_body"
        lo, hi = a.bounds if not isinstance(a, str) else (None, None)
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        slab = float(sp.get("slab_m", 0.025))
        inset = float(sp.get("inset_m", 0.008))
        top = float(hi[2]) - float(sp.get("top_drop_m", 0.005))
        cx, cy = 0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])
        hx, hy = 0.5 * (hi[0] - lo[0]) - inset, 0.5 * (hi[1] - lo[1]) - inset
        mcols = float(sp.get("mass_area", 1.0)) * 4 * hx * hy
        mslab = max(float(sp.get("mass_kg", 0.6)) - mcols, 0.05)
        slab_xml = (f'<geom name="{body}_slab" type="box" size="{hx:.4f} {hy:.4f} {slab / 2:.4f}" pos="{cx:.4f} {cy:.4f} {lo[2] + slab / 2:.4f}" '
                    f'mass="{mslab:.4f}" group="3" friction="{sp.get("friction", "0.5 0.02 0.003")}" condim="3" rgba="0.9 0.3 0.3 0.5"/>')
        # Non-slip underside: a 2 mm pad set 1 cm in from the edges and 0.5 mm proud of the slab bottom, with its
        # own friction and priority 2 so that it, not the mattress columns (priority 1, mu 0.5), sets the friction under the pillow.
        # The rigid slab cannot nest into the mattress as a real pillow does; on the 45 deg semi-recline backrest (tan = 1.0) mu 0.5 let
        # the free pillow slide ~0.5 m down behind the resident whenever the head did not block it. Edges keep the slab friction.
        bf = sp.get("bottom_friction")
        if bf:
            slab_xml += (f'<geom name="{body}_grip" type="box" size="{hx - 0.01:.4f} {hy - 0.01:.4f} 0.0010" pos="{cx:.4f} {cy:.4f} {lo[2] + 0.0005:.4f}" '
                         f'mass="0" group="3" friction="{bf}" condim="3" priority="2" rgba="0.9 0.3 0.3 0.5"/>')
        seg = dict(body=body, pos=[cx, cy, top], quat=[1, 0, 0, 0], x=(-hx, hx), y=(-hy, hy), depth=top - (lo[2] + slab) - 0.001)
        if sp.get("profile"):
            # Shaped top: each column's top follows the original pillow's crown (median of rays over the column),
            # instead of a flat 14 cm box whose edges are twice as tall as the real pillow's (6-7 cm). The original geoms are
            # still in S.world here, so they are ray-cast before being replaced.
            nx_ = max(1, round(2 * hx / float(sp["pitch_x"])))
            ny_ = int(sp["ny"])
            px_, py_ = 2 * hx / nx_, 2 * hy / ny_
            ctr = [(cx - hx + (i + 0.5) * px_, cy - hy + (j + 0.5) * py_) for i in range(nx_) for j in range(ny_)]
            zt = _top_profile(S, body, ctr, top + 0.05, n=5, half=(0.35 * px_, 0.35 * py_))
            for k_ in range(len(zt)):                                     # rays that all fell through gaps between the convex pieces:
                if zt[k_] is None:                                        # take the mean of the neighbours that were hit
                    i_, j_ = divmod(k_, ny_)
                    nb = [zt[a * ny_ + b] for a, b in ((i_ - 1, j_), (i_ + 1, j_), (i_, j_ - 1), (i_, j_ + 1))
                          if 0 <= a < nx_ and 0 <= b < ny_ and zt[a * ny_ + b] is not None]
                    zt[k_] = float(np.mean(nb)) if nb else None
            dmax = seg["depth"] - 0.01
            floor = float(sp.get("profile_min_m", 0.04))                  # lowest column top above the pillow's bottom
            drops = [min(max(top - (z if z is not None else lo[2] + floor), 0.0), dmax, top - (lo[2] + floor)) for z in zt]
            sp = dict(sp, _drop=lambda s_, i, j, _d=drops, _n=ny_: _d[i * _n + j])
        # Shortened column shapes (bottom never below the slab): with full-height columns a head pressing more than the slab
        # thickness (25 mm) pushes the column bottoms through the slab onto the mattress below, so the head stops at ~28 mm.
        sp = dict(sp, _short_base=slab)
        out = _add_columns(S, f"{inst}_spring", sp, [seg], [body])
        _replace_geoms(S, body, r"^$", slab_xml)
        S.world = _insert_into_bodies(S.world, out["inserts"])


def move_semi_pillow(S, deg):
    """Semi-recline: move the free pillow (pillow_body), which place_bed put at the lying position, onto the backrest mattress with
    the backrest at `deg`. The pillow lies flat on the backrest's spring surface (bottom `semi_gap_m` above the columns' rest tops,
    tilt `semi_tilt_deg` about the backrest's y axis, default 0) with its centre `semi_local_x` along the backrest frame. (The
    pinned pose of semi_pillow_pose's defaults, shifted along the normal, puts the pillow 35 mm into the mattress and up to 95 mm
    into the resident's upper back, and it is shot up the backrest at the first step.)"""
    import mujoco
    spp = spring_defs().get("pillow", {})
    x = float(spp.get("semi_local_x", -0.746))
    tilt = float(spp.get("semi_tilt_deg", 0.0))
    gap = float(spp.get("semi_gap_m", 0.001))
    info = spring_info(S).get("bed__mattress")
    seg = next(sg for sg in info["segments"] if sg["parent"] == "bed_Backrest") if info else None
    if seg is not None:                                                # backrest surface plane in the backrest frame
        ps = np.asarray(seg["pos"], float)
        ns = np.zeros(3)
        mujoco.mju_rotVecQuat(ns, np.array([0, 0, 1.0]), np.asarray(seg["quat"], float))
    else:
        ps, ns = np.array([0.0, 0.0, 0.082]), np.array([0, 0, 1.0])
    y = -0.0135
    z = ps[2] + (gap - ns[0] * (x - ps[0]) - ns[1] * (y - ps[1])) / ns[2]
    pose = semi_pillow_pose(S, deg, local_pos=(x, y, z), local_tilt_deg=tilt)
    p, q = np.asarray(pose[:3]), np.asarray(pose[3:], float)
    i, j = _body_chunk(S.world, "pillow_body")
    head = S.world[i:S.world.index(">", i)]
    new = re.sub(r'pos="[^"]+"', f'pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"', head, count=1)
    new = re.sub(r'quat="[^"]+"', f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}"', new, count=1)
    S.world = S.world[:i] + new + S.world[i + len(head):]
    S.semi_pillow_pose = [*p.tolist(), *q.tolist()]
    return S.semi_pillow_pose


def quilt_excludes(S, quilt="quilt_quilt"):
    """Exclude collision between the shaped quilt shell and all spring columns (mattress, pillow): the shell's shape already includes
    the bed and the pillow."""
    out = ""
    for key, info in spring_info(S).items():
        if key.startswith(("bed__", "pillow")):
            out += "".join(f'<exclude body1="{quilt}" body2="{c["body"]}"/>' for c in info["cols"])
    return out


def semi_pillow_pose(S, deg, local_pos=(-0.746, -0.0135, 0.107), local_tilt_deg=11.25 / 2):
    """Opening pose (world) of the semi-recline pillow as a top-level free body: the local pose pinned on the backrest
    (s01.place_bed: pos in backrest body coordinates, rotated local_tilt_deg about y), converted to world coordinates with the
    backrest raised to `deg`. Computed on a small model with only the bed (bed position, height and lift as in the room). Returns
    [x, y, z, qw, qx, qy, qz]."""
    import mujoco

    from roboaide.physics import model as W
    i, j = _body_chunk(S.world, "bed_Base")
    m = mujoco.MjSpec.from_string(W.head() + "<asset>" + S.mesh + "</asset><worldbody>" + S.world[i:j] + "</worldbody></mujoco>").compile()
    d = mujoco.MjData(m)
    d.qpos[m.jnt_qposadr[m.joint("bed_backrest").id]] = np.radians(deg)
    mujoco.mj_kinematics(m, d)
    b = m.body("bed_Backrest").id
    Rb = d.xmat[b].reshape(3, 3)
    p = d.xpos[b] + Rb @ np.asarray(local_pos, float)
    h = np.radians(local_tilt_deg)
    ql = np.array([np.cos(h), 0, np.sin(h), 0])
    q = np.zeros(4)
    mujoco.mju_mulQuat(q, d.xquat[b], ql)
    return [*p.tolist(), *q.tolist()]


def spring_info(scene_or_S):
    """The info of every spring-column surface in the scene: {key: info}. scene_or_S is what s01.build returns or an s01.Scene."""
    if isinstance(scene_or_S, dict):
        return dict(scene_or_S.get("soft_springs") or {})
    return dict(getattr(scene_or_S, "soft_springs", None) or {})


def _mat2quat(R):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()
    return np.array([q[3], q[0], q[1], q[2]])


def _quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
