"""Code shared by the benchmark's scenes: the home's plan and S01's wheelchair in the other rooms."""

import json
import re

import mujoco
import numpy as np

from robocare import paths, room_view

HOME = paths.room_data("home", "home.json")  # room origins, openings and shell of the whole home


# Shared assets supply both physical controls and optional readouts. Filter
# after calibration: e.g. S05 uses the bolt row to set the sliding bolt's friction.
# Keep every field producer, command target and observable used by a device.
_READOUTS = frozenset(
    {
        "AbacusValue",
        "BingoBoard",
        "BingoDraw",
        "CaseLid",
        "ComboDials",
        "CommodeChair",
        "FoldCane",
        "GrabBarState",
        "MahjongTable",
        "RailLatch",
        "RampState",
        "ReadingStand",
        "RegionCount",
        "RollatorState",
        "S05BoltLatch",
    }
)


def device_rows(rows):
    """Select physical scene bindings after the room has applied its mechanical calibration."""
    return [r for r in rows if r["type"] not in _READOUTS]


def load_home():
    with open(HOME, encoding="utf-8") as f:
        return json.load(f)


ROLLING_BIT = 16
ROLLING = ("wheelchair_wheel_l_prim0", "wheelchair_wheel_r_prim0")


def enable_rolling_floor(model, geom):
    """Mirror the new mask in the body's broadphase union after compilation."""
    model.geom_conaffinity[geom] |= ROLLING_BIT
    model.body_conaffinity[model.geom_bodyid[geom]] |= ROLLING_BIT


def wheel_rolling(model, floors):
    """S01's wheelchair placed in another room (as benchmark/s01/room.py and the whole home's build.rolling_floors do): the rear tyres' solid
    cylinders collide with the floor only (contype 16 / conaffinity 4; the room's floor boxes take conaffinity bit 16), everything else
    touches the tyre, push-rim and spoke pieces. Without it the brake pad presses on the solid cylinder and settles at 11.9 mm
    instead of S01's 10.8 mm (WC_LOCK 10.85): HOME's brake guard then warns of a stale snapshot. Returns (tyres, floors) changed."""
    nt = nf = 0
    for g in range(model.ngeom):
        name = model.geom(g).name
        if name in ROLLING:
            model.geom_contype[g], model.geom_conaffinity[g] = ROLLING_BIT, 4
            body = model.geom_bodyid[g]
            model.body_contype[body] |= ROLLING_BIT
            model.body_conaffinity[body] |= 4
            nt += 1
        elif (
            name in floors
            and int(model.geom_type[g]) in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE)
            and model.geom_conaffinity[g] & 1
        ):
            enable_rolling_floor(model, g)
            nf += 1
    return nt, nf


# ------------------------------------------------------------------------------------------------ asset bindings
ELEMENTS = tuple(
    getattr(mujoco.mjtObj, f"mjOBJ_{k}")
    for k in ("BODY", "JOINT", "GEOM", "SITE", "ACTUATOR", "TENDON", "EQUALITY", "SENSOR", "LIGHT", "CAMERA")
)


def asset_instances(model):
    """Every placed instance of an asset as {prefix: asset}, read from the model: Asset.body_xml names an instance's collision geom
    '<prefix>_<piece>' and its mesh '<asset>_<piece>', and the piece is one of the asset's own (object.json). Body names alone are
    ambiguous (toothpaste_1 and toothpaste_2 have the same bodies with different parameters); the mesh names the asset. In home
    mode only the calling room's own instances count (another room's names carry its "<room>/" prefix, or are hidden by RoomView)."""
    from robocare.physics.asset import description

    metas, out = {}, {}

    def meta(a):
        if a not in metas:
            try:
                metas[a] = description(a)
            except (OSError, ValueError):
                metas[a] = None
        return metas[a]

    ids = model.mesh_ids if isinstance(model, room_view.RoomView) else None
    if ids is None:
        meshes = (model.geom_dataid >= 0) & (model.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH))
        ids = np.flatnonzero(meshes).tolist()
    for g in ids:
        gname = room_view.id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "/" in gname or "\x00" in gname:  # home mode: another room's element (attached under "<room>/")
            continue
        mesh = (room_view.id2name(model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[g])) or "").split("/")[-1]
        for k in [i for i, ch in enumerate(mesh) if ch == "_"]:
            a, piece = mesh[:k], mesh[k + 1 :]
            if not gname.endswith("_" + piece) or gname[: -len(piece) - 1] in out:
                continue
            mt = meta(a)
            if mt and any(piece in (b.get("collision") or ()) for b in mt["bodies"].values()):
                out[gname[: -len(piece) - 1]] = a
                break
    return {p: a for p, a in sorted(out.items())}


def templates(meta, name, subs=None):
    """A fresh copy per instance, with identifiers expanded only in string values."""
    prefix = name + "_"

    def expand(value):
        if isinstance(value, str):
            value = value.replace("{P}", prefix).replace("{N}", name)
            for token, target in (subs or {}).items():
                value = value.replace(token, target)
            return value
        if isinstance(value, list):
            return [expand(item) for item in value]
        if isinstance(value, dict):
            return {k: expand(v) for k, v in value.items()}
        return value

    frames = {
        prefix + k: dict(body=prefix + fr["body"], pos=list(fr["pos"]), quat=list(fr.get("quat", [1, 0, 0, 0])))
        for k, fr in (meta.get("frames") or {}).items()
    }
    return device_rows(expand(meta.get("bindings") or [])), frames


def asset_rows(model, room_rows=(), subs=None, *, exclude=()):
    """The behaviour rows of every placed instance whose asset's object.json has `bindings` ({P} is the instance prefix + "_", {N}
    the instance prefix itself, for a row named after the whole object; subs
    gives the room's other placeholders, e.g. {"{AC}": "living_ac_tower_"}), and the asset's named frames as '<prefix>_<name>'.
    Returns (rows, frames, skipped [(row, reason)]; rows the room binds itself or whose placeholder it does not give are left out
    without being reported). A row is left out when the room already binds it: a room row has its name, or
    drives one of its outputs (the room binds the same mechanism under its own name, e.g. S01's "ac"); when a placeholder is left
    unresolved; when one of the model elements it binds is missing (an instance with parts missing, or one placed fixed: no free
    joint for a stand-in cap); or when it reads a row that was left out."""
    import robocare.behaviors.library  # noqa: F401  every library type registered (asset templates use them)
    from robocare.behaviors.core import OUT_VIS, TYPES
    from robocare.physics.asset import description

    rows, frames = [], {}
    for pre, a in asset_instances(model).items():
        if pre in exclude:
            continue
        local, points = templates(description(a), pre, subs)
        for k, fr in points.items():
            if room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, fr["body"]) >= 0:
                frames[k] = fr
        rows.extend((pre + "_", r) for r in local)
    bound = {r["name"] for r in room_rows}
    claimed = {t for r in room_rows for t in _outputs(r, TYPES)}
    names = {r["name"] for _, r in rows} | bound
    keep, out = [], []
    for P, r in rows:
        cls = TYPES.get(r.get("type"))
        why = (
            "bound by the room"
            if r["name"] in bound or (cls is not None and claimed & set(_outputs(r, TYPES)))
            else "unresolved placeholder"
            if re.search(r"\{[A-Z]+\}", json.dumps(r))
            else f"unknown type {r.get('type')}"
            if cls is None
            else None
        )
        if why is None:
            ports = {**cls.inputs, **getattr(cls, "outputs", {})}
            for role, v in (r.get("bind") or {}).items():
                p = ports.get(role)
                for t in v if isinstance(v, list) else list(v.values()) if isinstance(v, dict) else [v]:
                    if p is None or p.kind in OUT_VIS or not isinstance(t, str) or not t.startswith(P):
                        continue
                    if p.kind == "observable":
                        if t.split(".")[0] not in names:
                            why = f"reads {t}, not bound"
                    elif t not in frames and all(room_view.name2id(model, o, t) < 0 for o in ELEMENTS):
                        why = f"{t} not in the model"
        (keep if why is None else out).append((P, r, why))
    while True:  # a row reading a left-out row is left out too
        gone = {r["name"] for _, r, _ in out if r["name"] not in bound}
        drop = [
            (P, r, f"reads {t}, left out")
            for P, r, _ in keep
            for t in _strings(r.get("bind"))
            if t.split(".")[0] in gone and "." in t
        ]
        if not drop:
            break
        ids = {id(r) for _, r, _ in drop}
        keep = [x for x in keep if id(x[1]) not in ids]
        out += list({id(r): (P, r, w) for P, r, w in drop}.values())
    return [r for _, r, _ in keep], frames, [(r, w) for _, r, w in out if w not in QUIET]


QUIET = (
    "bound by the room",
    "unresolved placeholder",
)  # left out by the room's choice, not missing: not reported as skipped


def _outputs(row, types):
    """The names a row's outputs write (joints, actuators, visual keys)."""
    cls = types.get(row.get("type"))
    outs = getattr(cls, "outputs", {}) or {}
    return [t for role, v in (row.get("bind") or {}).items() if role in outs for t in _strings(v)]


def _strings(x):
    if isinstance(x, str):
        return [x]
    if isinstance(x, dict):
        x = list(x.values())
    return [s for v in (x or ()) for s in _strings(v)] if isinstance(x, list) else []
