"""The rooms' behaviours on the built home model.

Each room's own binding function (the one its adapter calls) runs against a RoomView of the home model: the room's names without its
"<room>/" prefix, every other room hidden, so the room code finds exactly what it finds in room mode (its objects and the shell's
devices placed for it, which the home shell names "<room>/<instance>"). The binding rows it returns are then prefixed (every string that
is a name of that room, every frame key) and one roboaide.behaviors.World per room is built on the real home model. S01 keeps its own
names and binds on the home model directly. A home-level World holds the shared bindings: the home-wide call system
(devices.bindings_call_system, replacing the rooms' CallSystems) and every window's locks (devices.bindings_window).

No room logic is copied here: only the arguments each adapter passes (ROOM_MAKE). A row the home model cannot take is dropped and listed
(meta["behaviours"][room]["dropped"]) for its room.

prime(): every behaviour's outputs once (setup's static outputs are written when a World is built; step outputs such as a closed umbrella's
canopy panels switched off are written here), so the built state is what an adapter's first step gives. The Worlds stay on the build
result (H["worlds"]): an adapter steps them (World.step after each physics step) instead of rebuilding them."""
import contextlib
import re
from copy import deepcopy

import mujoco
import numpy as np

O = mujoco.mjtObj
NAMED = (O.mjOBJ_BODY, O.mjOBJ_JOINT, O.mjOBJ_GEOM, O.mjOBJ_SITE, O.mjOBJ_CAMERA, O.mjOBJ_LIGHT, O.mjOBJ_ACTUATOR, O.mjOBJ_EQUALITY,
         O.mjOBJ_TENDON, O.mjOBJ_SENSOR, O.mjOBJ_MESH, O.mjOBJ_MATERIAL, O.mjOBJ_TEXTURE, O.mjOBJ_PAIR, O.mjOBJ_EXCLUDE, O.mjOBJ_NUMERIC,
         O.mjOBJ_TEXT, O.mjOBJ_KEY)
SHARED_ASSETS = (O.mjOBJ_MESH, O.mjOBJ_MATERIAL, O.mjOBJ_TEXTURE)      # deduplicated in the home spec: may keep their plain names
ACCESSORS = dict(body=O.mjOBJ_BODY, joint=O.mjOBJ_JOINT, jnt=O.mjOBJ_JOINT, geom=O.mjOBJ_GEOM, site=O.mjOBJ_SITE, camera=O.mjOBJ_CAMERA,
                 cam=O.mjOBJ_CAMERA, light=O.mjOBJ_LIGHT, actuator=O.mjOBJ_ACTUATOR, equality=O.mjOBJ_EQUALITY, eq=O.mjOBJ_EQUALITY,
                 tendon=O.mjOBJ_TENDON, ten=O.mjOBJ_TENDON, sensor=O.mjOBJ_SENSOR, mesh=O.mjOBJ_MESH, material=O.mjOBJ_MATERIAL,
                 mat=O.mjOBJ_MATERIAL, texture=O.mjOBJ_TEXTURE, tex=O.mjOBJ_TEXTURE, pair=O.mjOBJ_PAIR, exclude=O.mjOBJ_EXCLUDE,
                 numeric=O.mjOBJ_NUMERIC, text=O.mjOBJ_TEXT, key=O.mjOBJ_KEY, keyframe=O.mjOBJ_KEY)
HIDDEN = "\x00"                                     # the name another room's element shows through a RoomView (matches nothing)


class _Named:
    """A model accessor (model.joint(i)) whose .name is the room-local name."""
    def __init__(self, acc, name):
        self._acc, self.name = acc, name

    def __getattr__(self, k):
        return getattr(self._acc, k)


class RoomView:
    """The home model as one room sees it: names without the room's prefix, other rooms' elements hidden. Arrays and sizes are the home
    model's (ids are the home ids, so the bindings' ids and data match). Passed to mujoco functions inside `patched()`."""
    def __init__(self, model, prefix, shared=()):
        object.__setattr__(self, "_m", model)
        object.__setattr__(self, "_p", prefix)
        object.__setattr__(self, "_s", tuple(shared))

    def __getattr__(self, k):
        v = getattr(self._m, k)
        if k in ACCESSORS:
            return self._accessor(v, ACCESSORS[k])
        return v

    def __setattr__(self, k, v):
        setattr(self._m, k, v)

    def local(self, name):
        p = self._p
        if name and name.startswith(p):
            return name[len(p):]
        return name if _is_shared(name, self._s) else HIDDEN + (name or "")

    def _accessor(self, fn, obj):
        def get(key):
            if isinstance(key, str):
                i = name2id(self, obj, key)
                if i < 0:
                    raise KeyError(f"Invalid name '{key}'")
                key = i
            a = fn(key)
            return _Named(a, self.local(a.name))
        return get


class DataView:
    """The home MjData as one room sees it (names translated as in RoomView; the arrays are the home data's)."""
    def __init__(self, data, prefix, shared=()):
        object.__setattr__(self, "_d", data)
        object.__setattr__(self, "_p", prefix)
        object.__setattr__(self, "_s", tuple(shared))

    def __getattr__(self, k):
        v = getattr(self._d, k)
        if k in ACCESSORS:
            obj, p, sh = ACCESSORS[k], self._p, self._s

            def get(key, v=v, obj=obj):
                if isinstance(key, str):
                    try:
                        return v(p + key)
                    except KeyError:
                        if not _is_shared(key, sh):
                            raise
                return v(key)
            return get
        return v

    def __setattr__(self, k, v):
        setattr(self._d, k, v)


_real = {}


def _unwrap(x):
    if isinstance(x, RoomView):
        return x._m
    return x._d if isinstance(x, DataView) else x


def _is_shared(name, shared):
    """A home-shell fixture of one of the room's own openings (instance shell_<opening id>, unprefixed in the home model)."""
    return bool(name) and any(name == s or name.startswith(s + "_") for s in shared)


def shared_fixtures(room):
    """The shell fixture instances a room's code may bind in home mode: shell_<id> of every opening and window of home.json that
    touches the room (S03 reads the entry door, door_s05/s06, the kitchen opening and the balcony slider; the intercom drives the
    entry door's latch). In room mode these are the room's own shell rows; in home mode the shell places them once, unprefixed."""
    from benchmark.common import load_home
    home = load_home()
    return tuple(sorted("shell_" + o["id"] for o in home["openings"] + home["windows"]
                        if room in (o.get("between") or []) or o.get("room") == room))


def name2id(m, obj, name):
    if not isinstance(m, RoomView):
        return _real["mj_name2id"](m, obj, name)
    i = _real["mj_name2id"](m._m, obj, m._p + name)
    if i < 0 and (obj in SHARED_ASSETS or _is_shared(name, m._s)):
        i = _real["mj_name2id"](m._m, obj, name)
    return i


def id2name(m, obj, i):
    if not isinstance(m, RoomView):
        return _real["mj_id2name"](m, obj, i)
    n = _real["mj_id2name"](m._m, obj, i)
    if n is None:
        return None
    loc = m.local(n)
    return n if loc.startswith(HIDDEN) and obj in SHARED_ASSETS else loc


@contextlib.contextmanager
def patched():
    """mujoco.mj_* accept a RoomView while the room's binding code runs (name lookups translated, everything else unwrapped)."""
    saved = {}
    for k in dir(mujoco):
        f = getattr(mujoco, k)
        if not (k.startswith("mj_") and callable(f)) and k != "MjData":
            continue
        saved[k] = f
        _real.setdefault(k, f)
        if k == "mj_name2id":
            setattr(mujoco, k, name2id)
        elif k == "mj_id2name":
            setattr(mujoco, k, id2name)
        elif k == "MjData":                                                 # a room's scratch MjData(view) answers in its names too
            setattr(mujoco, k, (lambda f: lambda m, *a: DataView(f(_unwrap(m), *a), m._p, m._s) if isinstance(m, RoomView) else f(m, *a))(f))
        else:
            setattr(mujoco, k, (lambda f: lambda *a, **kw: f(*[_unwrap(x) for x in a], **{q: _unwrap(v) for q, v in kw.items()}))(f))
    try:
        yield
    finally:
        for k, f in saved.items():
            setattr(mujoco, k, f)


def room_names(model, prefix):
    """Every name of the room (without its prefix)."""
    out = set()
    for obj in NAMED:
        n = {O.mjOBJ_BODY: model.nbody, O.mjOBJ_JOINT: model.njnt, O.mjOBJ_GEOM: model.ngeom, O.mjOBJ_SITE: model.nsite,
             O.mjOBJ_CAMERA: model.ncam, O.mjOBJ_LIGHT: model.nlight, O.mjOBJ_ACTUATOR: model.nu, O.mjOBJ_EQUALITY: model.neq,
             O.mjOBJ_TENDON: model.ntendon, O.mjOBJ_SENSOR: model.nsensor, O.mjOBJ_MESH: model.nmesh, O.mjOBJ_MATERIAL: model.nmat,
             O.mjOBJ_TEXTURE: model.ntex, O.mjOBJ_PAIR: model.npair, O.mjOBJ_EXCLUDE: model.nexclude, O.mjOBJ_NUMERIC: model.nnumeric,
             O.mjOBJ_TEXT: model.ntext, O.mjOBJ_KEY: model.nkey}[obj]
        for i in range(n):
            nm = _real.get("mj_id2name", mujoco.mj_id2name)(model, obj, i)
            if nm and nm.startswith(prefix):
                out.add(nm[len(prefix):])
    return out


def prefix_rows(rows, frames, fields, names, prefix):
    """The room's binding rows, frames and fields with every room name (and frame key) prefixed. Dict keys stay (roles, labels), except
    the frames' own keys. The behaviour names, references to them ('behaviour.key' observables) and the targets of visual outputs (look
    names: emission, visible, image, text, value) are prefixed too, so the home's visual timeline keys are per room (S01 and
    S05 both have lamp_bedside_bulb)."""
    from roboaide.behaviors.core import OUT_VIS, TYPES
    fk = set(frames or {})
    known = names | fk
    behs = {r.get("name") for r in rows}

    def f(x):
        if isinstance(x, str):
            if x in known or x in behs:
                return prefix + x
            if "." in x and x.split(".", 1)[0] in behs:
                return prefix + x
            return x
        if isinstance(x, dict):
            return {k: f(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(f(v) for v in x) if isinstance(x, list) else tuple(f(v) for v in x)
        return x

    def vis(x):
        if isinstance(x, str):
            return x if x.startswith(prefix) else prefix + x
        if isinstance(x, dict):
            return {k: vis(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [vis(v) for v in x]
        return x

    def bind(r):
        cls = TYPES.get(r.get("type"))
        out = {}
        for role, v in (r.get("bind") or {}).items():
            port = (getattr(cls, "outputs", {}) or {}).get(role) if cls else None
            out[role] = vis(v) if port is not None and port.kind in OUT_VIS else f(v)
        return out
    # Local protocol tokens are values, even when a behaviour happens to share
    # their spelling. In particular, receiver defaults and key-map labels are
    # unprefixed, and the sound source (not its event kind) carries the room.
    labels = {"channel", "channels", "kind", "right", "sound_on", "sound_off", "sound_running", "sound_kind", "cancel_sound_kind"}

    def params(row):
        return {k: v if k in labels else f(v) for k, v in row.get("params", {}).items()}

    rows = [dict(r, name=prefix + r["name"], bind=bind(r), params=params(r)) for r in rows]
    frames = {prefix + k: f(v) for k, v in (frames or {}).items()}
    return rows, frames, f(fields or {})


# ---- each room's binding call, as its adapter makes it (arguments only)
def _make_s01(m, d, loc, ctx):
    from benchmark.s01 import bindings
    B, FR, FL, _ = bindings.make(m, d)
    return B, FR, FL


def _make_s02(m, d, loc, ctx):
    from benchmark.s02 import bindings
    from benchmark.s02.devices import breakfast
    # as the S02 adapter calls it: the room's light rows and the shell's switch map (lamps, wall rockers, niche key, display LED)
    B, FR, FL = bindings.make(m, d, lights=loc.get("light_names") or [], wiring=(ctx.get("wiring") or {}).get("s02"))
    bf, bff = breakfast.rows(m)
    return B + bf, {**FR, **bff}, FL


def _make_s03(m, d, loc, ctx):
    from benchmark.s03 import bindings
    return bindings.make(m, d, lights=loc.get("light_names"), wiring=(ctx.get("wiring") or {}).get("s03"))


def _make_s04(m, d, loc, ctx):
    from benchmark.s04 import bindings, room
    opening = (ctx.get("openings") or {}).get("s04", {}).get("opening", "wheelchair")
    lights = ctx.get("lights") if isinstance(ctx.get("lights"), str) else room.openings().get(opening, {}).get("lights")
    mode = room.lighting_mode(ctx.get("time", "day"))
    return bindings.make(m, mode, lights), bindings.frames(m), {"clock": {"start": "06:50"}, "liquid": {}, "light": {"zones": ["bath"]}}


def _make_s05(m, d, loc, ctx):
    """S05's Scene bindings plus what its room.build adds with the shell: room.wiring_bindings (a BistableRocker per shell rocker, a
    Lamp per light, the bed wall lamp's own rocker), checked against the joints the room sees."""
    from benchmark.s05 import room
    B = list(loc.get("bindings", []))
    if hasattr(room, "wiring_bindings"):
        seen = "".join(f'name="{m.joint(i).name}"' for i in range(m.njnt) if not m.joint(i).name.startswith(HIDDEN))
        B += room.wiring_bindings((ctx.get("wiring") or {}).get("s05"), seen)
    # The room applies its calibration after adding wiring. Adopt the small rocker
    # forces, radio listener and dial without retuning unrelated keys, bolts or detents.
    tuned = room.tune_bindings(deepcopy(B))
    fixes = {row["name"]: row for row in tuned if row["name"] in room.ROCKER_TORQUE}
    original = {row["name"] for row in B}
    B = [fixes.get(row["name"], row) for row in B]
    additions = {("S05Radio", "radio"), ("CoupledJoints", "radio_dial")}
    B.extend(row for row in tuned if (row["type"], row["name"]) in additions and row["name"] not in original)
    from benchmark.common import device_rows
    return device_rows(B), dict(loc.get("frames", {})), {}


def _make_s06(m, d, loc, ctx):
    import types

    from benchmark.s06 import bindings
    # bindings.make finds S06's lights in the look's light list or in the room's Scene (scene.light_rows); the home's look does not list
    # them under these names, so the rows are passed here, or the rockers would bind but their Lamps would never be made
    B, FR = bindings.make(m, d, dict(loc, scene=types.SimpleNamespace(light_rows=dict.fromkeys(loc.get("light_rows") or []))))
    start = {"night": "20:00", "evening": "18:30"}.get(ctx.get("time", "day"), "10:00")
    return B, FR, {"clock": {"start": start}, "liquid": {}, "light": {}, "heat": {}}


ROOM_MAKE = dict(s01=_make_s01, s02=_make_s02, s03=_make_s03, s04=_make_s04, s05=_make_s05, s06=_make_s06)
_WHO = re.compile(r"behaviour (\S+?) \(")


_INERTIAL = ("body_mass", "body_ipos", "body_iquat", "body_inertia", "body_subtreemass", "dof_M0")


def _snap_all(model, data):
    """Copies of the model and data arrays a World may write while it is built (STATE_MODEL / STATE_DATA and the body inertials)."""
    s = _snap(model, data)
    for k in _INERTIAL:
        if hasattr(model, k):
            s["m." + k] = np.array(getattr(model, k)).copy()
    return s


def _restore_all(model, data, s):
    for k, v in s.items():
        obj = model if k.startswith("m.") else data
        getattr(obj, k[2:])[...] = v


def _bath_door_prefix():
    from benchmark.home.rooms import bath_door_prefix
    try:
        return bath_door_prefix()
    except Exception:
        return "bath_door_"


def _strings(x):
    if isinstance(x, str):
        return {x}
    if isinstance(x, dict):
        return {s for v in x.values() for s in _strings(v)}
    if isinstance(x, (list, tuple)):
        return {s for v in x for s in _strings(v)}
    return set()


def _binds_prefix(row, prefix):
    """True when a behaviour row binds an element whose name starts with `prefix` (unprefixed, S01's names)."""
    def walk(x):
        if isinstance(x, str):
            return x.startswith(prefix)
        if isinstance(x, dict):
            return any(walk(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return any(walk(v) for v in x)
        return False
    return walk(row.get("bind"))


def _hidden(row):
    """True when a behaviour row names or binds an element another room's RoomView shows as hidden (its name starts with HIDDEN)."""
    def walk(x):
        if isinstance(x, str):
            return x.startswith(HIDDEN)
        if isinstance(x, dict):
            return any(walk(v) for v in x.values())
        if isinstance(x, (list, tuple)):
            return any(walk(v) for v in x)
        return False
    return walk(row.get("name")) or walk(row.get("bind"))


def _world(model, data, rows, frames, fields, dropped, max_drop=200):
    """A World from the rows; a row the model cannot take is dropped (with the reason) and the rest retried."""
    from roboaide.behaviors import World
    rows = list(rows)
    for _ in range(max_drop):
        saved = _snap_all(model, data)
        try:
            return World(model, data, rows, frames=frames, fields=fields), rows
        except Exception as e:
            # a World that fails part way has already written to the shared model (a liquid field adds each container's water
            # to its vessel's mass when it is registered): put the model back before the retry, or every retry adds the water again
            # and the next World takes the inflated mass as the empty vessel's (e.g. S02's airpot went from 1.32 to 30.1 kg)
            _restore_all(model, data, saved)
            msg = f"{type(e).__name__}: {str(e)[:300]}"
            m = _WHO.search(str(e))
            names = [r.get("name") for r in rows]
            if not m or m.group(1) not in names:
                dropped.append(dict(name="*", reason=msg))
                return None, rows
            k = names.index(m.group(1))
            dropped.append(dict(name=rows[k].get("name"), type=rows[k].get("type"), reason=msg))
            rows.pop(k)
    return None, rows


def prime(world):
    """Initialize outputs without a physics step. The initial rocker alignment can repeat this pass."""
    from roboaide.behaviors.devices import PressFitPlug

    for beh, every, readers, writers, inp in world._order:
        for r, f in readers:
            inp[r] = f()
        if type(beh) is PressFitPlug:
            # The liquid controller needs the current seal, not a fictitious interval of load or rest.
            beh.refresh_seat(inp)
            continue
        out = beh.step(inp, world.dt * every)
        for r, v in (out or {}).items():
            writers[r](v)
    if world._idirty:
        world._flush_inertial()


STATE_MODEL = ("geom_contype", "geom_conaffinity", "geom_rgba", "body_contype", "body_conaffinity", "jnt_range", "jnt_limited",
               "jnt_stiffness", "qpos_spring", "dof_damping", "dof_frictionloss", "eq_data", "body_mass", "light_active", "light_diffuse")
STATE_DATA = ("qpos", "ctrl", "eq_active", "qfrc_applied")


def _snap(model, data):
    s = {}
    for k in STATE_MODEL:
        if hasattr(model, k):
            s["m." + k] = np.array(getattr(model, k)).copy()
    for k in STATE_DATA:
        s["d." + k] = np.array(getattr(data, k)).copy()
    return s


def _owner_bodies(model, key, idx):
    """Body ids owning changed entries of a state array."""
    arr = key.split(".", 1)[1]
    if arr.startswith("geom_"):
        return {int(model.geom_bodyid[i]) for i in idx}
    if arr.startswith("body_"):
        return set(int(i) for i in idx)
    if arr.startswith("jnt_") or arr == "qpos_spring" or arr == "qpos":
        out = set()
        for i in idx:
            if arr in ("qpos", "qpos_spring"):
                j = int(np.searchsorted(model.jnt_qposadr, i, side="right") - 1)
            else:
                j = int(i)
            out.add(int(model.jnt_bodyid[j]))
        return out
    if arr.startswith("dof_") or arr == "qfrc_applied":
        return {int(model.dof_bodyid[i]) for i in idx}
    if arr in ("eq_data", "eq_active"):
        return {"eq:" + (model.equality(int(i)).name or str(int(i))) for i in idx}
    if arr == "ctrl":
        return {int(model.jnt_bodyid[model.actuator_trnid[i, 0]]) for i in idx if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT}
    if arr.startswith("light_"):
        return {int(model.light_bodyid[i]) for i in idx}
    return set()


def changes(model, before, after):
    """{root body name: sorted changed arrays} between two snapshots."""
    out = {}
    for k, a in before.items():
        b = after[k]
        if a.shape != b.shape:
            continue
        diff = np.abs(a.astype(float) - b.astype(float)) > 1e-9
        if diff.ndim > 1:
            diff = diff.reshape(diff.shape[0], -1).any(axis=1)
        idx = np.nonzero(diff)[0]
        if not len(idx):
            continue
        for bid in _owner_bodies(model, k, idx):
            root = bid if isinstance(bid, str) else (model.body(int(model.body_rootid[bid])).name or "world")
            out.setdefault(root, set()).add(k)
    return {r: sorted(v) for r, v in sorted(out.items())}


def attach(model, data, locs, ctx, rooms=("s01", "s02", "s03", "s04", "s05", "s06")):
    """Build the Worlds (per room and the home-level one) and prime them. Returns (worlds, meta).
    The Worlds' full mj_setConst flushes run once, right before the last mj_forward (roboaide.behaviors.core.batched_flushes),
    instead of once per World."""
    from roboaide.behaviors.core import batched_flushes
    with batched_flushes(True) as batch:
        worlds, meta = _attach(model, data, locs, ctx, rooms, batch)
    if batch.enabled:
        meta.setdefault("home", dict(rows=0, dropped=[], skipped=[]))["batched_setconst"] = dict(calls=batch.calls)
    return worlds, meta


def _attach(model, data, locs, ctx, rooms, batch):
    import roboaide.behaviors.library  # noqa: F401  every library behaviour type registered (asset templates use them)
    from roboaide.behaviors import devices
    worlds, meta = {}, {}
    mujoco.mj_forward(model, data)
    # The bedroom phone owns its calibrated spring. Give the shared call system
    # a read-only sensor on the same key, as for the two bathroom pull cords.
    sos = "keypad_phone_key_sos"
    phone = "s01" in rooms and mujoco.mj_name2id(model, O.mjOBJ_JOINT, sos) >= 0
    call_rows = devices.bindings_call_system(
        model, indicators=("head_unit_call_led", "corridor_door_light") if "s01" in rooms else (),
        cords=("s04/cord_wc", "s04/cord_shower"),
        extra_calls={"phone_sos": f"{sos}.pressed"} if phone else None)
    if ctx.get('practice') is not None:
        # Replace, never parallel, the ordinary receiver in explicitly isolated scenes only.
        from .practice import bind
        bind(call_rows, ctx['practice'])
    if phone:
        call_rows.insert(0, (dict(name=sos, type="SpringReturnButton", bind=dict(joint=sos)), []))
    bath_switch = None
    # The two local cord signals remain readable in bathroom controllers.
    # They have no physical outputs. Their global readers are also read-only.
    call_joints = {j for _, js in call_rows for j in js if j not in ("s04/cord_wc_pull", "s04/cord_shower_pull")}
    shared_bound = {}                                                        # shell fixture joint -> the room that binds it
    for r in rooms:
        info = meta.setdefault(r, dict(rows=0, dropped=[], skipped=[]))
        if r != "s01" and r not in locs:
            info["skipped"].append("room not attached")
            continue
        before = _snap(model, data)
        try:
            if r == "s01":
                B, FR, FL = ROOM_MAKE[r](model, data, {}, ctx)
            else:
                sh = shared_fixtures(r)
                view = RoomView(model, f"{r}/", sh)
                with patched():
                    B, FR, FL = ROOM_MAKE[r](view, DataView(data, f"{r}/", sh), locs[r], ctx)
                B, FR, FL = prefix_rows(B, FR, FL, room_names(model, f"{r}/"), f"{r}/")
        except Exception as e:
            info["error"] = f"{type(e).__name__}: {str(e)[:400]}"
            continue
        # The bath and bedroom plates switch the same circuit. Bind both rockers
        # beside the bathroom lamps so Lamp sees both sides of the XOR, with only
        # one writer for each spring. The bedroom plate has no other consumers.
        if r == "s01" and "s04" in rooms and "s04" in locs:
            bath_switch = next((row for row in B if row["name"] == "switch_bath"), None)
            if bath_switch:
                B.remove(bath_switch)
        if r == "s04" and bath_switch:
            B.insert(0, bath_switch)
            for row in B:
                if row["type"] == "Lamp" and "s04/bath_main_switch.on" in row["bind"].get("switch", ()):
                    row["bind"]["switch"].append("switch_bath.on")
        keep = []
        door_pfx = _bath_door_prefix()
        for row in B:                                                        # the home-wide call system replaces the per-room ones
            if r == "s01" and door_pfx != "bath_door_" and _binds_prefix(row, "bath_door_"):
                # S01's slider rows (door_bath Latch, door_bath_lock) when S04's own door is the bath door (rooms.bath_door_owner):
                # S04's bindings run it under s04/ (door_bath, door_bath_lock on bath_door_privacy)
                info["skipped"].append(f"{row.get('name')} ({row.get('type')}): the bath door is S04's in home mode ({door_pfx}*)")
                continue
            # The foyer window shares its shell joints. Its room-local mesh names
            # coincide with the handle joints. Leave these detents to the generic
            # shell window pass below, preserving the public win_* identifiers.
            if r == "s03" and row.get("type") == "StopDetent" and row["name"].startswith("s03/win_s03_foyer_"):
                info["skipped"].append(f"{row['name']} (StopDetent): shell window control")
                continue
            mine = {t for t in _strings(row.get("bind")) if t.startswith("shell_")}
            taken = sorted(t for t in mine if t in shared_bound and shared_bound[t] != r)
            if taken:                                                        # a shell fixture another room already binds (the opening's two sides)
                info["skipped"].append(f"{row.get('name')} ({row.get('type')}): {taken[0]} bound by {shared_bound[taken[0]]} already")
                continue
            if _hidden(row):                                                 # bound to another room's element (seen through the RoomView)
                info["skipped"].append(f"{str(row.get('name')).lstrip(HIDDEN)} ({row.get('type')}): another room's element")
                continue
            if row.get("type") == "CallSystem" or (row.get("type") == "SpringReturnButton" and (row.get("bind") or {}).get("joint") in call_joints):
                info["skipped"].append(f"{row.get('name')} ({row.get('type')}): home-wide call system")
                continue
            keep.append(row)
        w, used = _world(model, data, keep, FR, FL, info["dropped"])
        if w is None:
            continue
        for row in used:
            for t in _strings(row.get("bind")):
                if t.startswith("shell_"):
                    shared_bound.setdefault(t, r)
        prime(w)
        mujoco.mj_forward(model, data)
        info.update(rows=len(used), changed=changes(model, before, _snap(model, data)),
                    visual={k: v for k, v in dict(w.visual_state).items()} if isinstance(getattr(w, "visual_state", None), dict) else {})
        worlds[r] = w
    parked = park_twin_caps(model, data, worlds)
    if parked:
        meta.setdefault("home", dict(rows=0, dropped=[], skipped=[]))["parked_twin_caps"] = parked
    info = meta.setdefault("home", dict(rows=0, dropped=[], skipped=[]))
    before = _snap(model, data)
    rows = [b for b, _ in call_rows]
    sashes = tuple("_" + j for j, kind in devices.WINDOW_PARTS if kind == "sash")   # a window has a sash (a microwave's "_stop" is not one)
    prefixes = sorted({model.joint(i).name[:-len(s)] for i in range(model.njnt) for s in sashes if model.joint(i).name.endswith(s)})
    bound = {n.split("/", 1)[-1] for wn, w_ in worlds.items() for n in w_.behaviors}      # rows the rooms already bind (once only)

    def _targets(v):
        if isinstance(v, dict):
            return {x for y in v.values() for x in _targets(y)}
        if isinstance(v, (list, tuple)):
            return {x for y in v for x in _targets(y)}
        return {v} if isinstance(v, str) else set()
    bound_targets = {t for w_ in worlds.values() for beh in w_.behaviors.values() for t in _targets(beh._bind)}
    for P in prefixes:
        name = P[len("shell_"):] if P.startswith("shell_") else P        # the window's opening id, as S05 names it (win_s05_s_handle0)
        try:
            new = [b for b, _ in devices.bindings_window(model, P, name=name)]
            dup = [b["name"] for b in new if b["name"] in bound or _targets(b.get("bind", {})) & bound_targets]
            if dup:
                info["skipped"].append(f"{P}: bound by its room already ({len(dup)} rows)")
                new = [b for b in new if b["name"] not in dup]
            rows += new
        except Exception as e:
            info["dropped"].append(dict(name=P, reason=f"bindings_window: {type(e).__name__}: {str(e)[:200]}"))
    w, used = _world(model, data, rows, {}, {}, info["dropped"])
    if w is not None:
        prime(w)
        batch.flush()
        mujoco.mj_forward(model, data)
        info.update(rows=len(used), windows=prefixes, call_keys=len(call_rows), changed=changes(model, before, _snap(model, data)))
        worlds["home"] = w
    return worlds, meta


def _resolve_trees(w, beh):
    """The kinematic trees a behaviour reads and writes, or None when it must step every time (a time or observable input, an input
    target that cannot be told). Visual outputs are look names, not bodies, and do not count."""
    from roboaide.behaviors.core import OUT_VIS
    m, J = w.model, mujoco.mjtObj
    # Remote signals are outside the kinematic tree. A command can arrive
    # between two timer deadlines even while the receiver is stationary.
    # A tree alone cannot prove that a constraint input is unchanged.
    if "signal" in getattr(beh, "fields", ()) or any(p.kind in ("time", "observable", "constraint_force") for p in beh.inputs.values()):
        return None
    trees = set()

    def bodies(name):
        if not isinstance(name, str):
            return None
        if name in w.frames:
            name = w.frames[name].get("body", name)
        for obj, conv in ((J.mjOBJ_BODY, lambda i: [i]), (J.mjOBJ_JOINT, lambda i: [int(m.jnt_bodyid[i])]),
                          (J.mjOBJ_GEOM, lambda i: [int(m.geom_bodyid[i])]), (J.mjOBJ_SITE, lambda i: [int(m.site_bodyid[i])]),
                          (J.mjOBJ_ACTUATOR, lambda i: [int(m.jnt_bodyid[m.actuator_trnid[i, 0]])]
                           if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT else None),
                          (J.mjOBJ_EQUALITY, lambda i: [b for b in (int(m.eq_obj1id[i]), int(m.eq_obj2id[i])) if b >= 0]
                           if m.eq_type[i] in (mujoco.mjtEq.mjEQ_WELD, mujoco.mjtEq.mjEQ_CONNECT) and m.eq_objtype[i] == J.mjOBJ_BODY
                           else [int(m.jnt_bodyid[j]) for j in (int(m.eq_obj1id[i]), int(m.eq_obj2id[i])) if j >= 0]
                           if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT else None)):
            i = mujoco.mj_name2id(m, obj, name)
            if i >= 0:
                return conv(i)
        return None

    def walk(v, required):
        if isinstance(v, dict):
            return all(walk(x, required) for x in v.values())
        if isinstance(v, (list, tuple)):
            return all(walk(x, required) for x in v)
        bs = bodies(v)
        if bs is None:
            return not required
        trees.update(int(m.body_treeid[b]) for b in bs if m.body_treeid[b] >= 0)
        return True
    for role, v in beh._bind.items():
        port = beh.inputs.get(role) or beh.outputs.get(role)
        if port is None or port.kind in OUT_VIS:
            continue
        if not walk(v, required=role in beh.inputs):
            return None
    return tuple(sorted(trees)) or None


def _gates(w):
    g = getattr(w, "_home_gates", None)
    if g is None:
        g = [getattr(beh, "_weld_gate", None) or
             (_resolve_trees(w, beh), dict(dormant=False, external=getattr(beh, "_external_active", None)))
             for beh, *_ in w._order]
        w._home_gates = g
    return g


def park_twin_caps(model, data, worlds):
    """Every ThreadedCap's free twin cap parked at its jointed cap's pose (roboaide.behaviors.core.park_body: collision and display off,
    large damping), as S01's park_twins does for S01 at build. Without it the primed behaviour switches the twin's collision off and the
    twin falls through the floor (S02's and S04's twins moved 490 m in a stress run). A ThreadedCap restores the recorded values when
    it releases the cap. The behaviour's own parking pose (ThreadedCap.parked, written as free_qpos on every engaged step) is set to the
    same pose, so the build state is the state the first step keeps. Returns the parked bodies."""
    from roboaide.behaviors.core import park_body
    out = []
    mujoco.mj_kinematics(model, data)
    for w in worlds.values():
        for beh, *_ in w._order:
            if type(beh).__name__ != "ThreadedCap":
                continue
            bd = beh._bind
            cap = mujoco.mj_name2id(model, O.mjOBJ_BODY, bd.get("cap", ""))
            free = bd.get("free_collide") or bd.get("free")
            if not free or mujoco.mj_name2id(model, O.mjOBJ_BODY, free) < 0:
                continue
            q = np.concatenate([data.xpos[cap], data.xquat[cap]]) if cap >= 0 else None
            park_body(model, data, free, qpos=q)
            if q is not None and hasattr(beh, "parked"):   # the cap proxy: the ThreadedCap writes free_qpos=parked on every engaged step;
                beh.parked = [float(x) for x in q]           # parked was read at its setup (the twin's layout pose), so the twin jumped there
                                                             # on the first step (S02's sesame-oil twin 115 mm, 7 others 1-7 mm)
            out.append(free)
    mujoco.mj_forward(model, data)
    return out


def step(worlds):
    """After each physics step: every World's behaviours, as World.step (same order, `every`, wake handling, fields, masses), except
    that a behaviour whose trees (what it reads and writes) are all asleep, and whose state did not change on its last step, is not
    stepped until one of those trees wakes: its inputs cannot change and it has nothing left to do (the full step of ~700
    behaviours cost 420 ms per physics step). A bound weld also checks its recorded forces and external state. Other behaviours
    with a time or observable input, or targets that cannot be told, always step."""
    import copy

    from roboaide import acceleration
    from roboaide.behaviors.core import World
    from roboaide.behaviors.fields import ClockField, SignalField
    from roboaide.physics.contacts import Contacts

    # A stock clock or signal rotation cannot change the physics snapshot.
    # Carry a successful check only between consecutive stock worlds on
    # the very same model and data. No scope survives a call to step().
    checked = None
    dispatch = acceleration.current()
    for w in worlds.values():
        w.k = k = w.k + 1
        dt, awake = w.dt, w.data.tree_awake
        # Only the check is shared. Each force is still read at its scheduled point.
        cs = Contacts.of(w.model, w.data)
        previous = cs._scope
        cs._scope, cs._held = True, checked is cs and type(w) is World
        try:
            if dispatch is not None:
                plan = getattr(w, "_dispatch_plan", None)
                if plan is None:
                    w._dispatch_plan = plan = dispatch.Plan(w, _gates(w))
                plan.run(w, _gates(w), cs)
            else:
                for (beh, every, readers, writers, inp), (trees, st) in zip(w._order, _gates(w)):
                    if k % every:
                        continue
                    cand = False
                    if trees is not None:
                        if any(awake[t] for t in trees) or (st.get("external") and st["external"]()):
                            st["dormant"] = False
                        elif st["dormant"]:
                            continue
                        else:
                            cand = True
                    before = copy.deepcopy(beh.s) if cand else None
                    for r, f in readers:
                        inp[r] = f()
                    out = beh.step(inp, dt * every)
                    if out:
                        cs._scope = cs._held = False
                        for r, v in out.items():
                            writers[r](v)
                        cs._scope = True
                    if cand and beh.s == before:
                        st["dormant"] = True
            checked = cs if cs._held and type(w) is World and dispatch is not None else None
        finally:
            cs._scope, cs._held = previous, False
        if w._wake:
            checked = None
            w._do_wake()
        t = w.data.time
        for f in w._fsteps:
            if k % f.every == 0:
                if type(f) not in (ClockField, SignalField) or "step" in vars(f):
                    checked = None
                f.step(t, dt * f.every)
        if w._idirty and w.inertial_due():                 # core: deferred while every changed body sleeps
            checked = None
            w._flush_inertial()
        if w._wake:
            checked = None
            w._do_wake()
