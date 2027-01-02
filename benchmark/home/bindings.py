"""The rooms' behaviours on the built home model.

Each room's own binding function (the one its adapter calls) runs against a RoomView of the home model: the room's names without its
"<room>/" prefix, every other room hidden, so the room code finds exactly what it finds in room mode (its objects and the shell's
devices placed for it, which the home shell names "<room>/<instance>"). The binding rows it returns are then prefixed (every string that
is a name of that room, every frame key) and one robocare.behaviors.World per room is built on the real home model. S01 keeps its own
names and binds on the home model directly. A home-level World holds the shared bindings: the home-wide call system
(devices.bindings_call_system, replacing the rooms' CallSystems) and every window's locks (devices.bindings_window).

Each room owns its binding entry point. A row the home model cannot take is dropped and listed
(meta["behaviours"][room]["dropped"]) for its room.

prime(): every behaviour's outputs once (setup's static outputs are written when a World is built; step outputs such as a closed umbrella's
canopy panels switched off are written here), so the built state is what an adapter's first step gives. The Worlds stay on the build
result (H["worlds"]): an adapter steps them (World.step after each physics step) instead of rebuilding them."""

import re
from copy import deepcopy

import mujoco
import numpy as np

from robocare import acceleration
from robocare.physics.contacts import Contacts
from robocare.room_view import HIDDEN, index_rooms

O = mujoco.mjtObj


def shared_fixtures(room):
    """The shell fixture instances a room's code may bind in home mode: shell_<id> of every opening and window of home.json that
    touches the room (S03 reads the entry door, door_s05/s06, the kitchen opening and the balcony slider; the intercom drives the
    entry door's latch). In room mode these are the room's own shell rows; in home mode the shell places them once, unprefixed."""
    from benchmark.common import load_home

    home = load_home()
    return tuple(
        sorted(
            "shell_" + o["id"]
            for o in home["openings"] + home["windows"]
            if room in (o.get("between") or []) or o.get("room") == room
        )
    )


def prefix_rows(rows, frames, fields, names, prefix):
    """The room's binding rows, frames and fields with local references prefixed. Dict keys stay (roles, labels), except
    the frames' own keys. The behaviour names, references to them ('behaviour.key' observables) and the targets of visual outputs (look
    names: emission, visible, image, text, value) are prefixed too, so the home's visual timeline keys are per room (S01 and
    S05 both have lamp_bedside_bulb)."""
    from robocare.behaviors.core import OUT_VIS, TYPES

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
            return type(x)(f(v) for v in x)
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

    # Only references cross the room boundary. Enum values, channel names and
    # field-local zones stay local even if a new device happens to share a name.
    def params(row):
        references = getattr(TYPES.get(row["type"]), "name_params", ())
        return {k: f(v) if k in references else deepcopy(v) for k, v in row.get("params", {}).items()}

    rows = [dict(r, name=prefix + r["name"], bind=bind(r), params=params(r)) for r in rows]
    frames = {prefix + k: dict(v, body=f(v["body"])) for k, v in (frames or {}).items()}
    return rows, frames, deepcopy(fields or {})


def _room_bindings(room, model, data, loc, ctx):
    from importlib import import_module

    local = dict(
        home=True,
        time=ctx.get("time", "day"),
        lights=ctx.get("lights"),
        light_names=loc.get("light_names"),
        wiring=(ctx.get("wiring") or {}).get(room),
        opening=(ctx.get("openings") or {}).get(room, {}).get("opening", "wheelchair"),
    )
    from benchmark.objects import connect

    return connect(import_module(f"benchmark.{room}.bindings"), model, data, loc, local)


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
    from robocare.behaviors import World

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


# Only general illumination belongs to the daytime preset. Tank and
# projector buttons, door contacts, indicators and night lights retain
# their own logic. The transferred service initializes its own room.
_DAY_BUTTONS = frozenset(
    {
        "lamp_bedside_bulb",
        "floor_lamp_bulb",
        "s02/niche_led",
        "s03/pendant_main",
        "s03/reading_lamp",
        "s03/side_lamp_shade",
        "s05/desk_lamp_bulb",
        "s05/lamp_bedside_bulb",
    }
)


def _opening_lamp(row, room, ctx):
    if (
        row.get("type") != "Lamp"
        or ctx.get("lights") != "all_on"
        or ctx.get("time") != "day"
        or ctx.get("service_room") == room
    ):
        return row
    bind = row["bind"]
    if "button" not in bind or bind.get("light") not in _DAY_BUTTONS:
        return row
    # Start the physical latch at level one before the first indicator
    # and field pass. Subsequent presses still go through Lamp.step.
    return dict(row, params={**(row.get("params") or {}), "initial_on": True})


def prime(world):
    """Initialize outputs without a physics step. The initial rocker alignment can repeat this pass."""
    from robocare.behaviors.devices import PressFitPlug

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


STATE_MODEL = (
    "geom_contype",
    "geom_conaffinity",
    "geom_rgba",
    "body_contype",
    "body_conaffinity",
    "jnt_range",
    "jnt_limited",
    "jnt_stiffness",
    "qpos_spring",
    "dof_damping",
    "dof_frictionloss",
    "eq_data",
    "body_mass",
    "light_active",
    "light_diffuse",
)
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
        return {
            int(model.jnt_bodyid[model.actuator_trnid[i, 0]])
            for i in idx
            if model.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
        }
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
    The Worlds' full mj_setConst flushes run once, right before the last mj_forward (robocare.behaviors.core.batched_flushes),
    instead of once per World."""
    from robocare.behaviors.core import batched_flushes

    with batched_flushes(True) as batch:
        worlds, meta = _attach(model, data, locs, ctx, rooms, batch)
    if batch.enabled:
        meta.setdefault("home", dict(rows=0, dropped=[], skipped=[]))["batched_setconst"] = dict(calls=batch.calls)
    return worlds, meta


def _attach(model, data, locs, ctx, rooms, batch):
    import robocare.behaviors.library  # noqa: F401  every library behaviour type registered (asset templates use them)
    from robocare.behaviors import devices

    worlds, meta = {}, {}
    mujoco.mj_forward(model, data)
    # The bedroom phone owns its calibrated spring. Give the shared call system
    # a read-only sensor on the same key, as for the two bathroom pull cords.
    sos = "keypad_phone_key_sos"
    phone = "s01" in rooms and mujoco.mj_name2id(model, O.mjOBJ_JOINT, sos) >= 0
    # New pendants own their local springs. Only authored call stations
    # participate in the shared building circuit.
    independent = set(ctx.get("base", {}).get("instances", ()))
    for room, scene in locs.items():
        independent.update(f"{room}/{name}" for name in scene.get("instances", ()))
    call_rows = devices.bindings_call_system(
        model,
        indicators=("head_unit_call_led", "corridor_door_light") if "s01" in rooms else (),
        cords=("s04/cord_wc", "s04/cord_shower"),
        exclude=independent,
        extra_calls={"phone_sos": f"{sos}.pressed"} if phone else None,
    )
    if ctx.get("practice") is not None:
        # Replace, never parallel, the ordinary receiver in explicitly isolated scenes only.
        from .practice import bind

        bind(call_rows, ctx["practice"])
    if phone:
        call_rows.insert(0, (dict(name=sos, type="SpringReturnButton", bind=dict(joint=sos)), []))
    bath_switch = None
    # The two local cord signals remain readable in bathroom controllers.
    # They have no physical outputs. Their global readers are also read-only.
    call_joints = {j for _, js in call_rows for j in js if j not in ("s04/cord_wc_pull", "s04/cord_shower_pull")}
    views = index_rooms(model, {r: shared_fixtures(r) for r in rooms if r != "s01" and r in locs})
    shared_bound = {}  # shell fixture joint -> the room that binds it
    for r in rooms:
        info = meta.setdefault(r, dict(rows=0, dropped=[], skipped=[]))
        if r != "s01" and r not in locs:
            info["skipped"].append("room not attached")
            continue
        before = _snap(model, data)
        try:
            if r == "s01":
                B, FR, FL = _room_bindings(r, model, data, ctx.get("base", {}), ctx)
            else:
                view = views[r]
                B, FR, FL = _room_bindings(r, view, view.data_view(data), locs[r], ctx)
                B, FR, FL = prefix_rows(B, FR, FL, view.binding_names, view.prefix)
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
        for row in B:  # the home-wide call system replaces the per-room ones
            if r == "s01" and _binds_prefix(row, "bath_door_"):
                # Only S04 controls the shared leaf, lever and privacy latch.
                info["skipped"].append(f"{row.get('name')} ({row.get('type')}): shared bathroom door belongs to S04")
                continue
            if r == "s04" and "s01" in worlds and row["type"] == "PinLock" and _binds_prefix(row, "wheelchair_"):
                # A second lock would learn the first lock's narrowed limits as its full travel.
                info["skipped"].append(f"{row['name']} (PinLock): shared wheelchair belongs to S01")
                continue
            # The foyer window shares its shell joints. Its room-local mesh names
            # coincide with the handle joints. Leave these detents to the generic
            # shell window pass below, preserving the public win_* identifiers.
            if r == "s03" and row.get("type") == "StopDetent" and row["name"].startswith("s03/win_s03_foyer_"):
                info["skipped"].append(f"{row['name']} (StopDetent): shell window control")
                continue
            mine = {t for t in _strings(row.get("bind")) if t.startswith("shell_")}
            taken = sorted(t for t in mine if t in shared_bound and shared_bound[t] != r)
            if taken:  # a shell fixture another room already binds (the opening's two sides)
                info["skipped"].append(
                    f"{row.get('name')} ({row.get('type')}): {taken[0]} bound by {shared_bound[taken[0]]} already"
                )
                continue
            if _hidden(row):  # bound to another room's element (seen through the RoomView)
                info["skipped"].append(
                    f"{str(row.get('name')).lstrip(HIDDEN)} ({row.get('type')}): another room's element"
                )
                continue
            if row.get("type") == "CallSystem" or (
                row.get("type") == "SpringReturnButton" and (row.get("bind") or {}).get("joint") in call_joints
            ):
                info["skipped"].append(f"{row.get('name')} ({row.get('type')}): home-wide call system")
                continue
            keep.append(_opening_lamp(row, r, ctx))
        w, used = _world(model, data, keep, FR, FL, info["dropped"])
        if w is None:
            continue
        for row in used:
            for t in _strings(row.get("bind")):
                if t.startswith("shell_"):
                    shared_bound.setdefault(t, r)
        prime(w)
        mujoco.mj_forward(model, data)
        info.update(
            rows=len(used),
            changed=changes(model, before, _snap(model, data)),
            visual={k: v for k, v in dict(w.visual_state).items()}
            if isinstance(getattr(w, "visual_state", None), dict)
            else {},
        )
        worlds[r] = w
    parked = park_twin_caps(model, data, worlds)
    if parked:
        meta.setdefault("home", dict(rows=0, dropped=[], skipped=[]))["parked_twin_caps"] = parked
    info = meta.setdefault("home", dict(rows=0, dropped=[], skipped=[]))
    before = _snap(model, data)
    rows = [b for b, _ in call_rows]
    sashes = tuple(
        "_" + j for j, kind in devices.WINDOW_PARTS if kind == "sash"
    )  # a window has a sash (a microwave's "_stop" is not one)
    prefixes = sorted(
        {model.joint(i).name[: -len(s)] for i in range(model.njnt) for s in sashes if model.joint(i).name.endswith(s)}
    )
    bound = {
        n.split("/", 1)[-1] for wn, w_ in worlds.items() for n in w_.behaviors
    }  # rows the rooms already bind (once only)

    def _targets(v):
        if isinstance(v, dict):
            return {x for y in v.values() for x in _targets(y)}
        if isinstance(v, (list, tuple)):
            return {x for y in v for x in _targets(y)}
        return {v} if isinstance(v, str) else set()

    bound_targets = {t for w_ in worlds.values() for beh in w_.behaviors.values() for t in _targets(beh._bind)}
    for P in prefixes:
        name = (
            P[len("shell_") :] if P.startswith("shell_") else P
        )  # the window's opening id, as S05 names it (win_s05_s_handle0)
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
        info.update(
            rows=len(used),
            windows=prefixes,
            call_keys=len(call_rows),
            changed=changes(model, before, _snap(model, data)),
        )
        worlds["home"] = w
    return worlds, meta


def _resolve_trees(w, beh):
    """The kinematic trees a behaviour reads and writes, or None when it must step every time (a time or observable input, an input
    target that cannot be told). Visual outputs are look names, not bodies, and do not count."""
    from robocare.behaviors.core import OUT_VIS

    # A local subscription already handles inactivity. Tree sleep must not
    # veto an explicit wake (for example, a stationary oven still heating).
    if getattr(beh, "_ready", None) is not None:
        return None
    m, J = w.model, mujoco.mjtObj
    # Remote signals are outside the kinematic tree. A command can arrive
    # between two timer deadlines even while the receiver is stationary.
    # A tree alone cannot prove that a constraint input is unchanged.
    if "signal" in getattr(beh, "fields", ()) or any(
        p.kind in ("time", "observable", "constraint_force") for p in beh.inputs.values()
    ):
        return None
    trees = set()

    def bodies(name):
        if not isinstance(name, str):
            return None
        if name in w.frames:
            name = w.frames[name].get("body", name)
        for obj, conv in (
            (J.mjOBJ_BODY, lambda i: [i]),
            (J.mjOBJ_JOINT, lambda i: [int(m.jnt_bodyid[i])]),
            (J.mjOBJ_GEOM, lambda i: [int(m.geom_bodyid[i])]),
            (J.mjOBJ_SITE, lambda i: [int(m.site_bodyid[i])]),
            (
                J.mjOBJ_ACTUATOR,
                lambda i: (
                    [int(m.jnt_bodyid[m.actuator_trnid[i, 0]])]
                    if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT
                    else None
                ),
            ),
            (
                J.mjOBJ_EQUALITY,
                lambda i: (
                    [b for b in (int(m.eq_obj1id[i]), int(m.eq_obj2id[i])) if b >= 0]
                    if m.eq_type[i] in (mujoco.mjtEq.mjEQ_WELD, mujoco.mjtEq.mjEQ_CONNECT)
                    and m.eq_objtype[i] == J.mjOBJ_BODY
                    else [int(m.jnt_bodyid[j]) for j in (int(m.eq_obj1id[i]), int(m.eq_obj2id[i])) if j >= 0]
                    if m.eq_type[i] == mujoco.mjtEq.mjEQ_JOINT
                    else None
                ),
            ),
        ):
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
        g = [
            getattr(beh, "_weld_gate", None)
            or (_resolve_trees(w, beh), dict(dormant=False, external=getattr(beh, "_external_active", None)))
            for beh, *_ in w._order
        ]
        w._home_gates = g
    return g


def park_twin_caps(model, data, worlds):
    """Every ThreadedCap's free twin cap parked at its jointed cap's pose (robocare.behaviors.core.park_body: collision and display off,
    large damping), as S01's park_twins does for S01 at build. Without it the primed behaviour switches the twin's collision off and the
    twin falls through the floor (S02's and S04's twins moved 490 m in a stress run). A ThreadedCap restores the recorded values when
    it releases the cap. The behaviour's own parking pose (ThreadedCap.parked, written as free_qpos on every engaged step) is set to the
    same pose, so the build state is the state the first step keeps. Returns the parked bodies."""
    from robocare.behaviors.core import park_body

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
            if q is not None and hasattr(
                beh, "parked"
            ):  # the cap proxy: the ThreadedCap writes free_qpos=parked on every engaged step;
                beh.parked = [
                    float(x) for x in q
                ]  # parked was read at its setup (the twin's layout pose), so the twin jumped there
                # on the first step (S02's sesame-oil twin 115 mm, 7 others 1-7 mm)
            out.append(free)
    mujoco.mj_forward(model, data)
    return out


def step(worlds):
    """After each physics step: every World's behaviours, as World.step (same order, `every`, wake handling, fields, masses), except
    that a behaviour whose trees (what it reads and writes) are all asleep, and whose state did not change on its last step, is not
    stepped until one of those trees wakes. A bound weld also checks its recorded forces and external state. Other behaviours
    with a time or observable input, or targets that cannot be told, always step."""
    from robocare.behaviors.core import World, finish_step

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
                gates = _gates(w)
                if plan is None:
                    w._dispatch_plan = plan = dispatch.Plan(w, gates)
                plan.run(w, gates, cs)
            else:
                for (beh, every, readers, writers, inp), (trees, st) in zip(w._order, _gates(w)):
                    if k % every or ((ready := getattr(beh, "_ready", None)) is not None and not ready()):
                        continue
                    cand = False
                    if trees is not None:
                        if any(awake[t] for t in trees) or (st.get("external") and st["external"]()):
                            st["dormant"] = False
                        elif st["dormant"]:
                            continue
                        else:
                            cand = True
                    before = deepcopy(beh.s) if cand else None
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
        checked = finish_step(w, k, dt, checked)
