"""Home mode: the whole apartment as one MuJoCo model and one render look (docs/home-mode.md).

    PYTHONPATH=. .runtime/venv/bin/python -m benchmark.home.room --mode home [--time day|evening|night] [--rooms s02 s03 ...] [--json out.json]

    from benchmark.home import room as build
    H = build.build(time="day")      # dict(model, data, look, cameras, meta)

Assembly:
- the base is S01 exactly as its own build() makes it (its names, its frame = the home frame, its room_shell, door and window), plus the
  shell of home mode (benchmark/home/shell, mode "home") and the home's review cameras (benchmark/home/data/cameras.json);
- every other room is built in its local frame by its own builder without its stand-in enclosure (benchmark/composition.py), compiled
  alone as a check, and attached with MjSpec.attach(prefix="<room>/", frame at the room's origin): every body, joint, geom, site,
  equality, exclusion and actuator of the room is renamed "<room>/<name>" and placed in the home frame;
- the look: S01's (lights, targets, states; no projected backdrop), the shell fragment (kit textures, sky portals of every exterior glazed
  opening, the HDRI residential_garden at 200 deg as the infinite world), and every room's lamps, targets and textures in home names;
- opening state: the kitchen's glass stack open (home.json: normally open), each room's joint opening values (prefixed).
Full builds with behaviours require every room and the shared controllers. Partial room and geometry-only builds
retain diagnostics in meta without requiring a complete apartment.
"""

import argparse
import json
import os
import re
import time as _time

import mujoco
import numpy as np

from benchmark.common import ROLLING_BIT, enable_rolling_floor, load_home
from robocare import paths
from robocare.physics.model import compile_scene, scene_spec
from robocare.physics.serial_compile import compile_spec

from . import assembly as RM

HERE = os.path.dirname(os.path.realpath(__file__))
CAMERAS = os.path.join(HERE, "data", "cameras.json")
ORDER = ("s02", "s03", "s04", "s05", "s06")
from benchmark.composition import KITCHEN_STACK


def cameras():
    with open(CAMERAS, encoding="utf-8") as f:
        return json.load(f)["cameras"]


def _dedupe_assets(xml):
    """Keep the first asset element of each name (S01 and the shell both use some kit and pack objects)."""
    seen, out = set(), []
    for m in re.finditer(r"<(mesh|material|texture|hfield|skin)\b[^>]*?/>", xml):
        el = m.group(0)
        n = re.search(r'\bname="([^"]+)"', el)
        key = (m.group(1), n.group(1) if n else el)
        if key in seen:
            continue
        seen.add(key)
        out.append(el)
    return "".join(out)


def _room_selfcollide():
    """Every self-collision table the home's rows may need: the rooms', the fx assets' (benchmark/shared/data: rows of the merged fx
    assets, e.g. dosing_cap_laundry_liquid) and HOME's own (rows moved from the rooms, e.g. S03's skirting)."""
    out = []
    for r in tuple(ORDER) + ("shared", "home"):
        p = paths.room_data(r, "selfcollide.json")
        if os.path.exists(p):
            out.append(p)
    return out


ROBOT_KEYS = ("name", "pose", "prefix")


def robot_args(robot):
    """The robot argument of build() in its one normal form (plain data): dict(name, pose=(x, y, yaw) floats in metres
    and radians, prefix). A name alone means pose (0, 0, 0). Unknown keys are an error."""
    if isinstance(robot, str):
        robot = dict(name=robot)
    if not isinstance(robot, dict) or "name" not in robot:
        raise ValueError(f"robot: a robot name or dict(name, pose, prefix), got {robot!r}")
    bad = sorted(set(robot) - set(ROBOT_KEYS))
    if bad:
        raise ValueError(f"robot: unknown keys {bad} (known: {ROBOT_KEYS})")
    pose = tuple(float(v) for v in robot.get("pose", (0.0, 0.0, 0.0)))
    if len(pose) != 3:
        raise ValueError(f"robot pose must be (x, y, yaw), got {robot.get('pose')!r}")
    return dict(name=str(robot["name"]), pose=pose, prefix=str(robot.get("prefix", "robot/")))


def _require_complete_home(rooms, behaviours, meta, worlds):
    """Reject a partial simulation, not a deliberate room subset or geometry inspection."""
    if not behaviours or not set(ORDER).issubset(rooms):
        return
    errors = []
    for name in ("s01", *ORDER, "home"):
        if name != "home":
            room = meta["rooms"].get(name, {})
            if room.get("ok") is not True or room.get("error"):
                errors.append(f"{name}: {room.get('error') or 'room not attached'}")
            for error in room.get("device_state_errors", ()):
                errors.append(f"{name}: device state: {error}")
        info = meta["behaviours"].get(name, {})
        if info.get("error"):
            errors.append(f"{name}: {info['error']}")
        # Skipped bindings have another owner. Dropped bindings failed construction, even if a retry succeeded.
        for row in info.get("dropped", ()):
            errors.append(f"{name}: dropped {row['name']}: {row['reason']}")
        world = worlds.get(name)
        if world is None or not world.bindings or len(world.bindings) != info.get("rows"):
            errors.append(f"{name}: missing or incomplete behaviour world")
    if errors:
        raise RuntimeError("Incomplete HOME initialization: " + "; ".join(errors))


def build(
    time="day",
    rooms=ORDER,
    near_field=True,
    check_rooms=True,
    verbose=False,
    ceilings=True,
    ground=None,
    extra_spec=None,
    lamps=None,
    s01_state="lying",
    humans=(),
    openings=None,
    lights=None,
    people=None,
    behaviours=True,
    home_settled=True,
    plan_cut=None,
    settled=None,
    robot=None,
    practice=None,
    *,
    objects=(),
    _prewarm_cast=False,
    service_room=None,
):
    """ground: the garden's ground parameters (benchmark.home.shell.home.GROUND by default; randomized_ground(seed) for training).
    extra_spec: a function called with the home MjSpec just before compiling (e.g. robocare.robots.interface.attach for a robot).
    lamps: None (the lamps of `time`, the rooms' own presets) or a time ("evening"): `time`'s daylight with every lamp that time's
    presets switch on, in every room (the task openings' "all lights on by day").
    s01_state: S01's opening state (its rows and settled poses: lying | semi | edge | armchair | wheelchair).
    humans: people added to the base spec as S01's own build does (robocare.physics.model.scene_spec; S01 names, home frame), bound after
    the compile; the caller poses them (benchmark.s01.room.apply_state) and steps them (resident_stepper).
    openings: {room: opening keyword arguments of its builder (benchmark/home/assembly.py)}, e.g. {"s02": {"opening": "breakfast"}, "s05": {"posture": "desk"}}.
    lights: "all_on" = every room's task-opening preset with every light of its lights.json on (~90 % of openings, by day);
    meta["lights"][room] says which spec lights light (benchmark.composition.lights_check).
    people: the home's cast (benchmark/home/people.py): None (nobody), "default" (old person in S01, mother and baby
    in S06, child in S05) or {person: "<room>/<opening>[@<place>]"}; the old person in S01 sets s01_state. Result["people"].
    robot: a robot attached from a description in plain data:
    dict(name=<robocare.robots.interface.NAMES>, pose=(x, y, heading in radians), prefix="robot/") (robot_args() fills the defaults).
    Same as extra_spec=lambda spec: robocare.robots.interface.attach(spec, name, prefix, pose), at the same point (before
    extra_spec, if both are given). meta["robot"] = the normalised arguments."""
    from robocare.layout.rows import RowScene

    from . import people as PP
    from .shell import build as shell_build

    t0 = _time.time()
    rooms = tuple(rooms)
    plan = PP.resolve(people)
    s01_state = PP.s01_state(plan, s01_state)
    # Only the task adapter opts in, with its validated, nonempty cast. The child's generic
    # model loads before it reads a request. Keep every phenotype and scene write serial.
    deferred = False
    if _prewarm_cast and plan:
        from robocare.resident.body_model import prewarm_anny

        deferred = prewarm_anny()
    cast = None if deferred else PP.humans(plan)
    for r, kw in PP.room_openings(
        plan
    ).items():  # what the cast asks of a room's rows (S03: CLEAR where the old person goes)
        openings = dict(openings or {})
        openings[r] = dict(openings.get(r) or {}, **kw)
    humans = list(humans)
    home = load_home()
    meta = dict(mode="home", time=time, rooms={}, timing={})
    # ---- base: S01 as published + the shell + the home's cameras
    if plan_cut:
        ceilings = False
    from benchmark.objects import group

    additions = group(objects, ("s01", *rooms))
    s01 = RM.local(
        "s01",
        time,
        state=s01_state,
        lights=lights,
        plan_cut=plan_cut,
        objects=additions.get("s01"),
        **(openings or {}).get("s01", {}),
    )
    t1 = _time.time()
    sh = shell_build("home", near_field=near_field, ceilings=ceilings, ground=ground, plan_cut=plan_cut)
    S = RowScene(selfcollide=_room_selfcollide())
    for row in sh["rows"]:
        S.add(row)
    cams = cameras()
    for c in cams:
        S.add(
            dict(
                camera=c["name"],
                pos=c["pos"],
                target=c["target"],
                fovy=c.get("fovy", 55),
                purpose=c.get("purpose", "review"),
            )
        )
    shell_s = _time.time() - t1
    if cast is None:
        cast = PP.humans(plan)
    humans.extend(h for _, h in cast)
    t2 = _time.time()
    base = dict(
        assets=_dedupe_assets(s01["scene"]["assets"] + S.mesh),
        world=s01["scene"]["world"] + S.world,
        contact=s01["scene"]["contact"] + S.contact,
        equality=s01["scene"]["equality"] + S.equality + PP.extra_equality(cast, plan),
        actuator=s01["scene"]["actuator"] + S.actuator,
    )
    for k in (
        "physics_rules",
        "physics_rules_names",
    ):  # S01's own rule switches, on S01's elements only (not the shell's)
        if s01["scene"].get(k):
            base[k] = s01["scene"][k]
    spec = scene_spec(base, list(humans))
    meta["rooms"]["s01"] = dict(
        ok=True, prefix="", origin=[0.0, 0.0], note="S01 as published (benchmark/s01/room.build), its own names"
    )
    meta["shell"] = {k: v for k, v in sh["meta"].items() if k not in ("footprint",)}
    meta["timing"].update(s01_build_s=round(t2 - t0 - shell_s, 2), shell_rows_s=round(shell_s, 2))
    # ---- the other rooms, each attached under its prefix at its origin
    locs = {}
    for r in rooms:
        R = home["rooms"][r]
        ox, oy = R["origin"]
        info = dict(prefix=f"{r}/", origin=[ox, oy], opening=dict((openings or {}).get(r) or {}))
        ta = _time.time()
        try:
            settings = dict((openings or {}).get(r) or {})
            if lights:
                settings["lights"] = lights
            loc = RM.local(r, time, plan_cut=plan_cut, objects=additions.get(r), **settings)
            if "error" in loc:
                raise RuntimeError(loc["error"])
            child = scene_spec(loc["scene"])
            if check_rooms:
                cm = compile_spec(child)
                info.update(nbody=int(cm.nbody), ngeom=int(cm.ngeom), njnt=int(cm.njnt))
                child = scene_spec(
                    loc["scene"]
                )  # a compiled spec cannot be attached again in every MuJoCo version: start fresh
            fr = spec.worldbody.add_frame(pos=[ox, oy, 0.0])
            spec.attach(child, prefix=f"{r}/", frame=fr)
            info.update(ok=True, gaps=loc.get("gaps", []), skipped=sorted(set(loc.get("skipped", []))))
            locs[r] = loc
        except Exception as e:
            info.update(ok=False, error=f"{type(e).__name__}: {str(e)[:600]}")
        info["build_s"] = round(_time.time() - ta, 2)
        meta["rooms"][r] = info
        if verbose:
            print(r, json.dumps({k: v for k, v in info.items() if k != "gaps"})[:400], flush=True)
    names = {b.name for b in spec.bodies}
    carried = []
    for r, loc in locs.items():
        for a, b in loc.get("home_excludes", []):
            if f"{r}/{a}" in names and b in names:
                e = spec.add_exclude()
                e.bodyname1, e.bodyname2 = f"{r}/{a}", b
                carried.append(f"{r}/{a}|{b}")
    meta["carried_excludes"] = carried
    if robot is not None:
        from robocare.robots import interface

        rb = robot_args(robot)
        interface.attach(spec, rb["name"], prefix=rb["prefix"], pose=rb["pose"])
        meta["robot"] = rb
    if extra_spec is not None:
        extra_spec(spec)
    t3 = _time.time()
    from robocare.physics import (
        drag,  # air drag: fillers for geomless massive bodies (no-op without fluid proxies)
    )

    drag.prepare_spec(spec)
    model = compile_scene(spec)
    meta["rolling_floors"] = rolling_floors(model)
    data = mujoco.MjData(model)
    for h in humans:
        h.bind(model, data)
    t4 = _time.time()
    meta["s01_state"] = s01_state
    _opening_state(model, data, locs, meta, s01_state=s01_state, time=time, lights=lights)
    mujoco.mj_forward(model, data)
    if (
        plan.get("old_person", (None,))[0] != "s01"
    ):  # S01 without him: S01's apply_state without the posing (his chair parked,
        _s01_room_state(model, data, s01_state, meta)  # brakes locked; commode legs, settled poses)
    if home_settled:  # the one home settle (benchmark/home/data/settled.json), on top of the rooms' poses
        own = ("s01",) if plan.get("old_person", (None,))[0] == "s01" else ()  # S01 with him: S01's own settled state
        meta["home_settled"] = apply_home_settled(model, data, path=settled, own=own)
        mujoco.mj_forward(model, data)
    placed = PP.place(model, data, plan, cast, home, meta) if cast else {}
    worlds = {}
    if behaviours:  # the rooms' behaviours on the home model, primed (benchmark/home/bindings.py)
        from benchmark.home import bindings as behaviors

        tb = _time.time()
        worlds, meta["behaviours"] = behaviors.attach(
            model,
            data,
            locs,
            dict(
                time=time,
                lights=lights,
                openings=openings,
                practice=practice,
                base=s01,
                service_room=service_room,
                wiring=(sh.get("meta") or {}).get("wiring"),
            ),
            rooms=("s01",) + tuple(rooms),
        )
        meta["timing"]["behaviours_s"] = round(_time.time() - tb, 2)
    _require_complete_home(rooms, behaviours, meta, worlds)
    meta["sleep_allowed"] = allow_sleep(model)
    look = _look(model, s01, sh, locs, home, time, shell_looks=S.looks)
    if plan_cut:
        look["plan_cut"] = float(
            plan_cut
        )  # assets without a plan variant (S01's shell, tall furniture) lose what is above
    if lamps and lamps != time:
        meta["lamps"] = _add_lamps(model, look, home, tuple(locs), lamps)
    meta["lights"] = {r: L.get("lights") for r, L in [("s01", s01)] + list(locs.items()) if L.get("lights")}
    if worlds:  # the rockers start on the side that lights each lamp as the look starts it
        from robocare.behaviors import switches

        from . import bindings as behaviors

        turned = {}
        for wn, w in worlds.items():
            t = switches.lamps_follow(w, model, data, lambda L: switches.look_lamp_state(look, L))
            if t:
                behaviors.prime(w)  # the lamps' outputs again, from the rockers as they are now
                turned[wn] = [r for r, _, _ in t]
        if turned:
            mujoco.mj_forward(model, data)
        meta["lamp_rockers_turned"] = turned
    meta["timing"].update(rooms_s=round(t3 - t2, 2), compile_s=round(t4 - t3, 2), total_s=round(_time.time() - t0, 2))
    meta["model"] = dict(
        nbody=int(model.nbody),
        ngeom=int(model.ngeom),
        njnt=int(model.njnt),
        nq=int(model.nq),
        nv=int(model.nv),
        neq=int(model.neq),
        nmesh=int(model.nmesh),
        nu=int(model.nu),
    )
    return dict(
        model=model,
        data=data,
        look=look,
        cameras={
            c["name"]: dict(
                pos=c["pos"],
                look_at=c["target"],
                fovy=c.get("fovy", 55),
                shift_x=c.get("shift_x", 0.0),
                shift_y=c.get("shift_y", 0.0),
                purpose=c.get("purpose", "review"),
                desc=c.get("desc", ""),
            )
            for c in cams
        },
        meta=meta,
        shell=sh,
        s01=s01,
        rooms=locs,
        room_cameras=room_cameras(home, ("s01",) + tuple(locs)),
        people=placed,
        worlds=worlds,
    )


def apply_home_settled(model, data, tol=1e-4, path=None, own=()):
    """benchmark/home/data/settled.json "default": {joint: [pose at build, settled pose]}; a pair is applied only while the body
    starts at its build pose (within tol), so a room's later change is never overridden. own: rooms whose own opening state replaced
    the home's (S01 with the old person in it: benchmark.s01.room.apply_state); their pairs that do not match count as own_state, not
    stale. Returns the counts of applied, stale, missing and room-specific entries."""
    # path (build(settled=...), --settled): another settled file, e.g. a replay of a run made before a re-settle
    p = path or paths.room_data("home", "settled.json")
    out = dict(applied=0, stale=0, missing=0, own_state=0)
    if not os.path.exists(p):
        return out
    for name, (q0, q1) in json.load(open(p, encoding="utf-8")).get("default", {}).items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            out["missing"] += 1
            continue
        a, n = model.jnt_qposadr[j], len(q0)  # free 7, ball 4, slide / hinge 1
        if float(np.max(np.abs(data.qpos[a : a + n] - np.asarray(q0)))) > tol:
            room = room_of_body(model, model.jnt_bodyid[j])
            out["own_state" if room in own else "stale"] += 1
            continue
        data.qpos[a : a + n] = q1
        nv = {7: 6, 4: 3, 1: 1}[n]
        data.qvel[model.jnt_dofadr[j] : model.jnt_dofadr[j] + nv] = 0.0
        out["applied"] += 1
    return out


def rolling_floors(model):
    """The floors the wheelchair's tyres roll on (S01 room.wheel_rolling gives its floor plane conaffinity 1 | 16 by matching the
    plane's text; in home mode rooms._s01 has already made that plane a box and the shell, S04's bath and the thresholds are other
    floors, so no floor had the bit and the chair stood on its 1 mm smaller hulls: physics audit F6 D1). Every colliding floor and
    threshold geom gets the rolling bit, found by name: S01's "floor", the shell's floors and thresholds, the rooms' own floor boxes
    ("<room>/floor..."). Returns the number of geoms changed."""
    n = 0
    for g in range(model.ngeom):
        name = model.geom(g).name
        base = name.split("/", 1)[1] if "/" in name else name
        if not (
            name == "floor"
            or name.startswith(("shell_floor_", "shell_threshold"))
            or (
                base != name
                and base.startswith("floor")
                and int(model.geom_type[g]) in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE)
            )
        ):
            continue
        if model.geom_conaffinity[g] & 1 and not model.geom_conaffinity[g] & ROLLING_BIT:
            enable_rolling_floor(model, g)
            n += 1
    return n


def _s01_room_state(model, data, state, meta=None):
    """benchmark.s01.room.apply_state for an S01 without the resident (he is in another room, or no cast): the bed of the state, his
    chair parked (brakes locked), set_state (commode legs, qpos0), the settled poses, the bed props on the quilt, the twins parked.
    Everything but posing him. (No plug welds: no appliance has cords or plugs.)"""
    from benchmark.s01 import room as s01room
    from benchmark.s01.bindings import park_twins

    _, _, bed = s01room.STATES[state]
    s01room.set_bed(model, data, {"height": s01room.BED_HEIGHT, **bed})
    s01room.set_wheelchair(model, data, state if state != "wheelchair" else "parked")
    s01room.set_state(model, data)
    ok, stale = s01room.apply_settled(model, data, state)
    if meta is not None:
        meta["rooms"]["s01"]["settled_joints"], meta["rooms"]["s01"]["settled_stale"] = int(ok), int(stale)
    if state in ("lying", "semi"):
        mujoco.mj_kinematics(model, data)
        s01room._seat_props_on_quilt(model, data)
    mujoco.mj_kinematics(model, data)
    park_twins(model, data)
    mujoco.mj_forward(model, data)


def allow_sleep(model):
    """Actuated trees that never read ctrl may sleep (a touch still wakes them), as the rooms do in their own builds:
      - every tree whose actuators are all passive (gainprm 0: door closers, slider pull-in springs, one-way dampers): the shell's
        front door and kitchen slider leaves, S01's door (robocare.physics.speed.passive_trees_may_sleep, the rooms' rule);
      - S04's parked suction grab bar (benchmark/s04/room.SLEEP_ALLOWED, prefixed).
    The engine keeps every actuated tree awake otherwise, and with it everything it touches. Returns {rule: trees changed}."""
    from robocare.physics import speed

    P = mujoco.mjtSleepPolicy
    out = dict(passive=speed.passive_trees_may_sleep(model), s04=0)
    try:
        from benchmark.s04 import room as s04room

        names = getattr(s04room, "SLEEP_ALLOWED", ())
    except Exception:
        names = ()
    for n in names:
        b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"s04/{n}")
        if b >= 0 and model.body_treeid[b] >= 0:
            model.tree_sleep_policy[model.body_treeid[b]] = int(P.mjSLEEP_ALLOWED)
            out["s04"] += 1
    return out


S01_REVIEW = (
    "overview",
    "se_corner",
    "bed",
    "tvwall",
    "wardrobe",
    "entry",
    "doors",
    "from_window",
)  # S01 has 20 camera rows, no purposes


def room_cameras(home=None, rooms=("s01",) + ORDER, purposes=("review",)):
    """Every room's own review cameras (the camera rows of benchmark/<room>/data/layout.json) in the home frame, named "<room>__<camera>" (a file name):
    a room's review sheet rendered in home mode. Robot-head rows are left out (they need the robot)."""
    home = home or load_home()
    out = {}
    for r in rooms:
        p = paths.room_data(r, "layout.json")
        if not os.path.exists(p):
            continue
        ox, oy = (0.0, 0.0) if r == "s01" else home["rooms"][r]["origin"]
        for row in json.load(open(p, encoding="utf-8"))["rows"]:
            n = row.get("camera")
            if not n or "robot" in n:
                continue
            purpose = row.get("purpose") or ("review" if r == "s01" and n in S01_REVIEW else "other")
            if purpose not in purposes:
                continue
            tgt = row.get("target", row.get("look_at"))
            out[f"{r}__{n}"] = dict(
                pos=[row["pos"][0] + ox, row["pos"][1] + oy, row["pos"][2]],
                look_at=[tgt[0] + ox, tgt[1] + oy, tgt[2]],
                fovy=float(row.get("fovy", 60.0)),
                shift_x=float(row.get("shift_x", 0.0)),
                shift_y=float(row.get("shift_y", 0.0)),
                purpose="review",
                room=r,
            )
    return out


def _add_lamps(model, look, home, rooms, lamps):
    """Every lamp that `lamps`'s presets switch on, added to a look of another time of day (lights, their glowing parts' targets and
    emission states); the sky, sun and exposure stay. Returns {room: number of lamps added}."""
    have = {L.get("name") for L in look.get("lights", [])}
    added = {}
    s01 = RM.local("s01", lamps)
    srcs = [("s01", s01.get("look") or {}, None)]
    for r in rooms:
        loc = RM.local(r, lamps)
        if "error" in loc:
            continue
        srcs.append((r, RM.prefix_look(loc.get("look") or {}, f"{r}/", tuple(home["rooms"][r]["origin"])), r))
    for r, L, _ in srcs:
        n = 0
        for li in L.get("lights", []):
            if (
                li.get("portal")
                or str(li.get("name", "")).startswith(("sky_portal", f"{r}/sky_portal"))
                or li.get("name") in have
            ):
                continue
            look.setdefault("lights", []).append(dict(li))
            have.add(li.get("name"))
            n += 1
        for k, v in (L.get("targets") or {}).items():
            look.setdefault("targets", {})[k] = v
        for k, v in (L.get("state0") or {}).items():
            if k.startswith("emission:"):
                look.setdefault("state0", {})[k] = v
        added[r] = n
    resolve_lights(model, look)
    return added


def _set(model, data, name, v):
    j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if j < 0:
        return False
    lo, hi = model.jnt_range[j]
    data.qpos[model.jnt_qposadr[j]] = hi if v == "hi" else lo if v == "lo" else float(v)
    return True


def _opening_state(model, data, locs, meta, s01_state="lying", *, time="day", lights=None):
    """The opening's joint values: the kitchen stack open; each room's opening joint values (hinges in degrees in the rooms' tables);
    settled free-body poses of a room (local frame) moved into the home frame."""
    import math

    import numpy as np

    from benchmark.composition import living_dimmer_defaults

    applied = {}
    # S01's settled poses are applied after its set_wheelchair / set_state (commode feet, brake and shoe joints), by _s01_room_state or,
    # with the resident in S01, by S01's apply_state. Applying them here first compared them against joints not yet set: "stale 10/4".
    defaults = {**KITCHEN_STACK, **living_dimmer_defaults(time, lights, prefix="s03/")}
    for jn, v in defaults.items():
        applied[jn] = _set(model, data, jn, v)
    for r, loc in locs.items():
        for jn, v in (loc.get("qinit") or {}).items():
            name = f"{r}/{jn}"
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if j >= 0:
                data.qpos[model.jnt_qposadr[j]] = (
                    math.radians(v) if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE) else v
                )
        if loc.get("devices") and loc.get(
            "device_module"
        ):  # the room's device opening states (S06 adapter.build_room: crib side and base, glider lock)
            import importlib

            dm = importlib.import_module(loc["device_module"])
            mujoco.mj_forward(model, data)
            done, failed = [], []
            for name, d in loc["devices"].items():
                mod = getattr(dm, d.get("kind", ""), None)
                if mod is None or not hasattr(mod, "set_state") or d.get("state") is None:
                    continue
                try:
                    mod.set_state(model, data, f"{r}/{name}", **d["state"])
                    done.append(name)
                except Exception as e:
                    failed.append(f"{name}: {str(e)[:80]}")
            meta["rooms"][r]["device_states"], meta["rooms"][r]["device_state_errors"] = done, failed
        st = loc.get("settled") or {}
        if st:
            ox, oy = meta["rooms"][r]["origin"]
            n = stale = 0
            for jn, q in st.items():
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{r}/{jn}")
                if j < 0:
                    continue
                free = int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
                a = model.jnt_qposadr[j]
                init = None
                if q and isinstance(
                    q[0], list
                ):  # [qpos when settled from, settled qpos] (S02, S04): used only while it still holds
                    init, q = list(q[0]), list(q[-1])
                else:
                    q = list(q) if isinstance(q, (list, tuple)) else [q]
                if free and len(q) == 7:
                    q[0] += ox
                    q[1] += oy
                    if init is not None and len(init) == 7:
                        init[0] += ox
                        init[1] += oy
                if init is not None and (
                    len(init) != len(q) or np.abs(model.qpos0[a : a + len(init)] - np.asarray(init, float)).max() > 1e-3
                ):
                    stale += 1
                    continue
                data.qpos[a : a + len(q)] = np.asarray(q, float)
                n += 1
            meta["rooms"][r]["settled_joints"], meta["rooms"][r]["settled_stale"] = n, stale
    meta["joint_defaults"] = applied


def _look(model, s01, sh, locs, home, time, shell_looks=()):
    """S01's look without its backdrop, the shell fragment (textures, portals, world HDRI), the shell's own fixture looks (kit windows,
    doors, sliders, plates, skirting runs: placed in the home frame, no prefix), the rooms' lamps, targets and textures."""
    import copy

    from .shell.look import merge

    look = copy.deepcopy(s01["look"])
    look = merge(
        look, sh["look"]
    )  # binds the shell's textures, drops the backdrop, sets the world HDRI; replaces S01's portal
    look["assets"] = list(look.get("assets", [])) + list(
        shell_looks
    )  # the shell's fixture rows: without them kit windows rendered as bare openings
    s01_portal = dict(
        name="sky_portal_win_s01_s",
        type="AREA",
        portal=True,
        pos=(0.0, -2.74, 1.55),
        dir=(0.0, 1.0, 0.0),
        size=(1.86, 1.30),
        power=1.0,
    )
    if time == "day":
        look["lights"].append(s01_portal)
    for r, loc in locs.items():
        ox, oy = home["rooms"][r]["origin"]
        L = RM.prefix_look(loc.get("look") or {}, f"{r}/", (ox, oy))
        look["assets"] = list(look.get("assets", [])) + L["assets"]
        look["lights"] = list(look.get("lights", [])) + L["lights"]
        look.setdefault("targets", {}).update(L["targets"])
        if "object_displays" in L:
            look.setdefault("object_displays", {}).update(L["object_displays"])
        look.setdefault("state0", {}).update(L["state0"])
        look.setdefault("textures", {}).update(L["textures"])
        look.setdefault("images", {}).update(L["images"])
        look["material_fx"] = list(look.get("material_fx", [])) + L["material_fx"]
        look["hidden"] = list(look.get("hidden", [])) + L["hidden"]
    resolve_lights(model, look)
    if time != "day":  # evening / night: portals do not help a dark sky
        look["lights"] = [l for l in look["lights"] if not l.get("portal")]
    return look


def resolve_lights(model, look):
    """A room light with a parent that is a body of the model is body-relative (the renderer parents it); otherwise its position is in
    the room's frame and moves by the room's offset."""
    for L in look.get("lights", []):
        off = L.pop("_offset", None)
        if off is None:
            continue
        if L.get("parent") and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, L["parent"]) >= 0:
            continue
        L.pop("parent", None)
        x, y, z = L["pos"]
        L["pos"] = (x + off[0], y + off[1], z)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="home", choices=["home"])
    ap.add_argument("--time", default="day", choices=["day", "evening", "night"])
    ap.add_argument("--rooms", nargs="*", default=list(ORDER))
    ap.add_argument("--json")
    ap.add_argument(
        "--settled", default=None, help="another home settled file (default benchmark/home/data/settled.json)"
    )
    ap.add_argument("--xml", help="write the compiled model as MJCF here")
    ap.add_argument(
        "--steps", type=int, default=0, help="step the model this many times and report ms/step (sleep off)"
    )
    a = ap.parse_args()
    H = build(time=a.time, rooms=tuple(a.rooms), verbose=True, settled=a.settled)
    meta = H["meta"]
    if a.steps:
        m, d = H["model"], H["data"]
        mujoco.mj_step(m, d)
        t = _time.time()
        for _ in range(a.steps):
            mujoco.mj_step(m, d)
        meta["step_ms"] = round(1000 * (_time.time() - t) / a.steps, 2)
    if a.xml:
        mujoco.mj_saveLastXML(a.xml, H["model"])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(meta, f, indent=1, default=str)
    print(
        json.dumps(
            dict(
                model=meta["model"],
                timing=meta["timing"],
                step_ms=meta.get("step_ms"),
                rooms={r: (v.get("ok"), v.get("error", "")[:200]) for r, v in meta["rooms"].items()},
            )
        )
    )


# ------------------------------------------------------------------------------------------------ per-opening active set (sleep only)
def room_of_body(model, b):
    """The room a body belongs to in home mode: its root's prefix ("s02/..."), "shell" for the shell's own bodies, "s01" otherwise."""
    n = model.body(int(model.body_rootid[b])).name
    if n.startswith("shell"):
        return "shell"
    return n.split("/")[0] if "/" in n else "s01"


def _fold_joint_offsets(model, q):
    """Fold q - qpos0 of single hinge/slide joints into their body frames (see asleep_except). Returns a bool mask over qpos of the
    entries whose qpos0 must stay (hinge/slide joints that could not be folded)."""
    from scipy.spatial.transform import Rotation as Rot

    keep = np.zeros(model.nq, bool)
    eqj = set()
    for e in range(model.neq):
        if int(model.eq_type[e]) == int(mujoco.mjtEq.mjEQ_JOINT):
            eqj.update((int(model.eq_obj1id[e]), int(model.eq_obj2id[e])))
    H, S_ = int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)
    for j in range(model.njnt):
        t = int(model.jnt_type[j])
        if t not in (H, S_):
            continue
        a = int(model.jnt_qposadr[j])
        dq = float(q[a] - model.qpos0[a])
        if abs(dq) < 1e-12:
            continue
        b = int(model.jnt_bodyid[j])
        if model.body_jntnum[b] != 1 or j in eqj:
            keep[a] = True
            continue
        Rb = Rot.from_quat(model.body_quat[b], scalar_first=True)
        ax = np.asarray(model.jnt_axis[j], float)
        if t == H:
            Rj = Rot.from_rotvec(ax / np.linalg.norm(ax) * dq)
            p = np.asarray(model.jnt_pos[j], float)
            model.body_pos[b] = model.body_pos[b] + Rb.apply(p - Rj.apply(p))
            model.body_quat[b] = (Rb * Rj).as_quat(scalar_first=True)
        else:
            model.body_pos[b] = model.body_pos[b] + Rb.apply(ax * dq)
    return keep


def asleep_except(model, data, active, keep_awake=()):
    """Request initial sleep outside the active rooms. Include "shell" to keep the shell fixtures awake.
    A constraint or a contact with an awake object can keep a tree awake or wake it later. Call after the opening's
    state is set (settled poses, joints).
    Mechanism: the current state becomes qpos0, the trees outside get the sleep policy mjSLEEP_INIT, mj_resetData puts them to sleep,
    and the rest of the state (velocities, controls, activations, mocaps, equality switches, time) is restored. Trees that may never
    sleep (actuated and not held) stay awake. `keep_awake`: body names whose trees stay awake anyway.
    Returns the number of sleeping trees after restoring the pose and resolving constraints."""
    from robocare.physics import speed

    if not speed.sleep_enabled(model):
        speed.setup(model, data)
        speed.enable_sleep(model, speed.SLEEP_TOL)  # play's tolerance, as the rooms' backend
    P = mujoco.mjtSleepPolicy
    active = set(active)  # the shell's doors, sashes and switches sleep too and wake on contact
    keep = {int(model.body_treeid[model.body(n).id]) for n in keep_awake}
    saved = dict(
        qvel=data.qvel.copy(),
        ctrl=data.ctrl.copy(),
        act=data.act.copy(),
        mocap_pos=data.mocap_pos.copy(),
        mocap_quat=data.mocap_quat.copy(),
        eq_active=data.eq_active.copy(),
        time=data.time,
    )
    # Hinge and slide poses depend on qpos - qpos0. Fold a changed reference
    # into the body frame only when the joint is independent. Restore coupled
    # joints after reset so doors and their contents stay at the opening pose.
    q = data.qpos.copy()
    keep_ref = _fold_joint_offsets(model, q)
    model.qpos0[~keep_ref] = q[~keep_ref]
    seen = set()
    for b in range(1, model.nbody):  # every tree, also those rooted under a static body (drawers, cabinet doors)
        t = int(model.body_treeid[b])
        if t < 0 or t in seen:
            continue
        seen.add(t)
        if t in keep or room_of_body(model, b) in active or model.tree_sleep_policy[t] == int(P.mjSLEEP_NEVER):
            continue
        if model.tree_sleep_policy[t] == int(P.mjSLEEP_AUTO_NEVER):
            continue
        model.tree_sleep_policy[t] = int(P.mjSLEEP_INIT)
    mujoco.mj_resetData(model, data)
    data.qpos[:] = q
    asleep_dof = np.array(
        [model.tree_sleep_policy[model.dof_treeid[i]] == int(P.mjSLEEP_INIT) for i in range(model.nv)], bool
    )
    saved["qvel"][asleep_dof] = 0.0  # any velocity, however small, wakes a tree: the sleepers start at rest
    for k, v in saved.items():
        if k == "time":
            data.time = v
        else:
            getattr(data, k)[:] = v
    mujoco.mj_forward(model, data)
    return int(np.count_nonzero(data.tree_asleep >= 0))


if __name__ == "__main__":
    main()
