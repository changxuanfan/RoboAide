"""The home's people contract: one cast, one placement per opening, each room's own people builders reused.

Cast (every person exists once in the home; never two copies of anyone):
  old_person   the S01 resident (S01's body and contact shapes). His spaces: s01 (bedroom), s04 (bathroom), s03 (living room),
               s02 (kitchen); he is in one of them. Home default: s01.
  mother       the S06 adult IS the mother: household body "mother" (she is also the carer). Nursery s06 by
               default; a task opening may move her to the kids' room s05 (one mother only).
  baby         baby (household). Nursery s06.
  child        child (household). Kids' room s05.
Home default cast: old_person s01/lying, mother s06/glider, baby s06/crib, child s05/stand@floor.

A placement is "<room>/<opening>[@<place>]":
  old_person  s01/<S01 state>                 (lying | semi | edge | armchair | wheelchair; S01's make_resident + apply_state)
              s03/<opening>@<place>           (a published wheelchair or sofa opening at an S03 place: benchmark/s03/devices/people.py
                                               PLACES / CLEAR / place_people(prefix="s03/") / people_snapshot; his one wheelchair,
                                               S01's, is moved to the S03 place, brakes locked)
              s02/<S02 opening>                (old_person_* / breakfast, old names accepted through the alias map: S02's opening rows, its
                                               wheelchair row pose for S01's one chair, the published opening, room_state.json (people))
              s04/<S04 opening>                (wheelchair | toilet | toilet_rx | shower_seat | shower_seat_rx | vanity_aside |
                                               towel_rail ...: S04's room_state.json (people.placement), S01's one chair, the edge-seat records)
  mother      s06/<S06 carer option>          (glider | kneeling_crib | standing | door | glider_rx | stand_rx | kneel_mat | ...:
                                               S06's adapter.people_for / FRAMES / settled people state)
              s05/<standing opening>@<place> (stand or stand_rx, default floor_side)
  baby        s06/<S06 infant option>         (crib | play_mat | changing | mat_sitting; lap / arms / changing pair with the mother)
  child       s05/<standing opening>@<place> (stand, stand_rx, stand_hook_rx or stand_arms_back, default floor)

    from benchmark.home import room as HB
    H = HB.build(people="default")                 # or {"old_person": "s01/semi", "mother": "s05/stand@floor_side", ...}
    H["people"]                                    # {person: dict(room, opening, place, prefix, human, body)}
"""
import math
import os

ORDER = ("old_person", "mother", "baby", "child")
CAST = dict(
    old_person=dict(role="s01_resident", prefix="p_", rooms=("s01", "s04", "s03", "s02")),
    mother=dict(role="mother", prefix="ma_", rooms=("s06", "s05")),
    baby=dict(role="baby", prefix="mb_", rooms=("s06",)),
    child=dict(role="child", prefix="mc_", rooms=("s05",)),
)
DEFAULT = dict(old_person="s01/lying", mother="s06/glider", baby="s06/crib", child="s05/stand@floor")
# S05 has no published people frames yet (its data/openings.json: pending). Home-side places in S05's local frame (x, y, heading deg,
# heading 0 = facing +x; standing places are the feet): the freest floor cell of the room (route_pairs) and a spot beside it.
# S05-local (x, y, heading deg; heading 0 = +x) standing places until S05 publishes people frames. From the spot search
# (child/stand over a 0.15 m grid x 4 headings): the places nearest the room centre whose
# whole 3x3 neighbourhood starts clear (0.4 mm, the feet on the floor). The first pick (1.73, 1.55) stood 10-33 mm in the craft table.
PLACES_S05 = {"floor": (1.90, 2.05, 0.0), "floor_side": (0.85, 2.05, 180.0)}
ROOM_BUILDERS = {   # what each room spawns in its own builds, and how it maps onto the cast
    "s01": "benchmark.s01.room.make_resident(state) + apply_state: the resident = old_person (wired)",
    "s02": "benchmark.s02.adapter.build: make_old_person('p_') + _seat_old_person for its old_person_* openings and breakfast = old_person "
           "(wired: the opening's rows without S02's chair copy, S01's chair moved to S02's row pose, data/room_state.json (people))",
    "s03": "benchmark.s03.devices.people: old-person specs (wired: make_humans, cleared, place_people prefix s03/, people_snapshot; S01's chair moved "
           "to the place), 'mother/..' (the mother), 'child/..' (not S03 people under the cast rules)",
    "s04": "benchmark.s04.room.compile_occupied: reference.make_resident('wheelchair') = old_person (wired: S04's resident_only chair "
           "rows left out, S01's one chair and him from data/room_state.json (people.placement), the opening's fixture joints and posture record)",
    "s05": "nothing (AbsentResident; data/openings.json child postures pending): child / mother placed here from household openings at PLACES_S05",
    "s06": "benchmark.s06.adapter.build_room(people=True): mother 'ma_' + baby 'mb_' = mother + baby (wired, S06's own frames, "
           "settled sink, glider lock and settled carer pose)",
}


def parse(spec):
    room, _, rest = spec.partition("/")
    op, _, place = rest.partition("@")
    return room, op, (place or None)


def _s05_place(who, place):
    return place or ("floor" if who == "child" else "floor_side")


def resolve(people):
    """{person: (room, opening, place)} from None / "default" / {person: placement or None}. Checks the cast rules."""
    if people is None:
        return {}
    if people == "default":
        people = dict(DEFAULT)
    out = {}
    occupied = set()
    for who, spec in people.items():
        if who not in CAST:
            raise ValueError(f"no cast member {who!r}; the cast: {', '.join(ORDER)}")
        if not spec:
            continue
        room, op, place = parse(spec)
        if room not in CAST[who]["rooms"]:
            raise ValueError(f"{who} is not in {room} (cast rules: {who} only in {', '.join(CAST[who]['rooms'])})")
        if room == "s05":
            from roboaide.resident import household_poses

            # A seat's root is relative to its support surface. A floor frame cannot supply that height or a grip.
            slot = _s05_place(who, place)
            if slot not in PLACES_S05:
                raise ValueError(f"unknown S05 place {slot!r}, choose from {tuple(PLACES_S05)}")
            if slot in occupied:
                raise ValueError(f"S05 place {slot!r} is already occupied")
            opening = household_poses.OPENINGS.get(op)
            if (not opening or who not in opening["roles"] or opening["posture"] != "m_stand"
                    or opening["support"] != "floor" or opening.get("grip") or opening.get("pair")):
                raise ValueError(f"S05 place {slot!r} needs an unassisted standing opening for {who}, got {op!r}")
            occupied.add(slot)
        out[who] = (room, op, place)
    return out


def s01_state(plan, default="lying"):
    """S01's opening state: the old person's when he is in S01 (his bed / armchair / wheelchair), else the default (empty bed)."""
    p = plan.get("old_person")
    return p[1] if p and p[0] == "s01" else default


def _s06_specs(plan):
    """S06's [(role, household opening key, frame key)] for the mother and baby placed in S06 (adapter.people_for), only the ones present."""
    from benchmark.s06 import adapter
    mother = plan["mother"][1] if plan.get("mother", (None,))[0] == "s06" else None
    baby = plan["baby"][1] if plan.get("baby", (None,))[0] == "s06" else None
    if mother is None and baby is None:
        return []
    specs = adapter.people_for(dict(mother=mother or "glider", baby=baby or "crib"))
    keep = {adapter.MOTHER} if baby is None else ({adapter.BABY} if mother is None else {adapter.MOTHER, adapter.BABY})
    paired = [s for s in specs if s[0] in keep]
    if len(keep) == 1 and paired and paired[0][1] in ("lap", "changing_hand", "changing_rx", "glider_shoulder_rx"):
        raise ValueError(f"s06 nursery opening {paired[0][1]!r} pairs the mother and the baby: place both in s06 nursery")
    return paired


def s03_spec(plan):
    """S03's own spec string for the old person ("old_person/<opening>@<place>": S03's published opening keys)."""
    _, op, place = plan["old_person"]
    return f"old_person/{op}" + (f"@{place}" if place else "")


def room_openings(plan):
    """Opening keyword arguments the cast adds to the rooms' adapters: S03 leaves out the loose things where the old person goes
    (benchmark/s03/devices/people.cleared)."""
    out = {}
    if plan.get("old_person", (None,))[0] == "s02":
        out["s02"] = dict(opening=plan["old_person"][1], drop_objects=S01_CHAIR)
    if plan.get("old_person", (None,))[0] == "s03":
        from benchmark.s03.devices import people as P3
        out["s03"] = dict(drop=tuple(sorted(P3.cleared([s03_spec(plan)]))))
    if plan.get("old_person", (None,))[0] == "s04":
        out["s04"] = dict(opening=plan["old_person"][1])     # S04's settled record of that opening (fixtures, things moved)
    # The nursery uses the infant and carer options to place the sitting pillow and clear the glider.
    nursery = {who: op for who, (room, op, _) in plan.items() if room == "s06"}
    if nursery:
        out["s06"] = nursery
    return out


def extra_equality(cast, plan):
    """S03's inactive pelvis welds and S06's breakable grips, made at the final opening pose."""
    from roboaide.resident import household_poses

    eq = "".join(f'<weld name="{household_poses.WELD}{h.prefix}" body1="world" body2="{h.prefix}root" active="false"/>'
                 for who, h in cast if getattr(h, "role", None) == "old_person")
    # A shared opening occurs twice in the cast but declares each grip only once.
    for key in dict.fromkeys(key for _, key, _ in _s06_specs(plan)):
        spec = household_poses.OPENINGS[key]
        if not spec.get("grip"):
            continue
        from benchmark.s06 import adapter
        grips = household_poses.grip_xml(spec["grip"], {role: CAST[role]["prefix"] for role in spec["roles"]})
        for obj in spec.get("objects", ()):
            body = adapter._root_body(adapter.CARRIED[obj])
            grips = grips.replace(f'body2="{obj}_root"', f'body2="s06/{body}"')
        eq += grips
    return eq


S01_CHAIR = ("wheelchair", "wheelchair_cushion")        # S01's layout rows of his one chair (when.state)


def _s01_chair_pose(state):
    """(x, y, yaw deg) of S01's chair row in this S01 state (benchmark/s01/data/layout.json)."""
    import json

    from benchmark.s01 import room as s01room
    d = json.load(open(s01room.LAYOUT, encoding="utf-8"))
    for row in (d["rows"] if isinstance(d, dict) else d):
        if row.get("object") == "wheelchair" and state in ((row.get("when") or {}).get("state") or [state]):
            return float(row["xy"][0]), float(row["xy"][1]), float(row.get("yaw", 0.0))
    raise KeyError(f"no s01 care_room wheelchair row for state {state!r}")


def move_chair(model, data, old, new):
    """Move S01's chair and cushion (every free body named wheelchair*) rigidly from row pose old to new ((x, y, yaw deg) each)."""
    import mujoco
    from scipy.spatial.transform import Rotation as R
    dyaw = math.radians(new[2] - old[2])
    c, s_ = math.cos(dyaw), math.sin(dyaw)
    qz = R.from_euler("z", dyaw)
    n = 0
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        if not model.body(int(model.jnt_bodyid[j])).name.startswith("wheelchair"):
            continue
        a = model.jnt_qposadr[j]
        x, y = data.qpos[a] - old[0], data.qpos[a + 1] - old[1]
        data.qpos[a] = new[0] + c * x - s_ * y
        data.qpos[a + 1] = new[1] + s_ * x + c * y
        q = R.from_quat(data.qpos[a + 3:a + 7], scalar_first=True)
        data.qpos[a + 3:a + 7] = (qz * q).as_quat(scalar_first=True)
        data.qvel[model.jnt_dofadr[j]:model.jnt_dofadr[j] + 6] = 0.0
        n += 1
    return n


def humans(plan):
    """The people to add to the home spec before compiling: [(person, human)]."""
    out = []
    if "old_person" in plan:
        room, op, place = plan["old_person"]
        if room == "s02":
            from roboaide.resident import resident_in_home
            out.append(("old_person", resident_in_home.make_old_person("p_")))
        elif room == "s03":
            from benchmark.s03.devices import people as P3
            out.append(("old_person", P3.make_humans([s03_spec(plan)])[0][1]))      # make_old_person("p_"): S01's body, cloth shoes
        elif room == "s04":
            from benchmark.s01 import room as s01room
            out.append(("old_person", s01room.make_resident("wheelchair")))      # S04's builder (compile_occupied): cloth shoes
        elif room != "s01":
            raise NotImplementedError(f"old_person in {room}: {ROOM_BUILDERS[room]}")
        else:
            from benchmark.s01 import room as s01room
            out.append(("old_person", s01room.make_resident(op)))
    from benchmark.s06 import adapter
    from roboaide.resident import household
    for role, key, _ in _s06_specs(plan):
        who = "mother" if role == adapter.MOTHER else "baby"
        out.append((who, household.make_member(role, CAST[who]["prefix"], opening=key)))
    for who in ("mother", "child"):
        p = plan.get(who)
        if p and p[0] == "s05":
            out.append((who, household.make_member(CAST[who]["role"], CAST[who]["prefix"], opening=p[1])))
    return out


def _apply_room_snapshot(model, data, snap, prefix, origin):
    """A room's settled snapshot of one people opening (the room's things the person moved aside, e.g. S03's pouf beside the chair):
    free roots first (moved into the home frame), then the other joints of a free object's tree only when its root was used (as
    S03's adapter). Returns the joints applied."""
    import mujoco
    applied = set()
    for jn, q in sorted(snap.items(), key=lambda kv: len(kv[1]) != 7):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + jn)
        if j < 0:
            continue
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            rj = int(model.body_jntadr[int(model.body_rootid[model.jnt_bodyid[j]])])
            if rj < 0 or model.joint(rj).name not in applied:
                continue
        q = list(q)
        if len(q) == 7:
            q[0] += origin[0]
            q[1] += origin[1]
        a = model.jnt_qposadr[j]
        data.qpos[a:a + len(q)] = q
        applied.add(model.joint(j).name)
    return len(applied)


def _place_s03(model, data, plan, h, home, meta):
    """The old person in S03 with S03's own builder: S01's chair moved to the S03 place (wheelchair openings), brakes locked (S01's
    set_wheelchair, unprefixed: it is S01's chair), S03's settled people snapshot (free joints moved into the home frame), then
    benchmark.s03.devices.people.place_people(prefix="s03/") and his Body."""
    import mujoco

    from benchmark.s01 import room as s01room
    from benchmark.s03.devices import people as P3
    _, op, place = plan["old_person"]
    spec = s03_spec(plan)
    ox, oy = home["rooms"]["s03"]["origin"]
    moved = 0
    if not op.startswith("sofa"):
        if not place or place not in P3.PLACES or P3.PLACES[place] is None:
            raise ValueError(f"old_person s03/{op} needs a wheelchair place: one of "
                             f"{', '.join(k for k, v in P3.PLACES.items() if v and k.startswith('wc_'))}")
        x, y, heading = P3.PLACES[place]
        moved = move_chair(model, data, _s01_chair_pose(meta.get("s01_state", "lying")), (x + ox, y + oy, heading + 90.0))
        s01room.set_wheelchair(model, data, "parked")
    mujoco.mj_forward(model, data)
    o3 = (meta.get("rooms", {}).get("s03", {}) or {}).get("opening") or {}
    key = f"{o3.get('state', 'empty')}|{'wet' if o3.get('raining') else 'dry'}|{spec}"
    from benchmark.s03 import room as R3
    room_joints = _apply_room_snapshot(model, data, {j: q for j, q in (R3.settled(key) or {}).items()
                                                     if not j.startswith(P3.PEOPLE_JOINTS)}, "s03/", (ox, oy))
    snap = {}
    for jn, q in P3.people_snapshot(key).items():
        q = list(q)
        if len(q) == 7:
            q[0] += ox
            q[1] += oy
        snap[jn] = q
    resident, _ = P3.place_people(model, data, [(spec, h)], settled=snap, prefix="s03/")
    return dict(room="s03", opening=op, place=place, prefix="p_", spec=spec, snapshot=key if snap else None, chair_bodies_moved=moved,
                room_snapshot_joints=room_joints,
                builder="benchmark.s03.devices.people.place_people(prefix='s03/') + S01's chair moved", body=resident.R.body,
                posture=resident.R.posture)


def _s04_openings_file(model, path):
    """S04's room_state.json (people.openings) with each anchor body renamed to its home name (S04's fixtures carry the "s04/" prefix; S01's chair
    does not). Written once per content to the temp dir; apply_opening and the Body read it."""
    import hashlib
    import json
    import tempfile

    import mujoco
    rec = json.load(open(path, encoding="utf-8"))
    rec = (rec.get("people") or {}).get("openings", rec)          # S04 keeps them in room_state.json "people"
    for v in rec.values():
        anc = v.get("anchor") if isinstance(v, dict) else None
        if anc and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, anc["body"]) < 0 \
                and mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "s04/" + anc["body"]) >= 0:
            anc["body"] = "s04/" + anc["body"]
    txt = json.dumps(rec, indent=1)
    d = os.path.join(tempfile.gettempdir(), "roboaide_home")
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"s04_resident_openings_{hashlib.sha1(txt.encode()).hexdigest()[:10]}.json")
    if not os.path.exists(out):
        with open(out, "w", encoding="utf-8") as f:
            f.write(txt)
    return out


def _place_s04(model, data, plan, h, home, meta):
    """The old person in S04 as compile_occupied seats him, on S04's published placement (data/room_state.json (people.placement)): S01's one
    chair (unprefixed, the same joints as S04's room-mode copy) and him from the opening's settled snapshot (free joints moved into the
    home frame), the opening's fixture joints (toilet lid, shower seat fold and lock, "s04/"), the bath door as settled; the
    posture as compile_occupied (pose_wheelchair, or the edge-seat record of room_state.json (people.openings) against the fixture), his Body
    made before the settled values are applied (compile_occupied's order)."""
    import json

    import mujoco
    import numpy as np

    from benchmark.s01 import room as s01room
    from benchmark.s04 import room as R4
    op = plan["old_person"][1]
    ops = R4.openings()
    if op not in ops:
        raise ValueError(f"s04 care_bathroom has no opening {op!r}; its openings: {', '.join(ops)}")
    spec = ops[op]
    rp = (json.loads(R4.SETTLED.read_text(encoding="utf-8")).get("people") or {}).get("placement", {}).get("openings", {}).get(op)
    if not rp:
        raise ValueError(f"s04 care_bathroom opening {op!r} has no resident placement (benchmark/s04/data/room_state.json (people.placement))")
    ox, oy = home["rooms"]["s04"]["origin"]
    rec = (json.loads(R4.SETTLED.read_text(encoding="utf-8")).get(op) or {}) if R4.SETTLED.exists() else {}

    def put(name, q):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j < 0:
            return False
        q = list(np.atleast_1d(q))
        if len(q) == 7:
            q[0] += ox
            q[1] += oy
        a = model.jnt_qposadr[j]
        data.qpos[a:a + len(q)] = q
        return True

    def end(name, default):
        v = rec.get(name)
        return v[1] if isinstance(v, list) and len(v) == 2 else default

    snap = rp["snapshot"]
    chair = {k: v for k, v in snap.items() if k.startswith("wheelchair")}
    n_chair = sum(put(k, v) for k, v in sorted(chair.items(), key=lambda kv: len(np.atleast_1d(kv[1])) != 7))
    n_fix = sum(put("s04/" + k, end(k, v)) for k, v in (spec.get("joints") or {}).items())
    door = rp.get("door") or {}
    # the bath door is whichever room's layout places it (rooms.bath_door_owner): S04's hinged door_bath_hinged_af2 under "s04/"
    # (bath_door_door 0..90 deg with the stop in the hinge, bath_door_privacy, _lever, _latch; no rollers, no bath_door_lock) or S01's
    # slider (unprefixed; rollers coupled to the slide, hook lock). The record's values go on only when it was made with the same kind
    # of door; a slider-era record on the hinged door is stale: the door is placed as compile_occupied places it (open at its stop)
    from benchmark.composition import bath_door_prefix
    P = bath_door_prefix()
    door_note = None
    jd = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, P + "door")
    if jd >= 0:
        dj = model.joint(jd)
        hinged = int(model.jnt_type[jd]) == int(mujoco.mjtJoint.mjJNT_HINGE)
        rec_hinged = any(k in door for k in ("bath_door_privacy", "bath_door_lever", "bath_door_latch"))
        if door.get("bath_door_door") is not None and hinged == rec_hinged:
            data.qpos[dj.qposadr[0]] = door["bath_door_door"]
            for k, v in door.items():                      # lock / privacy / lever / latch / strike roller, as recorded
                if k.startswith("bath_door_") and k != "bath_door_door":
                    put(P + k[len("bath_door_"):], v)
            for e in ("n", "s"):                           # a slider's rollers follow the slide (compile_occupied's coupling)
                for w in (0, 1):
                    try:
                        roller, coupling = model.joint(f"{P}wheel_{e}{w}"), model.equality(f"{P}roll_{e}{w}")
                    except KeyError:
                        continue
                    qa = roller.qposadr[0]
                    data.qpos[qa] = model.qpos0[qa] + np.polynomial.polynomial.polyval(
                        data.qpos[dj.qposadr[0]] - model.qpos0[dj.qposadr[0]], coupling.data[:5])
        elif hinged:
            if spec.get("door_open", True):
                data.qpos[dj.qposadr[0]] = min(float(model.jnt_range[jd][1]), np.pi / 2)
            door_note = (f"S04's door record is from the {'slider' if door else 'missing'} era (keys {sorted(door)}); "
                         f"{P}door placed as compile_occupied places it ({'open at its stop' if spec.get('door_open', True) else 'closed'}): "
                         "S04 to re-settle this opening with the hinged door")
    else:
        door_note = f"no bath door joint {P}door in the model"
    mujoco.mj_kinematics(model, data)
    posture = spec.get("resident", "wheelchair")
    if posture == "wheelchair":
        h._state = "wheelchair"
        s01room.pose_wheelchair(h)
    else:
        from roboaide.resident import joints as resident_joints
        resident_joints.apply_opening(h, posture, path=_s04_openings_file(model, R4.RESIDENT_OPENINGS))
        h.freeze()
        h._state = h._opening["state"]
    mujoco.mj_forward(model, data)
    body = s01room.resident_stepper(model, data, h).body
    # pose_wheelchair's apply_support_qpos rewrote ~15 chair joints from S01's record: the chair snapshot goes on again after it, as
    # compile_occupied does (without it the pelvis started 10.4 mm into a cushion column in wheelchair / vanity_aside / towel_rail)
    n_chair = sum(put(k, v) for k, v in sorted(chair.items(), key=lambda kv: len(np.atleast_1d(kv[1])) != 7))
    n_p = sum(put(k, v) for k, v in sorted(snap.items(), key=lambda kv: len(np.atleast_1d(kv[1])) != 7) if k.startswith("p_"))
    mujoco.mj_forward(model, data)
    gaps = []
    if spec.get("omit"):
        gaps.append(f"S04's room build omits {list(spec['omit'])} in this opening; the home builds them")
    if len(chair) != n_chair:
        gaps.append(f"{len(chair) - n_chair} chair joints of the snapshot are not in the home model")
    return dict(room="s04", opening=op, place=None, prefix="p_", posture=posture, chair_joints=n_chair, person_joints=n_p,
                fixture_joints=n_fix, door=door, door_joint=P + "door", door_note=door_note, builder="benchmark.s04.room.compile_occupied (inline) + data/room_state.json (people.placement)",
                body=body, gaps=gaps)


def _place_s02(model, data, plan, h, home, meta):
    """The old person in S02 as S02's adapter seats him (_seat_old_person: brakes, the published opening, his Body), with S01's one chair
    moved to the opening's S02 wheelchair row pose, then S02's settled people snapshot (data/room_state.json (people): p_* and wheelchair_*
    joints, unprefixed; free joints moved into the home frame)."""
    import json

    import mujoco

    from benchmark.s01 import room as s01room
    from benchmark.s02 import room as R2
    from roboaide.resident import resident_in_home
    op = plan["old_person"][1]
    spec = R2.openings()[op]
    if spec.get("person") != "old_person":
        raise ValueError(f"s02 kitchen_dining opening {op!r} has no old person; his openings: "
                         f"{', '.join(k for k, v in R2.openings().items() if v.get('person') == 'old_person')}")
    ox, oy = home["rooms"]["s02"]["origin"]
    names = {op}
    d = json.load(open(R2.LAYOUT, encoding="utf-8"))
    row = next(r for r in (d["rows"] if isinstance(d, dict) else d)
               if r.get("object") == "wheelchair" and names & set((r.get("when") or {}).get("opening") or ()))
    moved = move_chair(model, data, _s01_chair_pose(meta.get("s01_state", "lying")),
                       (row["xy"][0] + ox, row["xy"][1] + oy, float(row.get("yaw", 0.0))))
    h.bind(model, data)
    s01room.set_wheelchair(model, data, "parked")         # S01's chair (unprefixed): brakes locked before the opening
    resident_in_home.apply_old_person_opening(h, spec["opening"])
    mujoco.mj_forward(model, data)
    ps = (json.load(open(R2.LAYOUT.replace("layout.json", "room_state.json"), encoding="utf-8")).get("people") or {}).get("openings", {}).get(op, {})
    n = 0
    for part in ("wheelchair", "person"):
        for jn, q in (ps.get(part) or {}).items():
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if j < 0:
                continue
            q = list(q)
            if len(q) == 7:
                q[0] += ox
                q[1] += oy
            a = model.jnt_qposadr[j]
            data.qpos[a:a + len(q)] = q
            n += 1
    mujoco.mj_forward(model, data)
    body = resident_in_home.old_person_body(model, data, h)
    return dict(room="s02", opening=op, place=None, prefix="p_", published=spec["opening"], chair_bodies_moved=moved,
                snapshot_joints=n, builder="benchmark.s02.adapter._seat_old_person (inline) + S01's chair moved + room_state.json (people)",
                body=body, posture="wheelchair")


PARKED_CHAIR_ROOMS = ("s02", "s03", "s04")     # his seated openings there have the chair parked (brakes locked); S01's wheelchair state does not


def park_brakes(model, data, meta=None, tol_deg=1.0, tol_mm=0.5):
    """Guard: after a room's people snapshot, the S01 chair's brake levers and shoes go back to S01's parked values. Those
    are model.qpos0 of the brake joints, which S01's set_wheelchair(..., "parked") wrote for every cast where he is not in S01 (build.
    _s01_room_state). A snapshot settled with an older chair left the levers mid-travel (S02 table: 24/46 deg of 53, chair rolled
    6-10 mm, the settle varied with the build). Differences over tol_deg (lever) or tol_mm (shoe) are warned and recorded in
    meta["warnings"], so stale snapshots stay visible. Returns {joint: [snapshot value, parked value]}."""
    import warnings

    import mujoco
    import numpy as np
    out = {}
    for s in "lr":
        for kind, tol in (("brake", np.radians(tol_deg)), ("shoe", tol_mm / 1000.0)):
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"wheelchair_{kind}_{s}")
            if j < 0:
                continue
            a, v = model.jnt_qposadr[j], model.jnt_dofadr[j]
            was, parked = float(data.qpos[a]), float(model.qpos0[a])
            if kind == "brake" and abs(parked - float(model.jnt_range[j][1])) > 1e-6:
                return out                                  # the chair is not in S01's parked state: leave it
            out[f"wheelchair_{kind}_{s}"] = [round(was, 5), round(parked, 5)]
            if abs(was - parked) > tol:
                msg = (f"stale people snapshot: wheelchair_{kind}_{s} was {np.degrees(was):.1f} deg, parked {np.degrees(parked):.1f} deg"
                       if kind == "brake" else f"stale people snapshot: wheelchair_{kind}_{s} was {1e3 * was:.2f} mm, parked {1e3 * parked:.2f} mm")
                warnings.warn(msg, stacklevel=2)
                if meta is not None:
                    meta.setdefault("warnings", []).append(msg)
            data.qpos[a] = parked
            data.qvel[v] = 0.0
    mujoco.mj_forward(model, data)
    return out


def _unload_chair_bag(data):
    """When the wheelchair leaves S01, place the shopping bag and its contents on the floor in the vacated footprint.
    Use the settled, loaded floor pose of S01's wheelchair opening, translating the whole group together in x and y."""
    from benchmark.s01 import room

    floor = room.settled("wheelchair")
    bag = "shopping_bag_body_free"
    xy = data.joint(bag).qpos[:2] - floor[bag][1][:2]
    for name, (_, pose) in floor.items():
        if name == bag or name.startswith("in_shopping_bag_"):
            joint = data.joint(name)
            joint.qpos[:] = pose
            joint.qpos[:2] += xy
            joint.qvel[:] = 0.0


def place(model, data, plan, people, home, meta):
    """After the compile and the rooms' opening state: pose every person with their room's builder. Returns {person: info}."""
    import mujoco

    from roboaide.resident import household, household_poses
    hum = dict(people)
    info = {}
    if "old_person" in hum and plan["old_person"][0] == "s02":
        info["old_person"] = _place_s02(model, data, plan, hum["old_person"], home, meta)
    elif "old_person" in hum and plan["old_person"][0] == "s04":
        info["old_person"] = _place_s04(model, data, plan, hum["old_person"], home, meta)
    elif "old_person" in hum and plan["old_person"][0] == "s03":
        info["old_person"] = _place_s03(model, data, plan, hum["old_person"], home, meta)
    if "old_person" in info and info["old_person"].get("room") in PARKED_CHAIR_ROOMS:
        info["old_person"]["brakes"] = park_brakes(model, data, meta)
        # A sofa opening in S03 leaves the chair in S01. The bag stays on its seat in that case.
        if info["old_person"]["room"] != "s03" or info["old_person"].get("chair_bodies_moved"):
            _unload_chair_bag(data)
            mujoco.mj_forward(model, data)
    elif "old_person" in hum:
        from benchmark.s01 import room as s01room
        st = plan["old_person"][1]
        s01room.apply_state(model, data, hum["old_person"], st)
        mujoco.mj_forward(model, data)
        fn = s01room.resident_stepper(model, data, hum["old_person"])      # his dynamic body (S01: Body, contact shapes, tone)
        info["old_person"] = dict(room="s01", opening=st, prefix="p_", builder="benchmark.s01.room.apply_state + resident_stepper",
                                  body=fn.body, posture=st)
    slots = {}
    # ---- S06: mother and/or baby with the nursery's own frames, settled sink, columns, glider lock and settled carer pose
    specs = _s06_specs(plan)
    if specs:
        from benchmark.s06 import adapter
        ox, oy = home["rooms"]["s06"]["origin"]
        ps = adapter.people_state(enabled=True, specs=specs)
        for jn, q in (ps.get("columns") or {}).items():
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"s06/{jn}")
            if j >= 0:
                data.qpos[model.jnt_qposadr[j]] = q
        if any(fk == "glider" and role == adapter.MOTHER for role, _, fk in specs):
            from benchmark.objects.nursery import glider
            glider.set_state(model, data, "s06/glider", locked=True)
        for role, key, fk in specs:
            who = "mother" if role == adapter.MOTHER else "baby"
            (x, y, z), yaw = adapter._frame(fk, ps)
            frame = ((x + ox, y + oy, z), yaw)
            rec = adapter.apply_opening(hum[who], f"{role}/{key}", frame, ps)
            # The room's clean laundry is attached to its basket and moves with its free root.
            for obj, pose in (rec.get("objects") or {}).items():
                adapter._place_carried(model, data, {}, "s06/" + adapter.CARRIED[obj], pose, frame)
        for fk, joints in (ps.get("poses") or {}).items():
            for jn, q in joints.items():
                name = jn if jn.startswith(tuple(CAST[w]["prefix"] for w in ORDER)) else f"s06/{jn}"
                j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
                n = {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1) if j >= 0 else 0
                if j < 0 or len(q) != n:
                    continue
                q = list(q)
                if n == 7:
                    q[0] += ox
                    q[1] += oy
                a = model.jnt_qposadr[j]
                data.qpos[a:a + n] = q
                d0 = model.jnt_dofadr[j]
                data.qvel[d0:d0 + {7: 6, 4: 3}.get(n, 1)] = 0.0
            if fk == "glider":
                from benchmark.objects.nursery import glider
                glider.set_state(model, data, "s06/glider", locked=True)
        if any(household_poses.OPENINGS[key].get("grip") for _, key, _ in specs):
            household_poses.apply_grip(model, data)
        for slot, (role, key, fk) in enumerate(specs):
            who = "mother" if role == adapter.MOTHER else "baby"
            slots[who] = ("s06", slot, None, role)
            info[who] = dict(room="s06", opening=key, frame=fk, prefix=CAST[who]["prefix"], builder="benchmark.s06.adapter (people_for, FRAMES, people_state)")
    # ---- S05: child and/or mother from household openings at the home-side S05 places
    in5 = [w for w in ("child", "mother") if plan.get(w, (None,))[0] == "s05"]
    if in5:
        ox, oy = home["rooms"]["s05"]["origin"]
        for slot, who in enumerate(in5):
            _, op, pl = plan[who]
            pl = _s05_place(who, pl)
            x, y, heading = PLACES_S05[pl]
            role = CAST[who]["role"]
            household_poses.apply_member_opening(hum[who], f"{role}/{op}", ((x + ox, y + oy, 0.0), heading + 90.0))
            slots[who] = ("s05", slot, None, role)
            info[who] = dict(room="s05", opening=op, place=pl, prefix=CAST[who]["prefix"], builder="household opening at PLACES_S05 (home side)")
    mujoco.mj_forward(model, data)
    for who, (room, slot, posture, role) in slots.items():
        spec = household_poses.OPENINGS[info[who]["opening"]]
        post = spec["posture"][list(spec["roles"]).index(role)] if isinstance(spec["posture"], tuple) else spec["posture"]
        info[who]["body"] = household.member_body(model, data, hum[who], post, slot=slot)
        info[who]["posture"] = post
    for who in info:
        info[who]["human"] = hum[who]
    meta["people"] = {w: {k: v for k, v in i.items() if k not in ("human", "body")} for w, i in info.items()}
    return info


def stepper(model, data, placed):
    """The step function of a home with people: physics (the engine's contact step) then every person's Body (tone, limits, records);
    call it instead of mj_step."""
    from roboaide.resident import household_poses
    return household_poses._stepper(model, data, [i["body"] for i in placed.values() if i.get("body") is not None])
