"""The household in S03 (docs/household.md): the old person in his S01 wheelchair or on the sofa, the adult (mother) and the
child (child), as passive physical bodies built with the S01 method. S01's body, wheelchair and published contact shapes are used read
only.

A person is given as "<who>/<opening>@<place>":
  old_person/<opening>@<place>         a published opening of the old person (src/robocare/resident/data/old_person_openings.json);
                                    wheelchair openings park S01's wheelchair at the place, sofa openings use the sofa's seat_0
  mother/<opening>@<place>   a published member opening (household_openings.json); child likewise
Places are named in PLACES (local frame: x, y, heading deg; heading 0 = facing +x). Wheelchair places are the wheelchair's frame
origin (S01 asset `wheelchair`, root body frame_r); standing places are the feet; sofa places name the seat.

Conventions (measured on the assets): S01's wheelchair and the people's openings face -y at yaw 0, so yaw = heading + 90.
"""

import math

import mujoco
import numpy as np

# the old person's wheelchair places (frame origin) and the members' places; see the room's demo matrix (DEMO_END)
PLACES = {
    # east of the coffee table, facing west; the C-table (top 0.65 m, y 1.90-2.23) at his right; footrests 5 cm short of the table
    "wc_coffee_east": (4.16, 1.545, 180.0),
    # in the open balcony doorway's light, facing north; footrests 5 cm short of the reading pile, between the lounge chair and the sofa
    "wc_balcony_door": (1.435, 2.516, 90.0),
    # the reading corner beside the side table, facing north (book handed to him)
    "wc_reading": (1.60, 1.80, 90.0),
    # the foyer, facing the front door
    "wc_foyer": (6.60, 0.95, 0.0),
    "child_front_door": (7.80, 0.90, 180.0),
    # not (3.30, 4.25): there the right thigh/shin 25-38 mm into the tea table and the back 25 mm into the tea bowl, so the
    # child was thrown out at build and lay on the balcony floor (root z 0.022; every settle resumed from that). 0.10 m west: every
    # clearance >= 100 mm, root drift 0.2 mm over 6 s awake
    "child_balcony": (3.20, 4.25, 90.0),
    "entry_bench": None,
    "sofa_seat_0": None,  # the sofa's west seat (asset frame seat_0)
}
SOFA = "sofa"  # the layout's sofa instance (sofa_three_seat, faces -y at yaw 0)


def parse(spec):
    """'old_person/wc_coffee_rx@wc_coffee_east' -> ('old_person', 'wc_coffee_rx', 'wc_coffee_east')."""
    who_op, _, place = spec.partition("@")
    who, _, op = who_op.partition("/")
    return who, op, place or None


def wheelchair_rows(place):
    """Layout rows that park S01's wheelchair and its cushion at a PLACES entry (raw, free, with the asset's equalities)."""
    x, y, heading = PLACES[place]
    yaw = heading + 90.0
    return [
        dict(object="wheelchair", name="wheelchair", xy=[x, y], z=0.0, yaw=yaw, raw=True, fixed=False, zone="living"),
        dict(
            object="wheelchair_cushion",
            name="wheelchair_cushion",
            xy=[x, y],
            z=0.0,
            yaw=yaw,
            raw=True,
            fixed=False,
            zone="living",
        ),
    ]


# loose things that sit where an opening's person goes: left out of that opening (its start state; the person moved them aside)
CLEAR = {
    "entry_bench": (
        "tote_bag",
        "bench_purse",
        "bench_socks",
        "foyer_loafer_left",
        "foyer_loafer_right",
        "slippers_left",
        "slippers_right",
    ),
    "sofa_seat_0": ("pillow_sage", "sofa_laundry_sweater", "sofa_cushion_s01"),
    "child_front_door": ("slippers_left", "slippers_right"),
}  # The slippers start in the shoe cabinet


PEOPLE_JOINTS = (
    "p_",
    "m0_",
    "m1_",
    "wheelchair",
)  # the joints of a people snapshot (room_state '<opening>|<spec>'), unprefixed
# The current wheelchair (S01): the brake toggle is S01's parked state (set_wheelchair writes the
# locked lever, shoe arm and shoe into model.qpos0) and is never taken from a published opening's support_qpos or a snapshot (a
# coffee snapshot had the right lever released); the cam roller is free and never stored. The old chair's opening record's
# internals and cushion are dropped too unless S03's own re-seated record (seated_record) is used; a snapshot's are kept.
WC_PARKED = tuple(f"wheelchair_{k}_{s}" for k in ("brake", "shoe", "shoearm", "roller") for s in "lr")
WC_INTERNALS = ("wheelchair_fold", "wheelchair_brace_", "wheelchair_sling_", "wheelchair_back_", "wheelchair_cushion")


SEATED = "seated_openings.json"  # benchmark/s03/data: S03's own re-seated wheelchair records, keyed by spec


def seated_record(spec):
    """S03's re-seated record of a wheelchair opening spec ("old_person/<opening>@<place>"; seated and settled in S03): the published record's form (root_rel / support_qpos relative to the chair frame, joints_deg, spring_deg) seated on the current wheelchair and
    settled with its supported parts re-zeroed in the room (S01's wc_opening method). None when there is none: the published record."""
    import json
    import os

    from . import room

    p = os.path.join(room.DATA, SEATED)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f).get(spec)


def _chair_joints(model, prefix=""):
    """{snapshot name (unprefixed): joint id} of S01's wheelchair and cushion joints (prefixed name first, then as written), but the
    frame's own free joint."""
    out = {}
    for j in range(model.njnt):
        nm = model.joint(j).name
        bare = nm[len(prefix) :] if prefix and nm.startswith(prefix) else nm
        if bare.startswith("wheelchair") and bare != "wheelchair_frame_r_free":
            out[bare] = j
    return out


def _wc_values(model, data, joints):
    return {
        n: data.qpos[model.jnt_qposadr[j] : model.jnt_qposadr[j] + {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1)].copy()
        for n, j in joints.items()
    }


def cleared(specs):
    """Layout row names an opening's people leave out (CLEAR of their places), unprefixed: room.build drops them (adapter); the home
    build drops the same names from S03's rows before it adds them."""
    out = set()
    for s in specs:
        who, op, place = parse(s)
        if op.startswith("sofa") and who == "old_person":
            place = place or "sofa_seat_0"
        out |= set(CLEAR.get(place or "", ()))
    return out


def extra_rows(specs):
    rows = []
    for s in specs:
        who, op, place = parse(s)
        if who == "old_person" and op != "sofa" and not op.startswith("sofa_"):
            rows += wheelchair_rows(place)
    return rows


def _seat_frame(model, data, seat="seat_0", prefix=""):
    """(seat cushion top centre, yaw deg) of the room's sofa from the asset frame (sofa_three_seat: faces -y at yaw 0).
    prefix: the room's body-name prefix in home mode ("s03/"); "" in room mode."""
    from robocare.physics.asset import Asset

    fr = Asset("sofa_three_seat").meta["frames"][seat]
    b = model.body(f"{prefix}{SOFA}_{fr['body']}").id
    p = data.xpos[b] + data.xmat[b].reshape(3, 3) @ np.asarray(fr["pos"], float)
    yaw = math.degrees(math.atan2(data.xmat[b].reshape(3, 3)[1, 0], data.xmat[b].reshape(3, 3)[0, 0]))
    return p, yaw


def _old_person_sofa_frame(model, data, seat="seat_0", prefix=""):
    """The support frame of the old person's published sofa openings (old_person/sofa, old_person/sofa_rx): their root_rel is relative to the
    sofa's top centre (the centre seat, asset x 0; "frame of sofa3_xml") and already carries the west seat's offset (x -0.573).
    Given seat_0's own frame he sat 0.573 m further west, in the arm and half off the sofa (door checks: a finger 100 mm
    into sofa_frame, a 295 mm slump). Another seat: the centre frame moved by that seat's offset from seat_0."""
    if seat == "entry_bench":
        # Seat 27 cm from the west end. The sitting record already includes
        # the sofa's west-seat offset and 9.7 cm of depth behind the center.
        bench = data.body(prefix + "entry_bench_bench")
        return bench.xpos + [0.396, -0.090, 0.452], 0.0
    p1, yaw = _seat_frame(model, data, "seat_1", prefix)
    if seat == "seat_0":
        return p1, yaw
    return p1 + _seat_frame(model, data, seat, prefix)[0] - _seat_frame(model, data, "seat_0", prefix)[0], yaw


def make_humans(specs):
    """Built-but-unbound humans for the model builder: [(spec, human)]. The old person gets prefix p_, members m0_ / m1_."""
    from robocare.resident import household
    from robocare.resident.resident_in_home import make_old_person

    out, k = [], 0
    for s in specs:
        who, op, place = parse(s)
        if who == "old_person":
            out.append((s, make_old_person("p_")))
        else:
            out.append((s, household.make_member(who, f"m{k}_")))
            k += 1
    return out


def place_people(model, data, humans, settled=None, prefix=""):
    """After the model is built: wheelchair brakes, openings applied (their record's brake toggle, chair internals and cushion dropped:
    WC_PARKED, WC_INTERNALS), then the opening's settled snapshot (never its WC_PARKED entries) (room_state.json key
    '<opening>|<spec>+<spec>', written by the room's people settle (--people)) if there is one, then the Bodies made.
    prefix: the room's body-name prefix in home mode ("s03/"; the sofa and the wheelchair rows carry it); "" in room mode (unchanged).
    The settled snapshot keeps its joint names unprefixed (p_*, m0_*, m1_*, wheelchair_*); each is looked up as prefix + name first,
    then as written (the people's own joints keep their p_ / m*_ prefixes when the home builds them unprefixed).
    Returns (resident port or None, member ports)."""
    from robocare.resident import household, household_poses, resident_in_home
    from robocare.resident.person import Resident

    resident, members, m_humans, g_human, own = None, [], [], None, False
    for s, h in humans:
        h.bind(model, data)
    has_wc = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}wheelchair_frame_r") >= 0
    if has_wc:
        from benchmark.shared import care

        care.set_wheelchair(
            model, data, "parked"
        )  # brakes on; must come before the opening (it moves the levers' reference)
        # (S01's helper looks up unprefixed names: with a prefix it is a no-op)
    mujoco.mj_forward(model, data)
    wcj = (
        _chair_joints(model, prefix)
        if (has_wc or mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheelchair_frame_r") >= 0)
        else {}
    )
    wc0 = _wc_values(model, data, wcj)  # parked chair, cushion at its layout pose on the seat
    for s, h in humans:
        who, op, place = parse(s)
        if who == "old_person":
            frame = (
                _old_person_sofa_frame(model, data, (place or "sofa_seat_0").replace("sofa_", ""), prefix)
                if op.startswith("sofa")
                else None
            )
            if op == "sofa_rx":
                # Allow room for the rug under the feet before contact settling.
                frame = (frame[0] + [0.0, 0.0, 0.018], frame[1])
            rec = None if op.startswith("sofa") else seated_record(s)
            resident_in_home.apply_old_person_opening(h, f"old_person/{op}", frame=frame, rec=rec)
            g_human = h
            own = rec is not None
        else:
            if place == "sofa_seat_0" or (place or "").startswith("sofa_"):
                frame = _seat_frame(model, data, (place or "sofa_seat_0").replace("sofa_", ""), prefix)
            else:
                x, y, heading = PLACES[place]
                frame = ((x, y, 0.0), heading + 90.0)
            rec = household_poses.apply_member_opening(h, f"{who}/{op}", frame=frame)
            m_humans.append((s, h, rec["posture"]))
    for n, j in wcj.items():  # drop the opening record's brake toggle (and an old record's internals and cushion)
        if n.startswith(WC_PARKED if own else WC_PARKED + WC_INTERNALS):
            a = model.jnt_qposadr[j]
            data.qpos[a : a + len(wc0[n])] = wc0[n]
    for jn, q in (settled or {}).items():  # the in-room settled snapshot of the people and the wheelchair
        if jn.startswith(WC_PARKED):  # never the snapshot's brake toggle (an old snapshot's internals and cushion
            continue  # stay: its person was settled on them)
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, prefix + jn) if prefix else -1
        if j < 0:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j >= 0 and jn.startswith(PEOPLE_JOINTS):
            a = model.jnt_qposadr[j]
            data.qpos[a : a + len(q)] = q
    mujoco.mj_forward(model, data)
    if g_human is not None:
        h = g_human
        b = resident_in_home.old_person_body(model, data, h)
        from benchmark.shared.care import ResidentPort

        resident = ResidentPort(Resident(model, data, h, b, (h._opening or {}).get("state") or "wheelchair"))
    for slot, (s, h, posture) in enumerate(m_humans):
        b = household.member_body(model, data, h, posture, slot=slot)
        members.append(household.MemberPort(parse(s)[0], model, data, h, b, posture))
    return resident, members


def people_snapshot(key):
    """The settled people snapshot of an opening key ('<state>|<dry|wet>|<spec>[+<spec>]', room_state.json, written by the room's
    people settle): only the people's and the wheelchair's joints, names unprefixed ({joint: qpos}). For the home build, which
    passes it to place_people(..., settled=..., prefix="s03/")."""
    from . import room

    return {j: q for j, q in (room.settled(key) or {}).items() if j.startswith(PEOPLE_JOINTS)}
