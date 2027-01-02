"""Published openings of the household members: where each person is when a task starts.

Every posture was settled in advance and stored in robocare/resident/data/household_openings.json. The record holds the joint
angles and the spring zero points at which the springs, the weight and the contacts balance, so the person holds still. A room puts
the member there relative to the support's frame (apply_member_opening). The records come from internal tools that are not part of
this repository.

    OPENINGS                          name -> who takes part, posture, support and the grips between people and objects
    apply_member_opening(h, key, frame=None)  put a built member into a published opening (frame: support frame in the room)
    apply_grip(model, data)           switch on the grips of a scene; grips_step releases one that is pulled too hard
"""

import json
import os
import weakref

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare import paths

OPENINGS_FILE = os.path.join(paths.PACKAGE, "resident", "data", "household_openings.json")
CARRY_K = 3.0  # the carrying arm's tone x the receiving-arm tone (an 8 kg infant on the forearm: about 3 deg of sag)
CARRY_FINGER_K = 3.0  # finger tone floor of a carrying hand (x tone scale; at 1.2 the basket bent the fingers 3-4 deg into its bottom)
CARRY_LEG_K = 3.0  # the carrier's legs and trunk tone x this while she carries (see household.member_body)


# Who takes part (roles), the posture of each of them, what supports them, and the grips (grip_xml) and carried objects. pair: the
# members belong together and share one opening.
OPENINGS = {
    "stand": dict(roles=("mother", "child"), posture="m_stand", support="floor"),
    "sit_chair": dict(roles=("mother", "child"), posture="m_sit", support="chair"),
    "sit_sofa": dict(roles=("mother", "child"), posture="m_sit_sofa", support="sofa"),
    "kneel_crib": dict(roles=("mother",), posture="m_kneel", support="floor"),
    "crib": dict(roles=("baby",), posture="m_lie", support="crib"),
    "changing": dict(roles=("baby",), posture="m_lie", support="changing"),
    "mat": dict(roles=("baby",), posture="m_lie", support="mat"),
    "kneel_mat": dict(roles=("mother",), posture="m_kneel", support="floor"),
    "bed_edge": dict(roles=("mother", "child"), posture="m_sit", support="bed"),
    "bed_lying": dict(roles=("child",), posture="m_lie", support="bed"),
    "desk": dict(roles=("child",), posture="m_sit", support="study"),
    "floor_cross": dict(roles=("child",), posture="m_sit", support="rug"),
    "floor_sit": dict(roles=("child",), posture="m_sit", support="rug"),
    "mat_sit": dict(roles=("mother",), posture="m_sit", support="mat"),
    "mat_sitting": dict(roles=("baby",), posture="m_sit", support="mat"),
    "kneel_rug": dict(roles=("child",), posture="m_kneel", support="rug"),
    "glider": dict(roles=("mother",), posture="m_sit", support="glider"),
    "changing_hand": dict(roles=("mother", "baby"), posture=("m_stand", "m_lie"), support="floor", pair=True),
    "lap": dict(roles=("mother", "baby"), posture=("m_sit", "m_lap"), support="glider", pair=True),
    "standing_shoulder": dict(
        roles=("mother", "baby"),
        posture=("m_stand", "m_lap"),
        support="floor",
        grip=("mother", "lowerarm01.L", "baby", "root"),
        pair=True,
    ),
    "standing_shoulder_rx": dict(
        roles=("mother", "baby"),
        posture=("m_stand", "m_lap"),
        support="floor",
        grip=("mother", "lowerarm01.L", "baby", "root"),
        pair=True,
    ),
    "floor_cross_sofa": dict(roles=("child",), posture="m_sit", support="sofa", grip=[(None, None, "child", "root")]),
    "glider_shoulder": dict(
        roles=("mother", "baby"),
        posture=("m_sit", "m_lap"),
        support="glider",
        grip=("mother", "lowerarm01.L", "baby", "root"),
        pair=True,
    ),
    "glider_shoulder_rx": dict(
        roles=("mother", "baby"),
        posture=("m_sit", "m_lap"),
        support="glider",
        grip=[("mother", "lowerarm01.L", "baby", "root"), ("mother", "wrist.L", "baby", "spine05")],
        pair=True,
    ),
    "standing_hip": dict(
        roles=("mother", "baby"),
        posture=("m_stand", "m_lap"),
        support="floor",
        grip=("mother", "lowerarm01.L", "baby", "root"),
        pair=True,
    ),
    "standing_hip_rx": dict(
        roles=("mother", "baby"),
        posture=("m_stand", "m_lap"),
        support="floor",
        grip=("mother", "lowerarm01.L", "baby", "root"),
        pair=True,
    ),
    "standing_basket": dict(
        roles=("mother",),
        posture="m_stand",
        support="floor",
        grip=[("mother", "wrist.L", "obj:hamper", None), ("mother", "wrist.R", "obj:hamper", None)],
        objects=("hamper",),
    ),
    "stand_rx": dict(roles=("mother", "child"), posture="m_stand", support="floor"),
    "glider_rx": dict(roles=("mother",), posture="m_sit", support="glider"),
    "lap_rx": dict(roles=("mother", "baby"), posture=("m_sit", "m_lap"), support="glider", pair=True),
    "sit_chair_rx": dict(roles=("child",), posture="m_sit", support="chair"),
    "bed_edge_rx": dict(roles=("child",), posture="m_sit", support="bed"),
    "bed_lying_rx": dict(roles=("child",), posture="m_lie", support="bed"),
    "stand_hook_rx": dict(roles=("child",), posture="m_stand", support="floor"),
    "stand_arms_back": dict(roles=("child",), posture="m_stand", support="floor"),
    "desk_both": dict(roles=("child",), posture="m_sit", support="study"),
    "bed_lying_sides": dict(roles=("child",), posture="m_lie", support="bed"),
    "bed_edge_cupped": dict(roles=("child",), posture="m_sit", support="bed"),
    "sit_chair_knees_up": dict(roles=("child",), posture="m_sit", support="chair"),
    "floor_cross_rx": dict(roles=("child",), posture="m_sit", support="rug"),
    "sit_sofa_thighs": dict(roles=("mother",), posture="m_sit_sofa", support="sofa"),
    "changing_rx": dict(roles=("mother", "baby"), posture=("m_stand", "m_lie"), support="floor", pair=True),
}

# An inactive pelvis weld per person, used while an opening is being settled. It is off in every published opening.
WELD = "hhweld_"
# A carer's grip on the baby she carries is a soft, breakable weld between
# the carrying forearm and the baby's pelvis - the hand and arm holding it, not a hidden pin: compliant (GRIP_SOLREF) and released
# for good (eq_active = 0) when its force exceeds GRIP_BREAK_N (a firm pull by the robot or a fall). It is made at the posed relative
# pose and re-made from the published records (apply_grip). Anyone stepping such a scene calls grips_step(model, data) after each
# physics step (_stepper does).
GRIP = "hhgrip_"
GRIP_SOLREF = "0.02 1"
GRIP_BREAK_N = 50.0
GRIP_BREAK_S = 0.05
ANCHOR_BREAK_N = 200.0
_GRIP_OVER = weakref.WeakKeyDictionary()


def _capture_grips(data):
    return _GRIP_OVER.get(data, {}).copy()


def _restore_grips(data, saved):
    if saved:
        _GRIP_OVER[data] = saved.copy()
    else:
        _GRIP_OVER.pop(data, None)


def grip_xml(grip, prefixes):
    """grip = (holder role, holder bone, held role, held bone), or a list of them; holder role None: the world (a heel resting on
    the rug: floor_cross_sofa). prefixes {role: prefix}."""
    grips = [grip] if isinstance(grip[0], (str, type(None))) else list(grip)
    out = ""
    for cr, cb_, hr, hb in grips:
        b1 = "world" if cr is None else f"{prefixes[cr]}{cb_}"
        if hr.startswith("obj:"):  # a hand holding an object (standing_basket: a hand on each handle)
            on = hr[4:]
            out += (
                f'<weld name="{GRIP}{on}_{cb_}" body1="{b1}" body2="{on}_root" active="false" solref="{GRIP_SOLREF}"/>'
            )
            continue
        out += (
            f'<weld name="{GRIP}{prefixes[hr]}{hb}" body1="{b1}" body2="{prefixes[hr]}{hb}" active="false" '
            f'solref="{GRIP_SOLREF}"/>'
        )
    return out


def apply_grip(model, data):
    """Make every grip of the scene at the current relative pose of its two bodies and switch it on. Returns {name: residual mm}."""
    from robocare.physics import step

    step.register_state("held_grip_ticks", _capture_grips, _restore_grips)
    _GRIP_OVER.pop(data, None)
    mujoco.mj_kinematics(model, data)
    out = {}
    for e in range(model.neq):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if not name.startswith(GRIP):
            continue
        b1, b2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        R1 = R.from_quat(data.xquat[b1], scalar_first=True) if b1 else R.identity()
        rel_p = R1.inv().apply(data.xpos[b2] - data.xpos[b1])
        rel_q = (R1.inv() * R.from_quat(data.xquat[b2], scalar_first=True)).as_quat(scalar_first=True)
        model.eq_data[e, :] = 0
        model.eq_data[e, 3:6] = rel_p
        model.eq_data[e, 6:10] = rel_q
        model.eq_data[e, 10] = 1.0
        data.eq_active[e] = 1
    mujoco.mj_forward(model, data)
    for e in range(model.neq):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if name.startswith(GRIP):
            rows = [
                i
                for i in range(data.nefc)
                if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and data.efc_id[i] == e
            ]
            out[name] = round(float(np.linalg.norm(data.efc_pos[rows[:3]])) * 1000, 3) if rows else None
    return out


def grips_step(model, data):
    """Release every active grip whose force has stayed above GRIP_BREAK_N for GRIP_BREAK_S (a sustained pull, not a contact
    impulse); for good: a broken grip is not re-made. While a settle weld (hhweld_) holds anyone the grips do not break (settling
    loads the arm against a pinned pelvis). Returns the names released this step."""
    gone = []
    ticks = _GRIP_OVER.setdefault(data, {})
    pinned = any(
        data.eq_active[e] and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(WELD)
        for e in range(model.neq)
    )
    for e in range(model.neq):
        if not data.eq_active[e]:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if not name.startswith(GRIP):
            continue
        rows = [
            i
            for i in range(data.nefc)
            if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and data.efc_id[i] == e
        ]
        lim = (
            GRIP_BREAK_N if model.eq_obj1id[e] else ANCHOR_BREAK_N
        )  # a heel resting on the rug (world): a firmer friction hold
        over = (not pinned) and rows and float(np.linalg.norm(data.efc_force[rows[:3]])) > lim
        if not over:
            ticks.pop(name, None)
            continue
        ticks[name] = ticks.get(name, 0) + 1
        if ticks[name] * model.opt.timestep >= GRIP_BREAK_S:
            data.eq_active[e] = 0
            ticks.pop(name)
            gone.append(name)
    return gone


def _stepper(model, data, bodies):
    from robocare.physics import step as sim_contact

    grips = any(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(GRIP) for e in range(model.neq)
    )

    def advance():
        sim_contact.step(model, data)
        for b in bodies:
            b.step()
        if grips:
            grips_step(model, data)

    return advance


def load_openings(path=None):
    """The published openings ({key: record}) of a file (default: the household's); {} when it does not exist yet."""
    path = path or OPENINGS_FILE
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def apply_member_opening(h, key, frame=((0.0, 0.0, 0.0), 0.0), rec=None):
    """Put built member h into the published opening key ("<role>/<opening>") with the support's frame at frame = (point, yaw deg)
    in this model; leaves h._opening for member_body (its spring zero points come from the record). Returns the record."""
    from . import contact_body

    rec = rec or load_openings()[key]
    if rec["body_qhash"] != contact_body._skin_qhash(h):
        raise ValueError(f"the opening {key} was made for body {rec['body_qhash']}, not {contact_body._skin_qhash(h)}")
    io = h.jio
    d = h.data
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    Rf = R.from_euler("z", yaw, degrees=True)
    rp, rq = np.asarray(rec["root_rel"][:3]), np.asarray(rec["root_rel"][3:7])
    d.qpos[h.root_adr : h.root_adr + 3] = p + Rf.apply(rp)
    d.qpos[h.root_adr + 3 : h.root_adr + 7] = (Rf * R.from_quat(rq, scalar_first=True)).as_quat(scalar_first=True)
    spring = {}
    for bone, ax in rec["joints_deg"].items():
        names = io.dof_names(bone)
        d.qpos[io.qpos_idx(bone)] = np.radians([ax[n] for n in names])
        spring[bone] = np.radians([rec["spring_deg"][bone][n] for n in names])
    d.qvel[io.vslice] = 0
    h.mj.mj_kinematics(h.model, d)
    h._opening = dict(state=rec["posture"], spring=spring, file=OPENINGS_FILE)
    h._receive = rec.get("receive")
    h._hold = rec.get("hold") or ([rec["receive"]] if rec.get("receive") else [])
    h._finger_k = float(rec.get("finger_k") or 0.0)  # the open hand's finger tone the opening was settled with
    h._rest_finger_k = rec.get("rest_finger_k")  # the resting hands' finger tone floor it was settled with (None: none)
    h._carry_arms = list(rec.get("carry") or [])
    h._hold_legs = rec.get("hold_legs") or None
    return rec
