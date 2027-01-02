"""The old person (the S01 resident) in the other rooms of the home: the same body, his published contact shapes and his S01
wheelchair, in openings that S01 never loads.

His body is built exactly as S01 builds it (body_model.Human with RESIDENT_SHAPE, contact_body.install reads the published contact
shapes). Each posture was settled in advance and stored in robocare/resident/data/old_person_openings.json. The records come from
internal tools that are not part of this repository.

    make_old_person(prefix="p_", outfit=None)          the S01 resident's Human with his published shapes and hand sites (MJCF sites
                                                    on his hand bodies in these models only)
    apply_old_person_opening(h, key, frame=None)     put him (and his wheelchair's joints) into a published opening in a room
    old_person_body(model, data, h)                     his Body (robocare.resident.body.Body, posture from the record) + receiving arm
"""

import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare import paths

from . import handover, household_poses

OPENINGS_FILE = os.path.join(paths.PACKAGE, "resident", "data", "old_person_openings.json")
ANCHOR = "wheelchair_frame_r"  # the wheelchair's root body (S01's wheelchair opening is stored against it)


def make_old_person(prefix="p_", outfit=None):
    """The S01 resident exactly as S01 builds him (benchmark/s01/room.make_resident: RESIDENT_SHAPE, published contact shapes),
    in cloth shoes (out of bed), plus the hand sites."""
    from . import contact_body
    from .body_model import RESIDENT_MALE_CLOTH_SHOES, RESIDENT_SHAPE, RESIDENT_SHAPE_TARGETS, Human

    h = Human(
        prefix, **RESIDENT_SHAPE, shape_targets=RESIDENT_SHAPE_TARGETS, outfit=outfit or RESIDENT_MALE_CLOTH_SHOES
    )
    contact_body.install(h)  # published shapes, read only (UnpublishedBody if the environment builds another mesh)
    handover.install_sites(h)
    h.role = "old_person"
    return h


def old_person_body(model, data, h):
    """His Body (robocare.resident.body.Body: S01's body.yaml, 70 kg, the posture's S01 tone rules), the spring zeros from the opening
    applied on h (h._opening), plus the receiving arm's tone when the opening has one (h._receive)."""
    from .body import Body

    posture = (getattr(h, "_opening", None) or {}).get("state") or getattr(h, "_posture", None)
    b = Body(model, data, human=h, posture=posture)
    b.extra_hold = []
    for side in getattr(h, "_hold", None) or []:  # every posed arm is held (supported ones too: orientation and grip)
        handover.hold_arm(model, data, b, side, scale=1.0, finger_k=getattr(h, "_finger_k", None))
        b.extra_hold += handover.hold_bones(side)
    if getattr(h, "_head_hold", False):
        b.extra_hold += ["neck01", "head"]
    return b


def _support_joints(m):
    """Joints of the wheelchair and its cushion (everything but the anchor's free joint): {name: (qpos address, size, free)}."""
    out = {}
    for j in range(m.njnt):
        nm = m.joint(j).name
        if not nm.startswith("wheelchair"):
            continue
        b = int(m.jnt_bodyid[j])
        if m.body(b).name == ANCHOR:
            continue
        free = int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        out[nm] = (int(m.jnt_qposadr[j]), 7 if free else 1, free)
    return out


def _anchor_pose(m, d):
    b = m.body(ANCHOR).id
    return d.xpos[b].copy(), R.from_quat(d.xquat[b], scalar_first=True)


def load_openings():
    return household_poses.load_openings(OPENINGS_FILE)


def apply_old_person_opening(h, key, frame=None, rec=None):
    """Put the old person (built, bound to the room's model) into the published opening key ("old_person/<opening>").
    Wheelchair openings: his wheelchair must be in the model (S01's asset with prefix "wheelchair", its cushion "wheelchair_cushion");
    wherever the room put it, its joints (brakes, wheels, casters, footrests, cushion) are set from the record and he is placed relative
    to it. Sofa openings: frame = (seat cushion top centre point, yaw deg) of the room's sofa (the record's support frame).
    Leaves h._opening (spring zeros, posture) and h._receive for old_person_body. Returns the record."""
    from . import contact_body

    rec = rec or load_openings()[key]
    if rec["body_qhash"] != contact_body._skin_qhash(h):
        raise ValueError(f"the opening {key} was made for body {rec['body_qhash']}, not {contact_body._skin_qhash(h)}")
    m, d, io = h.model, h.data, h.jio
    rel = np.asarray(rec["root_rel"], float)
    if rec.get("anchor"):
        mujoco.mj_kinematics(m, d)
        pa, Ra = _anchor_pose(m, d)
        sj = _support_joints(m)
        for nm, v in rec["support_qpos"].items():
            if nm not in sj:
                continue
            a, n, free = sj[nm]
            if free:
                v = np.asarray(v, float)
                d.qpos[a : a + 7] = np.r_[
                    pa + Ra.apply(v[:3]), (Ra * R.from_quat(v[3:], scalar_first=True)).as_quat(scalar_first=True)
                ]
            else:
                d.qpos[a] = v
        root = np.r_[pa + Ra.apply(rel[:3]), (Ra * R.from_quat(rel[3:], scalar_first=True)).as_quat(scalar_first=True)]
    else:
        p, yaw = frame if frame is not None else (np.zeros(3), 0.0)
        Rf = R.from_euler("z", yaw, degrees=True)
        root = np.r_[
            np.asarray(p, float) + Rf.apply(rel[:3]),
            (Rf * R.from_quat(rel[3:], scalar_first=True)).as_quat(scalar_first=True),
        ]
    d.qpos[h.root_adr : h.root_adr + 7] = root
    spring = {}
    for bone, ax in rec["joints_deg"].items():
        names = io.dof_names(bone)
        d.qpos[io.qpos_idx(bone)] = np.radians([ax[n] for n in names])
        spring[bone] = np.radians([rec["spring_deg"][bone][n] for n in names])
    d.qvel[:] = 0
    mujoco.mj_kinematics(m, d)
    h._opening = dict(state=rec["posture"], spring=spring, file=OPENINGS_FILE)
    h._receive = rec.get("receive")
    h._hold = rec.get("hold") or []
    h._finger_k = float(rec.get("finger_k") or 0.0)  # the open hand's finger tone the opening was settled with
    return rec


def weld_xml(h):
    """An inactive pelvis weld, used while an opening is being settled. It is off in every published opening."""
    return f'<weld name="{household_poses.WELD}{h.prefix}" body1="world" body2="{h.prefix}root" active="false"/>'
