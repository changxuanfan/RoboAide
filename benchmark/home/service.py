"""Room-independent openings for services in a single occupied apartment."""
import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

CASTS = {
    "x01": {"old_person": "s01/armchair"},
    "x02": {"old_person": "s02/old_person_table"},
    "x04": {"old_person": "s04/vanity_aside"},
    "x05": {"child": "s05/stand@floor"},
    "x06_mother": {"mother": "s06/glider"},
    "x06": {"mother": "s06/glider", "baby": "s06/crib"},
}


def stage_hinge(m, d, prefix, angle):
    """Place the passive door and its closer together before settling, with the linkage intact."""
    e = m.equality(prefix + "closer_link").id
    i, j = m.eq_obj1id[e], m.eq_obj2id[e]
    p, q = m.eq_data[e, :3], m.eq_data[e, 3:6]

    def residual(x):
        d.joint(prefix + "closer_arm").qpos[0], d.joint(prefix + "closer_forearm").qpos[0] = x
        mujoco.mj_kinematics(m, d)
        return (d.xpos[i] + d.xmat[i].reshape(3, 3) @ p - d.xpos[j] - d.xmat[j].reshape(3, 3) @ q)[:2]

    x = np.zeros(2)
    for a in np.linspace(0, angle, 6):
        d.joint(prefix + "door").qpos[0] = a
        x = least_squares(residual, x, gtol=1e-10).x
        if not np.linalg.norm(residual(x)) < 1e-5:
            raise ValueError(f"unmatched door closer {prefix}")


def configure(b, setup, spec):
    """Apply a declared opening from a service prepare hook. HOME performs the sleep pass and warm-up."""
    m, d = b.model, b.data
    if b.t:
        raise RuntimeError("an opening requires a fresh apartment")
    keep = list(setup.get("keep_awake", ())) + list(spec.get("keep", ()))
    doors = dict(spec.get("doors", {}))
    if "hinge" in spec:
        doors["door_"] = spec["hinge"]
    for prefix, angle in doors.items():
        stage_hinge(m, d, prefix, angle)
        keep.append(prefix + "leaf")
    if "seat_origin" in spec or "chair" in spec:
        # Move the complete dining assembly rigidly, retaining the original seat and wheel contacts.
        p0 = d.joint("wheelchair_frame_r_free").qpos[:3].copy()
        x, y, heading = spec["seat_origin"] if "seat_origin" in spec else (*spec["chair"], 90.)
        rot = Rotation.from_euler("z", heading - 90., degrees=True)
        for name in ("wheelchair_frame_r_free", "wheelchair_cushion_cushion_free", "p_root"):
            q = d.joint(name).qpos
            q[:3] = np.r_[x, y, p0[2]] + rot.apply(q[:3] - p0)
            q[3:] = (rot * Rotation.from_quat(q[3:], scalar_first=True)).as_quat(scalar_first=True)
    for name, value in spec.get("opening", {}).items():
        d.joint(name).qpos[:] = value
    for name, position in spec.get("stage", {}).items():
        body = m.body(name).id
        j = int(m.body_jntadr[body])
        if (m.body_rootid[body] != body or j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
                or len(position) not in (3, 7)):
            raise ValueError(f"expected a free body and a position or pose for {name}")
        d.joint(j).qpos[:len(position)] = position
        keep.append(name)
    setup["keep_awake"] = keep
    mujoco.mj_forward(m, d)


def awake(people, setup):
    """Keep the same residents, occupied supports and staged props active in both matched arms."""
    roots = [person["prefix"] + "root" for person in people.values()]
    if "old_person" in people:
        roots.extend(["wheelchair_frame_r", "wheelchair_cushion_cushion"])
        if people["old_person"]["room"] == "s04":
            roots.append("s04/bath_door_leaf")
    return roots + list(setup.get("keep_awake", ()))
