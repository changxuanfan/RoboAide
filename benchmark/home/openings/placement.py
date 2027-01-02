"""Shared placement and door setup for connected-home requests."""

import mujoco
import numpy as np
from scipy.optimize import least_squares

from robocare.room_view import kinematics


def stage_hinge(m, d, prefix, angle):
    """Place the passive door and its closer together before settling, with the linkage intact."""
    e = m.equality(prefix + "closer_link").id
    i, j = m.eq_obj1id[e], m.eq_obj2id[e]
    p, q = m.eq_data[e, :3], m.eq_data[e, 3:6]

    def residual(x):
        d.joint(prefix + "closer_arm").qpos[0], d.joint(prefix + "closer_forearm").qpos[0] = x
        kinematics(m, d)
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
        from benchmark.shared.care import move_seated

        x, y, heading = spec["seat_origin"] if "seat_origin" in spec else (*spec["chair"], 90.0)
        move_seated(d, (x, y), heading - 90.0)
    for name, value in spec.get("opening", {}).items():
        d.joint(name).qpos[:] = value
    for name, position in spec.get("stage", {}).items():
        body = m.body(name).id
        j = int(m.body_jntadr[body])
        if (
            m.body_rootid[body] != body
            or j < 0
            or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
            or len(position) not in (3, 7)
        ):
            raise ValueError(f"expected a free body and a position or pose for {name}")
        d.joint(j).qpos[: len(position)] = position
        keep.append(name)
    setup["keep_awake"] = keep
    mujoco.mj_forward(m, d)
