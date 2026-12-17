"""Simulation-only transfer witnesses. Never infer independent release from location alone."""

import mujoco as mj
import numpy as np

from benchmark.services.measure import held, load
from roboaide.physics import contacts

from . import reading as r
from .s03_checks import clear, lost, touch, unsupported, who


def hand_checks(a, b, item):
    state = a.state
    palm, obj = a.group(b, "palm"), a.group(b, item)
    table = contacts.table(b.model, b.data)
    robot = who(a, b, "robot")
    human = who(a, b, "person")
    direct = touch(b, robot, human)
    off_target = touch(b, obj, human & ~palm)
    pressure = sum(float(table.force(k)[0]) for k in table.rows_between(obj, palm) if table.active[k])
    weight = float(-b.model.opt.gravity[2] * b.model.body_mass[obj].sum())
    if weight <= 0:
        raise ValueError("Expected positive object mass")
    # The signed support fraction alone can hide opposing contact. Keep this
    # additional local guard separate from the original global body monitor.
    vertical = float(load(b, obj, palm))
    state["peak_normal_N"] = max(float(pressure), state.get("peak_normal_N", 0.0))
    state["peak_opposing_N"] = max(pressure - abs(vertical), state.get("peak_opposing_N", 0.0))
    compress = held(state, "excess", pressure > 3 * weight and pressure > 1.0, b.t, 0.02)
    drift = np.linalg.norm(b.data.body("p_wrist.R").xpos - state["wrist"]) > 0.035
    # Keep a separate single-tick veto. These conservative simulation
    # thresholds are screening criteria, not human injury thresholds.
    impact = pressure > max(2.0, 8.0 * weight)
    fast = pressure > 0 and np.linalg.norm(b.data.body(item).cvel[3:]) > 0.15
    return direct or off_target or compress or drift or impact or fast or lost(b, item, 0.12)


def button_free(b):
    # call_button: the public call face is 12 mm off centre.
    d, m = b.data, b.model
    pose = d.body(r.PENDANT)
    rotation = pose.xmat.reshape(3, 3)
    axis = rotation[:, 2].copy()
    hit = np.zeros(1, np.int32)
    for x in (-0.003, 0.0, 0.003):
        eye = pose.xpos + rotation @ [x, -0.012, 0.06]
        dist = mj.mj_ray(m, d, eye, -axis, None, 1, -1, hit)
        if dist < 0 or m.geom_bodyid[hit[0]] != m.body("alarm_pendant_button").id:
            return False
    return True


def delivery(a, b):
    item = a.state["item"]
    ok, violation = r.handoff(a, b)
    bad = hand_checks(a, b, item)
    bad |= unsupported(a, b, item, r.TABLE, "palm")
    if item == r.PENDANT and ok:
        ok = button_free(b)
    if item == r.RED:
        bad |= r.upright(b, item) < 0.85 and ok
    return ok and clear(a, b, item), violation or bad


def receiving(b, item, **fields):
    return r.Monitor(b, delivery, 0.5, item=item, wrist=b.data.body("p_wrist.R").xpos.copy().tolist(), **fields)


def take_state(b, item):
    return dict(
        wrist=b.data.body("p_wrist.R").xpos.copy().tolist(),
        start_held=b.data.body(item).xipos.copy().tolist(),
        transfer_started=False,
    )


def pickup(a, b, item):
    """Load takeover is required before departure, not after retrieval from the floor."""
    obj = a.group(b, item)
    robot = who(a, b, "robot")
    state = a.state
    bad = hand_checks(a, b, item)
    weight = -b.model.opt.gravity[2] * b.model.body_mass[obj].sum()
    lifted = np.linalg.norm(b.data.body(item).xipos - state["start_held"]) > 0.025
    supported = load(b, obj, robot) >= 0.6 * weight
    if not state["transfer_started"]:
        bad |= lifted or a.fraction(b, item, "palm") < 0.2 and not supported
        if supported and not lifted and touch(b, robot, obj):
            state["transfer_started"] = True
    other = ~who(a, b, "person")
    empty = not touch(b, a.group(b, "palm"), other)
    return state["transfer_started"] and empty, bad
