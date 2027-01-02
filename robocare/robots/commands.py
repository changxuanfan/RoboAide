"""Robot command declarations and structural checks shared by the drivers."""

import inspect
import math

from robocare.harness.agent.prompts import text
from robocare.harness.agent.schema import suggest

MOTION_OPS = {
    "base_velocity",
    "joints",
    "gripper",
    "native",
    "submit",
    "home",
    "set_posture",
    "set_base_height",
    "set_torso_rpy",
}


def driver_ops(rob):
    """{op: (callable, description)}. The common ones pass through to lineup.Robot; the robot-specific ones pass through to each
    package's Driver (or its manufacturer interface object)."""
    drv, name = rob.driver, rob.name
    ops = dict(
        base_velocity=(rob.base_velocity, text("robot/op/base_velocity")),
        joints=(rob.joints, text("robot/op/joints")),
        gripper=(rob.gripper, text("robot/op/gripper")),
        estop=(rob.estop, text("robot/op/estop")),
    )
    if name == "stretch3":
        ops["native"] = (None, text("robot/op/native"))
    if name == "tiago_dual":
        ops["home"] = (drv.return_home, text("robot/op/home"))
    if name == "rby1a":
        ops["submit"] = (None, text("robot/op/submit"))
        ops["cancel"] = (None, text("robot/op/cancel"))
        ops["ik"] = (drv.ik, text("robot/op/ik"))
        ops["ft"] = (drv.ft, text("robot/op/ft"))
        ops["tare"] = (drv.tare, text("robot/op/tare"))
        ops["set_base_acceleration"] = (drv.set_base_acceleration, text("robot/op/set_base_acceleration"))
    if name == "g1":
        ops["set_posture"] = (drv.groot.set_posture, text("robot/op/set_posture"))
        ops["set_base_height"] = (drv.groot.set_base_height, text("robot/op/set_base_height"))
        ops["set_torso_rpy"] = (drv.groot.set_torso_rpy, text("robot/op/set_torso_rpy"))
    return ops


STRETCH_NATIVE = dict(
    base=(
        "translate_by",
        "rotate_by",
        "set_velocity",
        "set_translate_velocity",
        "set_rotational_velocity",
        "enable_guarded_mode",
        "disable_guarded_mode",
        "stop",
    ),
    lift=(
        "move_to",
        "move_by",
        "set_velocity",
        "enable_guarded_mode",
        "disable_guarded_mode",
        "set_soft_motion_limit_min",
        "set_soft_motion_limit_max",
        "stop",
    ),
    arm=(
        "move_to",
        "move_by",
        "set_velocity",
        "enable_guarded_mode",
        "disable_guarded_mode",
        "set_soft_motion_limit_min",
        "set_soft_motion_limit_max",
        "stop",
    ),
    head=("move_to", "move_by"),
    end_of_arm=("move_to", "move_by", "stow"),
    robot=("push_command", "set_sentry", "stow", "stop", "is_moving"),
)


def parameters(fn):
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return []
    return [
        p.name + ("" if p.default is inspect.Parameter.empty else "=" + repr(p.default))
        for p in sig.parameters.values()
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
    ]


def nonfinite_text(value, path=""):
    """The path of the first text in a JSON-like value that reads as NaN or infinity ("nan", "inf", "1e999"), or None."""
    if isinstance(value, str):
        try:
            return path if not math.isfinite(float(value)) else None
        except ValueError:
            return None
    if isinstance(value, dict):
        for k, v in value.items():
            r = nonfinite_text(v, f"{path}.{k}" if path else str(k))
            if r is not None:
                return r
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            r = nonfinite_text(v, f"{path}[{i}]")
            if r is not None:
                return r
    return None


# Driver methods use signature.bind. These operations do not have a Python
# signature matching the wire format. Validate them before any side effects.
FIELDS = {
    "state": (),
    "capabilities": (),
    "camera_info": ("camera",),
    "depth": ("camera",),
    "job": ("call_id",),
    "stop": ("call_id",),
    "wait_events": ("call_ids", "timeout_s"),
    "action_batch": ("actions",),
    "native": ("component", "method", "args"),
    "submit": ("command",),
}


def invalid_fields(op, data):
    bad = nonfinite_text(data)
    if bad is not None:
        return f"data.{bad}: must be a finite number"
    if "wait" in data and not isinstance(data["wait"], bool):
        return "wait must be true or false"
    if op in FIELDS:
        for key in data:
            if key != "wait" and key not in FIELDS[op]:
                return f"unknown data.{key}{suggest(key, FIELDS[op])}"
    if op in ("job", "stop") and (not isinstance(data.get("call_id"), str) or not data["call_id"].strip()):
        return "data.call_id must be a non-empty string"
    if (
        op in ("camera_info", "depth")
        and "camera" in data
        and (not isinstance(data["camera"], str) or not data["camera"].strip())
    ):
        return "data.camera must be a non-empty string"
    if op == "wait_events" and "call_ids" in data:
        ids = data["call_ids"]
        if not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i.strip() for i in ids):
            return "data.call_ids must be a non-empty array of action IDs"
    return None
