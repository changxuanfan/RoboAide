"""Actual chair rotation, not apparent bearing change through translation."""

import math

import numpy as np

from . import reading as r
from .s03_checks import clear, touch, who

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.LAP)
SETUP = dict(settle_s=1.65)
FRAME = "wheelchair_frame_r"


def prepare(b, setup):
    for side in "lr":
        for kind in ("brake", "shoearm", "shoe", "roller"):
            b.data.joint(f"wheelchair_{kind}_{side}").qpos[0] = 0.0


def settle(a, b):
    ok, blocked = r.turn(a, b)
    frame = b.data.body(FRAME)
    yaw = frame.xmat.reshape(3, 3)[:2, 0]
    yaw = yaw / np.linalg.norm(yaw)
    turned = float(yaw @ a.state["yaw"]) < math.cos(math.radians(8))
    moved = np.linalg.norm(frame.xpos[:2] - a.state["start"]) > 0.15
    contact = touch(b, who(a, b, "person"), who(a, b, "robot"))
    return ok and turned and clear(a, b, FRAME), blocked or moved or contact


def begin(b, setup):
    frame = b.data.body(FRAME)
    axis = frame.xmat.reshape(3, 3)[:2, 0]
    return r.Monitor(
        b,
        settle,
        0.4,
        bearing=r.heading(b),
        start=frame.xpos[:2].copy().tolist(),
        yaw=(axis / np.linalg.norm(axis)).tolist(),
    )
