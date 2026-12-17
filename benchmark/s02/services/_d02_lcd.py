"""D02-only housing display. An optical consumer of the stock spring scale, not a balance."""

import math

import numpy as np

from roboaide.render.presets import DSEG7

LCD = "kitchen_scale_lcd"
ORIGIN = np.array([0.0, -0.07430257012715688, 0.09050898659855929])
RIGHT = np.array([1.0, 0.0, 0.0])
UP = np.array([0.0, 0.2544932992796438, 0.9670745372626464])
FRONT = np.cross(RIGHT, UP)


def panel(body):
    return dict(
        body=body,
        object="Scale LCD window",
        emit=0.75,
        text=dict(size=(668, 248), font=DSEG7, px=176, fg=(0.93, 1.0, 0.96, 1), bg=(0.001, 0.003, 0.003, 1)),
    )


def landmarks(housing):
    """Active window corners, centre and printed unit, using the actual instrument transform."""
    for x, y in ((-48, -36.75), (38, -36.75), (38, -10.75), (-48, -10.75), (-5, -23.75), (44, -24)):
        point = ORIGIN + 0.001 * (x * RIGHT + y * UP + 7.30 * FRONT)
        yield housing.xpos + housing.xmat.reshape(3, 3) @ point


def digits(grams, overload):
    """One-gram resolution; round halves away from zero without a negative zero."""
    if not math.isfinite(grams):
        return "----"
    if overload or grams > 9999:
        return "Hi"
    if grams < -999:
        return "Lo"
    value = math.floor(abs(grams) + 0.5)
    return str(-value if grams < 0 else value)


class ScaleLCD:
    def __init__(self, world):
        self.device = world.behaviors["kitchen_scale"]
        self.write = world.writer("text", LCD, "scale_lcd")

    def sample(self):
        # DialScale samples (pointer - p0) minus (dial - d0) every 10 ms.
        # No knowledge of the item, load mass, history, settling or acceptance limits.
        signal = self.device.s
        self.write(digits(signal["grams"], signal["overload"]))
