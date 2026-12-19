import math

from roboaide.render.presets import DSEG7

LCD = "kitchen_scale_lcd"


def panel(body):
    return dict(
        body=body,
        object="Scale LCD window",
        emit=0.75,
        text=dict(size=(668, 248), font=DSEG7, px=176, fg=(0.93, 1.0, 0.96, 1), bg=(0.001, 0.003, 0.003, 1)),
    )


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
        self.last = None
        self.world = world
        self.device = world.behaviors["kitchen_scale"]
        self.write = world.writer("text", LCD, "scale_lcd")

    def sample(self):
        # DialScale samples (pointer - p0) minus (dial - d0) every 10 ms.
        # No knowledge of the item, load mass, history, settling or acceptance limits.
        signal = self.device.s
        value = signal["grams"], signal["overload"]
        if value == self.last and self.world.visual_state.get("text:" + LCD) == self.text:
            return
        self.last = value
        self.text = digits(*value)
        self.write(self.text)
