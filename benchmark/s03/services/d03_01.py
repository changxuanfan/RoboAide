"""Measure the leaf against the original opening, not an altered glass position."""

from . import reading as r
from .device_clear import clear_g1

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.8)


def prepare(b, setup):
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51


def spanning(a, b):
    covers, bad = r.screen(a, b)
    slide = r.joint(b, "insect_screen_slide")
    # The leaf runs on a fixed-height single-axis track. Keep the existing
    # coverage tolerance and require it against both current and initial gaps.
    original = 2.47 - slide <= 1.05 and 4.02 - slide >= 1.04 + a.state["glass"]
    still = abs(b.data.joint("insect_screen_slide").qvel[0]) < 0.025
    return covers and original and still and clear_g1(b), bad


def begin(b, setup):
    return r.Monitor(b, spanning, glass=r.joint(b, "shell_balcony_slider_door"))
