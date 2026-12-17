"""Occupied-room entry: the entrance starts and stays bolted."""

import math

from . import reading as r
from .device_clear import clear_g1
from .s03_checks import disturbed, lost, mark

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.8)
TIN = "console_tiffin_body"
LETTER = "console_envelope_body"
PURSE = "bench_purse_body"
BENCH = "entry_bench_bench"


def prepare(b, setup):
    b.data.joint(TIN + "_free").qpos[:3] = [7.91, 1.08, 0.004]
    b.data.joint("shell_front_door_deadbolt").qpos[0] = math.pi / 2


def delivery(a, b):
    secured = b.obs("front_door_deadbolt.label") == "locked" and b.obs("front_door_deadbolt.settled")
    purse_away = b.data.body(PURSE).xpos[2] > 0.83 and a.resting(b, PURSE, "console_carcass")
    placed = [b.data.body(k).xpos[2] > 0.43 and a.resting(b, k, BENCH) for k in (TIN, LETTER)]
    invalid = b.obs("front_door.open") or not secured or (any(placed) and not a.state["vacant"])
    if a.fraction(b, PURSE, BENCH) < 0.05:
        a.state["vacant"] = True
    invalid |= disturbed(b, a.state["protected"], 0.012)
    invalid |= any(lost(b, item, -0.02) for item in (TIN, LETTER, PURSE))
    done = all(placed) and purse_away and r.upright(b, TIN) > 0.94 and clear_g1(b)
    return done, invalid


def begin(b, setup):
    # The envelope is a sealed rigid asset. Do not claim to detect damage to a non-modelled seal.
    if b.model.body(LETTER).jntnum[0] != 1:
        raise ValueError("Expected the sealed letter asset")
    return r.Monitor(b, delivery, 0.45, vacant=False, protected=mark(b, ["console_purse_body"]))
