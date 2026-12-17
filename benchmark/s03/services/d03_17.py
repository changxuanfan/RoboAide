"""Preserve both sets' roles and the original shelf, with one continuous quiet trial."""

import numpy as np

from . import reading as r
from .s03_checks import clear, lost

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=0.9)
RADIO = "bs_pocket_radio_body"


def listening(a, b):
    small = b.sim.behaviors["radio"].s
    volume = b.sim.behaviors["bs_pocket_radio_volume"].s
    here = b.data.body(RADIO).xpos
    at_table = here[0] > b.data.body(r.TABLE).xpos[0] and 0.36 < here[2] < 0.44 and a.resting(b, RADIO, r.TABLE)
    ready = at_table and small["running"] and volume["index"] == 0 and clear(a, b, RADIO)
    if r.held(a.state, "playing", ready, b.t, 2.0):
        a.state["worked"] = True
    returned = (
        abs(here[2] - 1.48) < 0.025
        and a.resting(b, RADIO, "bookshelf_case")
        and np.linalg.norm(here[:2] - a.state["shelf"]) < 0.14
    )
    done = (
        a.state.get("worked", False)
        and not small["on"]
        and returned
        and r.upright(b, RADIO) > 0.95
        and clear(a, b, RADIO)
    )
    changed = any(abs(r.joint(b, k) - v) > 0.05 for k, v in a.state["reference"].items())
    return done, changed or volume["index"] != 0 or lost(b, RADIO, 0.25)


def begin(b, setup):
    reference = {k: r.joint(b, k) for k in ("mu_radio_tuning", "mu_radio_volume", "mu_radio_band")}
    return r.Monitor(b, listening, 0.45, reference=reference, shelf=b.data.body(RADIO).xpos[:2].copy().tolist())
