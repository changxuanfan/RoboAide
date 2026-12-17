import numpy as np

from benchmark.services.measure import local

from . import reading as r
from .d03_25 import pressed
from .s03_checks import box, clear, stationary, unsupported
from .s03_transfer import pickup, take_state

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=1.75)
DRAW = "media_unit_drawer"
RUB = "rug_eraser_body"
PAD = "ct_shelf_notebook_body"
PEN = "ct_shelf_pen_body_01_obj_00"
BOOK = "reading_book_body"
TV = "remote_tv_remote"
CARD = "mu_drawer_cards_pack"


def prepare(b, setup):
    r.place(b, RUB, [3.909, 1.809, 0.776])
    r.place(b, PAD, [3.185, 1.130, 0.020])
    r.place(b, PEN, [2.906, 0.329, 0.168])
    # Keep the tea set together on the entry bench, clear of the socks and purse.
    for k in ("ct_tray_wood_body", "teapot_body", "teapot_lid", "ct_cup_a_body", "ct_cup_b_body"):
        b.data.joint(k + "_free").qpos[:3] += [4.739, 0.038, 0.055]


def relative(b):
    return local(b, DRAW, np.stack([b.data.body(k).xpos for k in (CARD, "mu_drawer_cards_deck")]))


def write(a, b):
    d = b.data
    blocked = (
        np.max(np.linalg.norm(relative(b) - a.state["card"], axis=1)) > 0.010
        or abs(r.joint(b, "mu_drawer_cards_lid") - a.state["lid"]) > 0.03
        or pressed(a, b)
    )
    center = d.body(r.TABLE).xpos[0]
    done = (
        r.joint(b, DRAW) < 0.01
        and a.resting(b, RUB, DRAW)
        and all(d.body(k).xpos[0] > center + 0.12 for k in (PEN, PAD))
        and all(d.body(k).xpos[0] < center - 0.18 for k in (BOOK, TV))
        and all(d.body(k).xpos[2] > 0.38 and a.resting(b, k, r.TABLE) for k in (BOOK, TV, PEN, PAD))
        and r.upright(b, PAD) > 0.96
        and stationary(b, BOOK)
    )
    taken, bad = pickup(a, b, RUB)
    bad |= unsupported(a, b, RUB, "palm", DRAW)
    if done:
        bounds, top = box(a, b, PAD)
        left, right = box(a, b, PEN)
        distance = np.maximum(0, np.maximum(bounds - right, left - top))
        beside = np.max(distance[:2]) < 0.12 and np.any(distance[:2] > 0.001)
        done = beside and clear(a, b, RUB, PAD, PEN, BOOK, TV)
    return done and taken, blocked or bad


def begin(b, setup):
    return r.Monitor(
        b, write, 0.45, card=relative(b).tolist(), lid=r.joint(b, "mu_drawer_cards_lid"), **take_state(b, RUB)
    )
