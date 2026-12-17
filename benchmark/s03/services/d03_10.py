import numpy as np

from . import reading as r
from .s03_checks import box, clear

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.9)
WALK = ("shoes_outdoor_left_body", "shoes_outdoor_right_body")
SLIP = ("slippers_left_body", "slippers_right_body")
FLAT = ("foyer_flat_l_body", "foyer_flat_r_body")
LOAFER = ("foyer_loafer_left_body", "foyer_loafer_right_body")


def separated(d):
    # Either order and diagonal arrangements are valid. Reject a third
    # shoe inside the open disk with a pair as its diameter.
    pairs = [[d.body(k).xpos[:2] for k in names] for names in (SLIP, LOAFER)]
    for (first, second), other in (pairs, pairs[::-1]):
        delta = second - first
        span = delta @ delta
        for p in other:
            offset = p - first
            if 0 < offset @ delta < span and offset @ (p - second) < 0:
                return False
    return True


def shoes(a, b):
    d = b.data

    def in_strip(pair, x0, x1, y0, y1, z, gap):
        boxes = [d.body(k) for k in pair]
        return np.linalg.norm(boxes[0].xpos - boxes[1].xpos) < gap and all(
            x0 < item.xpos[0] < x1
            and y0 < item.xpos[1] < y1
            and abs(item.xpos[2] - z) < 0.017
            and np.linalg.norm(item.cvel[3:]) < 0.018
            and r.upright(b, k) > 0.9
            for item, k in zip(boxes, pair)
        )

    ok = (
        in_strip(WALK, 7.14, 8.03, 1.0, 1.38, 0, 0.32)
        and in_strip(FLAT, 7.18, 8.03, 1.5, 1.84, 0.118, 0.3)
        and all(a.resting(b, k, "entry_bench_bench") for k in FLAT)
        and in_strip(SLIP, 5.94, 6.77, 0.09, 0.47, 0, 0.40)
        and in_strip(LOAFER, 5.94, 6.77, 0.13, 0.405, 0, 0.32)
    )
    if not ok:
        return False, False
    if "floor" not in a.masks:
        a.masks["floor"] = r.mask(
            b.model, 0, *(i for i in range(1, b.model.nbody) if b.model.body(i).name.startswith("world__cell"))
        )
    for item in WALK + SLIP + LOAFER:
        if a.fraction(b, item, "floor") < 0.8:
            return False, False
    # Preserve a clear central strip in addition to the historical center test.
    for item in SLIP + LOAFER:
        if box(a, b, item)[1][1] >= 0.52:
            return False, False
    for item in WALK:
        if box(a, b, item)[0][1] <= 0.90:
            return False, False
    return separated(d) and clear(a, b, *SLIP, *LOAFER, *WALK, *FLAT), False


def begin(b, setup):
    return r.Monitor(b, shoes, 0.5)
