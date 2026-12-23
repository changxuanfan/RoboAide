"""Service openings starting in the nursery."""
from math import sqrt

from roboaide.harness.service import OpeningSpec

from . import configure, xyz

OPENINGS = {f"H06-{i:02d}": OpeningSpec(".from_s06.prepare") for i in range(1, 6)}


def prepare(b, setup):
    key = setup["service"]
    stage, opening, keep = {}, {}, []
    if key in {"H06-02", "H06-03"}:
        stage["s06/nursing_pillow_body"] = xyz("s06", (3.25, 1.5485, .002, 1., 0., 0., 0.))
    if key == "H06-01":
        # Keep loose toys out of the occupied crib.
        stage["s06/plush_hippo_body"] = xyz("s06", (2.225, .19, .49))
        keep.extend(["s06/rattle_bird_body", "s06/rattle_bunny_body"])
    elif key == "H06-02":
        # Move the entire cart and its loose contents together to the left of the pad.
        from benchmark.s06.adapter import _carried_rows, _root_body

        for row in ("care_cart", *_carried_rows({}, "care_cart")):
            name = "s06/" + _root_body(row)
            position = b.data.body(name).xpos.copy()
            position[:2] += (-1.33, .07)
            stage[name] = position
        keep.append("s03/console_tissues_body")
    elif key == "H06-03":
        # Leave the front right corner for the packet. The stack travels with its box.
        for name in ("s06/wipes_warmer_stack", "s06/wipes_warmer_box"):
            position = b.data.body(name).xpos.copy()
            position[1] += .118
            stage[name] = position
        keep.append("s03/console_tissues_body")
    elif key == "H06-04":
        stage["s06/cup_bamboo_body"] = xyz("s06", (2.225, .19, .49, 1., 0., 0., 0.))
        opening["s02/dishwasher_door"] = 1.565
        keep.extend(["s02/dishwasher_door", "s03/console_tiffin_body"])
    else:
        # Lay the two search targets flat, with no books or other props on top.
        q = sqrt(.5)
        stage["s06/rack_book_stars_body"] = xyz("s03", (7.85, 1.6135, .475, q, -q, 0., 0.))
        stage["s05/shelf_book_bird_atlas_book"] = xyz("s05", (1.1902, 1.38, .343, 1., 0., 0., 0.))
        stage["s06/rack_book_whale_body"] = xyz("s06", (2.54, .1905, .514, .5, -.5, -.5, .5))
    configure(b, setup, dict(stage=stage, opening=opening, keep=keep))
