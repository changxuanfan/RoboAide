"""Set tea and fruit by the sofa while keeping the covered teapot together."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import local, upright

from .apartment import CHAIR
from .apartment_x_lounge import Apartment, disjoint

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
TABLE = "s03/coffee_table_table"
TRAY = "s03/ct_tray_wood_body"
POT = "s03/teapot_body"
LID = "s03/teapot_lid"
DISHES = ("s03/f_dish_1x_body", "s03/f_dish_1_body")
CUPS = ("s03/ct_cup_a_body", "s03/ct_cup_b_body")
BOOKS = ("s03/f_book_0_body", "s03/reading_book_body")
FRUIT = ("s02/persimmon_body", "s02/persimmon_2_body")
ISLAND = "s02/peninsula_carcass"
CARGO = (TRAY, POT, LID, *CUPS, *FRUIT)
STAGE = {
    # Retain both original books and dishes in their settled lounge positions.
    # Placing books in the tray footprint blocks its return with the pot aboard.
    TRAY: [-1.571, 5.772, .777], POT: [-1.6294, 5.7928, .7872], LID: [-1.6293, 5.7927, .7874],
    CUPS[0]: [-3.715, 4.935, .901], CUPS[1]: [-3.715, 5.115, .902],
    FRUIT[0]: [-3.599, 4.925, .901], FRUIT[1]: [-3.601, 5.056, .901],
    "s02/glass_old_person_body": [-2.18, 5.523, .762],
}


def prepare(b, setup):
    configure(b, setup, dict(seat_origin=CHAIR, stage=STAGE, keep=[*DISHES, *BOOKS]))


def begin(b, setup):
    return Apartment(b, snack, .4, anchors=(TABLE, ISLAND, *DISHES), cargo=CARGO, chair=b.data.body("wheelchair_frame_r").xpos.tolist(),
                   lid=local(b, POT, b.data.body(LID).xipos).tolist(),
                   pot=local(b, TRAY, b.data.body(POT).xipos).tolist())


def snack(a, b):
    def pos(body):
        return b.data.body(body).xipos

    wc = b.sim.behaviors["wheelchair"].s
    moved = np.linalg.norm(b.data.body("wheelchair_frame_r").xpos - a.state["chair"]) > .03
    # The lid seat is about 85 mm across. Keep the lid over the aperture and
    # the teapot within the tray rim, allowing sliding and brief unloading.
    lid = local(b, POT, pos(LID)) - a.state["lid"]
    pot = local(b, TRAY, pos(POT))
    bad = (moved or not (wc["brake_l"] and wc["brake_r"])
           or np.linalg.norm(lid) > .04 or upright(b, POT) < .9
           or abs(pot[0]) > .17 or abs(pot[1]) > .12 or abs(pot[2] - a.state["pot"][2]) > .04)

    # Brief unloading without a break in containment is distinct from carrying the pot separately.
    bad |= (np.linalg.norm(lid) > .012 or abs(pot[2] - a.state['pot'][2]) > .012
            or not a.touching(b, POT, TRAY) or not a.touching(b, LID, POT))
    def one(pair, destinations):
        return any(any(a.resting(b, pair[i], goal) for goal in destinations)
                   and a.resting(b, pair[1-i], ISLAND) for i in (0, 1))
    available = any(a.resting(b, book, TABLE) and disjoint(a.edges(b, book), a.edges(b, TRAY))
                    and pos(book)[2] > .398 for book in BOOKS)
    ok = (a.resting(b, TRAY, TABLE) and pos(TRAY)[2] > .398 and a.resting(b, POT, TRAY)
          and a.resting(b, LID, POT) and all(a.resting(b, n, TABLE) for n in DISHES)
          and all(upright(b, n) > .93 for n in (*CUPS, *DISHES))
          and one(CUPS, (TRAY,)) and one(FRUIT, DISHES) and available)
    return bool(ok), bool(bad)
