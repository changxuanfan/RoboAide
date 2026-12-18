from benchmark.home.service import configure

from .apartment import CHAIR

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
TRAY = "s03/ct_tray_wood_body"
POT = "s03/teapot_body"
LID = "s03/teapot_lid"
DISHES = ("s03/f_dish_1x_body", "s03/f_dish_1_body")
CUPS = ("s03/ct_cup_a_body", "s03/ct_cup_b_body")
BOOKS = ("s03/f_book_0_body", "s03/reading_book_body")
FRUIT = ("s02/persimmon_body", "s02/persimmon_2_body")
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
