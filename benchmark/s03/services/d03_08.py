import math

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=1.0)
FRAME = "bs_family_photo_frame"
GLASS = "f_magnifier_1_body"
DISH = ("f_dish_1_body", "f_dish_1x_body")
SIDE = "old_person_c_table_table"
KIT = "ctable_pills_base"
AID = "ctable_hearing_case_base"


def prepare(b, setup):
    # Existing movable surface, clear of rug, sofa, newspaper and feet. Keep all
    # original contents independently supported. Do not move the seated person.
    r.place(b, SIDE, [1.59, 2.84, 0.002])
    r.place(b, KIT, [1.435, 2.687, 0.655], [2**-0.5, 0.0, 0.0, 2**-0.5])
    r.place(b, AID, [1.536, 2.791, 0.655])
    r.place(b, FRAME, [4.923, 1.682, 0.622], [2**-0.5, 0.0, 0.0, 2**-0.5])
    r.place(b, GLASS, [4.922, 1.817, 0.619])
    r.place(b, DISH[0], [2.448, 1.524, 0.401])
    r.place(b, DISH[1], [3.188, 1.718, 0.401])
    # Keep the tea set together on the entry bench, clear of the socks and purse.
    for k in ("ct_tray_wood_body", "teapot_body", "teapot_lid", "ct_cup_a_body", "ct_cup_b_body"):
        b.data.joint(k + "_free").qpos[:3] += [4.739, 0.038, 0.055]
    b.data.joint("shell_switch_panel_living_2_knob").qpos[0] = math.radians(120)
