from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=1.75)
RUB = "rug_eraser_body"
PAD = "ct_shelf_notebook_body"
PEN = "ct_shelf_pen_body_01_obj_00"


def prepare(b, setup):
    r.place(b, RUB, [3.909, 1.809, 0.776])
    r.place(b, PAD, [3.185, 1.130, 0.020])
    r.place(b, PEN, [2.906, 0.329, 0.168])
    # Keep the tea set together on the entry bench, clear of the socks and purse.
    for k in ("ct_tray_wood_body", "teapot_body", "teapot_lid", "ct_cup_a_body", "ct_cup_b_body"):
        b.data.joint(k + "_free").qpos[:3] += [4.739, 0.038, 0.055]
