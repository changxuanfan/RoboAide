"""Seated activities around the coffee table."""

from . import place


def move_tea(b):
    # Keep the tea set together on the entry bench.
    for name in ("ct_tray_wood_body", "teapot_body", "teapot_lid", "ct_cup_a_body", "ct_cup_b_body"):
        b.data.joint(name + "_free").qpos[:3] += [4.739, 0.038, 0.055]


def call(b, setup):
    b.sim.behaviors["tv"].set_initial_power(True)
    place(b, "remote_tv_remote", [0.66, 2.38, 0.454])


def photo(b, setup):
    move_tea(b)
    q = 2**-0.5
    place(b, "old_person_c_table_table", [1.91, 2.406, 0.016], [1.0, 0.0, 0.0, 0.0])
    place(b, "ctable_pills_base", [1.794, 2.243, 0.676], [q, 0.0, 0.0, q])
    place(b, "ctable_hearing_case_base", [1.928, 2.269, 0.676])
    place(b, "bs_family_photo_frame", [4.923, 1.729, 0.622], [q, 0.0, 0.0, q])
    place(b, "cube_photo_body_01_obj_00", [4.921, 1.523, 0.972])
    place(b, "f_magnifier_1_body", [4.922, 1.825, 0.969])
    place(b, "f_dish_1_body", [2.448, 1.73, 0.401])


def tiles(b, setup):
    move_tea(b)
    # The full case has overhead clearance here. Preserve both closed catches.
    for name in (
        "mahjong_case_leather_base",
        "mahjong_tray_tray",
        "mahjong_tile_red_dragon_tile",
        "mahjong_tile_green_dragon_tile",
    ):
        b.data.joint(name + "_free").qpos[:3] += [0.655, 1.409, 0.092]


def writing(b, setup):
    move_tea(b)
    place(b, "rug_eraser_body", [3.909, 1.809, 0.776], [1.0, 0.0, 0.0, 0.0])
    place(b, "ct_shelf_notebook_body", [3.185, 1.130, 0.020], [1.0, 0.0, 0.0, 0.0])
    place(b, "ct_shelf_pen_body_01_obj_00", [2.906, 0.329, 0.168], [1.0, 0.0, 0.0, 0.0])


def filter_check(b, setup):
    b.data.joint("living_fan_heater_mode").qpos[0] = 0.874
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51


def television(b, setup):
    # Give the footrests clearance past the pouf throughout the turn and
    # put the occupied C-table in the reading corner, outside the wheel arc.
    for name in ("wheelchair_frame_r_free", "wheelchair_cushion_cushion_free", "p_root"):
        b.data.joint(name).qpos[1] += 0.122
    for name in ("old_person_c_table_table", "ctable_pills_base", "ctable_hearing_case_base"):
        b.data.joint(name + "_free").qpos[:2] += [-2.373, 0.643]
    for side in "lr":
        for kind in ("brake", "shoearm", "shoe", "roller"):
            b.data.joint(f"wheelchair_{kind}_{side}").qpos[0] = 0.0
    b.sim.behaviors["tv"].set_initial_power(True)
    for name in ("reading_lamp", "side_lamp"):
        b.sim.behaviors[name].s["_lvl"] = 1
