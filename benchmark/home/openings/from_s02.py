"""Apartment services requested at the kitchen table."""

import mujoco

from benchmark.s02.openings.kitchen import joint, place, position
from robocare.harness.service import OpeningSpec

from .placement import configure
from .starts import xyz

OPENINGS = {
    "H02-01": OpeningSpec(".from_s02.breakfast"),
    "H02-02": OpeningSpec(".from_s02.oatmeal"),
    "H02-03": OpeningSpec(".from_s02.kettle", begin_capture="benchmark.s02.openings.tableware.begin_capture"),
    "H02-04": OpeningSpec(".from_s02.tray"),
    "H02-05": OpeningSpec(".from_s02.notes"),
}


SETTING = (
    "s02/mat_old_person_body",
    "s02/bowl_old_person_body",
    "s02/spoon_old_person_body",
    "s02/chopstick_g1_stick",
    "s02/chopstick_g2_stick",
)
DINING = (
    "s02/table_table",
    "s02/mat_n_body",
    "s02/glass_old_person_body",
    "s02/fruit_bowl_table_body",
    "s02/pears_table_body",
    *SETTING,
)
LOUNGE = (
    "s03/coffee_table_table",
    "s03/ct_tray_wood_body",
    "s03/ct_cup_a_body",
    "s03/ct_cup_b_body",
    "s03/teapot_body",
    "s03/teapot_lid",
)
LENS = "s03/f_magnifier_1_body"


def breakfast(b, setup):
    # Clear the cart's upper shelf. Move the independent lid with its tin.
    tea = [
        "s02/tea_tin_s2_body_01_obj_00",
        "s02/tea_tin_s2_lid_01_obj_00",
        "s02/tea_tin_round_s2_tin",
        "s02/pack_tea_s2_pack",
    ]
    for name in tea:
        joint(b, name).qpos[:3] += (-2.74, 1.33, 0.166)
    # Move the complete tea tray to the far side of the dining table.
    tray = ["s03/ct_tray_wood_body", "s03/teapot_body", "s03/teapot_lid", "s03/ct_cup_a_body", "s03/ct_cup_b_body"]
    for name in tray:
        joint(b, name).qpos[:3] += (-4.445, 1.515, 0.378)
    fruit = ["s03/ct_fruit_bowl_bowl", "s03/ct_persimmon_body", "s03/ct_tangerine_body", "s03/ct_apple_body"]
    for name in fruit:
        joint(b, name).qpos[:3] += (0.279, -0.019, 0.002)
    positions = {
        "s02/bowl_drying_1_body": (-1.88, 5.765, 0.803),
        "s02/bowl_drying_2_body": (-1.48, 5.765, 0.803),
        "s02/bread_roll_body": (-1.845, 5.615, 0.802),
        "s02/plain_bun_om_001_body": (-1.49, 5.59, 0.792),
        "s03/f_apple_0_body": (2.145, 4.63, 0.446),
        "s03/f_apple_0x_body": (2.846, 4.63, 0.446),
        "s03/f_book_0_body": (-5.34, 5.288, 0.987),
        "s03/reading_book_body": (-5.34, 5.063, 1.011),
        "s03/f_magnifier_1_body": (2.715, 4.708, 0.413),
    }
    mujoco.mj_forward(b.model, b.data)
    for name, pos in positions.items():
        place(b, name, pos)
    configure(
        b,
        setup,
        dict(
            keep=[
                *DINING,
                "s02/trolley_trolley",
                "s03/coffee_table_table",
                *tea,
                *tray,
                *fruit,
                *positions,
            ]
        ),
    )


def oatmeal(b, setup):
    oats = "s02/pack_oats_pack"
    honey = "s02/honey_jar_honey_glass"
    position(b, oats, (-1.866, 5.736, 0.831))
    place(b, honey, (-1.486, 5.725, 0.83))
    # A shelf behind the glass door, between the mug and bowl.
    position(b, LENS, (4.425, 4.494, 0.98))
    configure(
        b,
        setup,
        dict(
            keep=[
                "s02/table_table",
                *LOUNGE,
                oats,
                honey,
                LENS,
                "s03/curio_glass_r",
                "s03/curio_glass_l",
            ]
        ),
    )


def kettle(b, setup):
    from benchmark.s02.openings.tableware import settle

    spoon = "s02/spoon_body"
    saucer = "s02/saucer_nv_a01_4_body"
    position(b, spoon, xyz("s02", (4.000, 2.476, 0.856)))
    position(b, saucer, xyz("s02", (3.820, 2.801, 0.782)))
    b.sim.behaviors["s02/kettle"].set_initial_liquid(0.6, 22.0)
    settle(b, setup, spoon)
    configure(
        b,
        setup,
        dict(
            keep=[
                *LOUNGE,
                "s02/table_table",
                spoon,
                saucer,
                "s02/kettle_sm_kitchenware_kettle_n01_body_obj_01",
            ]
        ),
    )


def tray(b, setup):
    # Return the existing breakfast tray to the kitchen intact. Keep the center
    # of the rolling table free for the afternoon service.
    meal = ("tray_body_01_obj_00", "plate_small_body", "bowl_body", "spoon_body", "bread_roll_body", "egg_body")
    for name in meal:
        joint(b, name).qpos[:3] += (-5.71, 7.415, 0.162)
    # Put away the kitchen cups and keep the serving tray by the kettle.
    blue = "s02/teacup_blue_tray_cup"
    old = "s02/teacup_old_tray_body"
    place(b, blue, (-1.956, 6.032, 0.824))
    place(b, old, (-1.686, 6.032, 0.812))
    place(b, LENS, (2.087, 4.745, 0.413))
    place(b, "s03/teapot_lid", (2.314, 4.707, 0.42))
    b.sim.behaviors["s03/teapot"].set_initial_liquid(0.045, 22.0, kind="tea")
    configure(
        b,
        setup,
        dict(
            keep=[
                *DINING,
                *LOUNGE,
                blue,
                old,
                "s02/tea_tray_body_01_obj_00",
                LENS,
                "overbed_table_base",
                *meal,
            ]
        ),
    )


def notes(b, setup):
    # Keep the cutlery together on the mat, with room for the notebook on the right.
    for name in SETTING:
        joint(b, name).qpos[0] -= 0.065
    cup = "s02/tea_cup_nv_a01_body"
    position(b, cup, (-1.545, 5.531, 0.814))
    pencil = "kept_in_desk_drawer_left_03_pencil_blue_body"
    marker = "in_desk_drawer_right_10_marker_blue_body_01_obj_00"
    position(b, marker, (1.594, -1.808, 0.638), 174)
    configure(
        b,
        setup,
        dict(
            keep=[
                *DINING,
                *LOUNGE,
                cup,
                "s03/reading_book_body",
                "s03/f_book_0_body",
                pencil,
                marker,
                "desk_E_drawer2_54",
            ],
        ),
    )
