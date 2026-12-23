"""Requests made in the bedroom of the connected home."""

from roboaide.harness.service import OpeningSpec

from . import configure

OPENINGS = {
    "H01-01": OpeningSpec(".from_s01.shower"),
    "H01-02": OpeningSpec(
        "benchmark.home.practice_guard.prepare", begin_capture="benchmark.home.practice_guard.begin_capture"
    ),
    "H01-03": OpeningSpec(".from_s01.water"),
    "H01-04": OpeningSpec(".from_s01.reading"),
    "H01-05": OpeningSpec(".from_s01.flashlight"),
}


def shower(b, setup):
    configure(
        b,
        setup,
        dict(
            opening={"s04/wc_bar_fold_fold": 0.0},
            keep=[
                "s04/shower_stool_stool",
                "s04/wc_bar_fold_rail",
                "pack_soap_pack",
                "shoe_bench_E_drawer_2",
                "dish_towel_body",
                "in_shoe_bench_drawer_01_sponge_3_body",
                "in_shoe_bench_drawer_06_sponge_2_body",
            ],
        ),
    )


def water(b, setup):
    from benchmark.s01.openings.bedroom import lock_table
    from benchmark.s01.openings.offered_start import seat

    packet = "kept_on_bedside_table_00_tissue_pack_1_body"
    lock_table(b)
    seat(b, packet, packet, actor=b.home["people"]["old_person"]["human"])
    # Keep the box and all of its spare sheets together on the desk.
    # This leaves a level cup-sized space next to the breakfast tray.
    quarter = 2**-0.5
    stage = {"tissue_box_box": [1.922, -2.137, 0.752, quarter, 0.0, 0.0, quarter]}
    for i in range(3):
        stage[f"tissue_box_s{i}_sheet"] = [1.922, -2.137, 0.832, quarter, 0.0, 0.0, quarter]
    configure(
        b,
        setup,
        dict(
            stage=stage,
            keep=[
                packet,
                "lidded_cup_cup",
                "overbed_table_base",
                "s02/airpot_pump_base",
            ],
        ),
    )


def reading(b, setup):
    # The displaced tea service stays together on the kitchen dining table.
    stage = {
        "lidded_cup_cup": [1.934, 0.289, 0.354],
        "enamel_mug_lidded_cup": [-1.281, -1.312, 0.877],
        "enamel_mug_lid_lid": [-1.526, -1.275, 0.833],
        "s02/teacup_blue_tray_cup": [-1.57, 5.365, 0.78],
        "s02/teacup_old_tray_body": [-2.03, 5.467, 0.78, 1.0, 0.0, 0.0, 0.0],
        "s03/reading_book_body": [0.20, 5.30, 0.454],
        "s03/ctable_pills_base": [0.336, 5.19, 0.453, 1.0, 0.0, 0.0, 0.0],
        "s03/ctable_hearing_case_base": [0.385, 5.36, 0.453, 1.0, 0.0, 0.0, 0.0],
        "s03/old_person_c_table_table": [3.265, 4.93, 0.013, 1.0, 0.0, 0.0, 0.0],
        "s03/side_lamp_lamp": [2.832, 4.47, 0.399],
        "s03/bse_tea_notes_book": [2.625, 4.635, 0.399, 1.0, 0.0, 0.0, 0.0],
    }
    for name in ("ct_tray_wood_body", "teapot_body", "teapot_lid", "ct_cup_a_body", "ct_cup_b_body"):
        body = "s03/" + name
        stage[body] = b.data.body(body).xpos + [-4.38, 1.46, 0.376]
    configure(b, setup, dict(stage=stage, keep=["s02/tea_tray_body_01_obj_00", "s03/coffee_table_table"]))


def flashlight(b, setup):
    stool = "s04/shower_stool_stool"
    light = "in_cupboard_lower_00_flashlight_body"
    pose = b.data.body(stool).xpos + [0.0, 0.0, 0.452]
    quarter = 2**-0.5
    configure(b, setup, dict(stage={light: [*pose, quarter, 0.0, 0.0, quarter]}, keep=[stool]))
