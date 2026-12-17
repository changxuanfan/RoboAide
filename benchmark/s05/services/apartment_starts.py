"""Home opening poses, with no commands or transfer waypoints."""

OPENINGS = {
    1: {
        "keep": ["s05/p3_straw_hat_body", "s05/curtains_a_seg4", "s05/curtains_b_seg4", "s05/craft_cabinet_bolt"],
        "stage": {
            "s05/p3_card_tin_body": [3.6747, -0.232812, 0.011005],
            "s05/p3_goggles_body": [4.882733, -0.205226, 0.004628],
            "s05/p3_stopwatch_body": [4.297189, -0.234831, 0.010499],
            "s05/p3_straw_hat_body": [3.139112, -0.156053, 0.373691],
        },
    },
    3: {
        "keep": [
            "s05/night_cup_body",
            "s05/curtains_a_seg4",
            "s05/curtains_b_seg4",
            "s05/lamp_bedside_powerButton_01_obj_00",
            "s05/shell_sw_entry_rocker0",
            "s05/craft_cabinet_bolt",
        ],
        "stage": {
            "s05/night_cup_body": [3.449706, 0.580696, 0.309586],
            "s05/p3_notebook_green_body": [3.13974, -0.16, 0.37101],
        },
    },
    4: {
        "keep": ["s05/p3_notebook_pink_body", "s05/desk_lamp_button", "s05/desk_book_stand_back"],
        "stage": {
            "s05/drawer_r_set_square_body": [4.828062, 0.556676, 0.011515],
            "s05/p3_eraser_r6_body": [4.62, -0.233, 0.009],
            "s05/p3_notebook_green_body": [4.87974, -0.233, 0.00901],
            "s05/p3_notebook_pink_body": [4.3, -0.171, 0.0115],
            "s05/study_pencil_blue_body": [4.883678, 0.157619, 0.01317],
        },
    },
    5: {
        "keep": ["s05/desk_juice_box_body", "s05/craft_cabinet_bolt", "s05/shell_sw_entry_rocker0"],
        "stage": {
            "s05/desk_juice_box_body": [3.451741, 0.580791, 0.309513],
            "s05/drawer_l_highlighter_body": [4.874507, 0.51663, 0.009261],
            "s05/p3_card_tin_body": [4.3147, -0.232812, 0.011005],
            "s05/p3_notebook_green_body": [4.87974, -0.233, 0.00901],
            "s05/p3_stopwatch_body": [4.603189, -0.234831, 0.010499],
        },
    },
    6: {
        "keep": [
            "s05/aquarium_light_button",
            "s03/shell_switch_panel_living_1_rocker1",
            "s05/curtains_a_seg4",
            "s05/curtains_b_seg4",
            "s05/shell_sw_entry_rocker0",
        ],
        "stage": {
            "s05/p3_magnifier_r6_body": [4.619903, -0.231848, 0.008495],
            "s05/shelf_book_bird_atlas_book": [4.81337, -0.328585, 0.009],
        },
    },
    7: {
        "keep": ["s05/desk_tangerine_body", "s05/rug_railway_lever_e", "s05/rug_railway_lever_w"],
        "stage": {
            "s05/desk_tangerine_body": [3.674625, -0.232429, 0.008898],
            "s05/p3_diecast_body": [4.871308, 0.51655, 0.010997],
            "s05/p3_dino_crested_body": [4.886281, -0.235708, 0.00981],
            "s05/p3_plush_hippo2_body": [4.633241, -0.219577, 0.009612],
            "s05/p3_stopwatch_body": [4.297189, -0.234831, 0.010499],
        },
    },
    8: {
        "keep": ["s05/p3_notebook_green_body", "s05/bedside_drawer", "s05/bedside_watch_r3_body"],
        "stage": {
            "s05/p3_eraser_r6_body": [4.88, -0.233, 0.009],
            "s05/p3_notebook_green_body": [3.13974, -0.16, 0.37101],
            "s05/p3_notebook_pink_body": [4.62, -0.233, 0.009],
            "s05/p3_ruler_body": [4.886, 0.164, 0.009],
            "s05/study_pencil_blue_body": [4.869678, 0.509619, 0.01317],
        },
    },
    9: {
        "keep": ["s03/console_watch_body", "s05/ac_remote_power", "s05/ac_remote_temp_down"],
        "stage": {
            "s03/console_watch_body": [5.93, 4.68, 0.851],
            "s05/drawer_l_highlighter_body": [4.874507, 0.51663, 0.009261],
            "s05/p3_goggles_body": [4.882733, -0.205226, 0.004628],
            "s05/p3_notebook_green_body": [4.61974, -0.233, 0.00901],
            "s05/p3_stopwatch_body": [4.297189, -0.234831, 0.010499],
        },
    },
    10: {
        "keep": [
            "s05/p3_lantern_body",
            "s05/curtains_a_seg4",
            "s05/curtains_b_seg4",
            "s05/lamp_bedside_powerButton_01_obj_00",
        ],
        "stage": {
            "s05/p3_stopwatch_body": [4.629391, -0.23311, 0.010499],
            "s05/p3_dino_crested_body": [4.878281, 0.513292, 0.00981],
            "s05/p3_lantern_body": [3.450601, 0.574597, 0.314409],
            "s05/p3_plush_hippo2_body": [4.893241, -0.219577, 0.009612],
        },
    },
}
ITEMS = {
    1: {
        "items": [("s05/p3_goggles_body", "chair"), ("s05/p3_stopwatch_body", "stool"), ("s05/p3_card_tin_body", "q")],
        "main": "s05/p3_straw_hat_body",
    },
    3: {"items": [("s05/p3_notebook_green_body", "stool")], "main": "s05/night_cup_body"},
    4: {
        "items": [
            ("s05/drawer_r_set_square_body", "b"),
            ("s05/study_pencil_blue_body", "c"),
            ("s05/p3_notebook_green_body", "a"),
            ("s05/p3_eraser_r6_body", "stool"),
        ],
        "main": "s05/p3_notebook_pink_body",
    },
    5: {
        "items": [
            ("s05/p3_notebook_green_body", "chair"),
            ("s05/drawer_l_highlighter_body", "stool"),
            ("s05/p3_card_tin_body", "q"),
            ("s05/p3_stopwatch_body", "p"),
        ],
        "main": "s05/desk_juice_box_body",
    },
    6: {"items": [("s05/shelf_book_bird_atlas_book", "q"), ("s05/p3_magnifier_r6_body", "p")], "main": ""},
    7: {
        "items": [
            ("s05/p3_diecast_body", "toy"),
            ("s05/p3_dino_crested_body", "a"),
            ("s05/p3_plush_hippo2_body", "b"),
            ("s05/p3_stopwatch_body", "stool"),
        ],
        "main": "s05/desk_tangerine_body",
    },
    8: {
        "items": [
            ("s05/p3_ruler_body", "b"),
            ("s05/study_pencil_blue_body", "c"),
            ("s05/p3_eraser_r6_body", "drawer"),
            ("s05/p3_notebook_pink_body", "chair"),
        ],
        "main": "s05/p3_notebook_green_body",
    },
    9: {
        "items": [
            ("s05/p3_stopwatch_body", "stool"),
            ("s05/p3_goggles_body", "chair"),
            ("s05/p3_notebook_green_body", "q"),
            ("s05/drawer_l_highlighter_body", "p"),
        ],
        "main": "s03/console_watch_body",
    },
    10: {
        "items": [
            ("s05/p3_plush_hippo2_body", "b"),
            ("s05/p3_stopwatch_body", "stool"),
            ("s05/p3_dino_crested_body", "a"),
        ],
        "main": "s05/p3_lantern_body",
    },
}
