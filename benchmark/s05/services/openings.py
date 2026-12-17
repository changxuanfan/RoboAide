"""Settled-service inputs before warmup. Position units are metres."""

START = {
    4: {"p3_diecast_body": [2.42, 1.46, 0.025], "p3_police_car2_body": [2.57, 1.36, 0.035]},
    5: {
        "p3_card_tin_body": [1.474, 0.667, 0.03134999999999991],
        "p3_stopwatch_body": [1.796, 0.667, 0.031360000000000006],
    },
    6: {"bin_chess_piece_body": [1.69, 0.67, 0.025], "bin_die_body": [1.48, 0.71, 0.016]},
    8: {"p3_magnifier_r6_body": [3.194, 1.84, 0.54474], "p3_notebook_pink_body": [3.511, 2.0, 0.54543]},
    10: {
        "p3_diecast_body": [2.37, 1.465, 0.023030000000000002],
        "p3_dino_crested_body": [2.672, 1.416, 0.05503000000000006],
        "p3_lantern_body": [1.25, 1.48, 0.39453000000000005],
        "p3_plush_hippo2_body": [3.511, 2.0, 0.61213],
        "p3_police_car2_body": [2.686, 1.064, 0.03283],
    },
    11: {
        "door_alarm_clock_r3_body": [2.114, 0.667, 0.07191000000000007],
        "p3_notebook_green_body": [2.42, 0.667, 0.014420000000000025],
        "p3_notebook_pink_body": [1.796, 0.667, 0.01442999999999998],
    },
    12: {
        # The player can take the ball at the front after opening the panel.
        # The smaller oval toy belongs further back, not across the exit.
        "wr_basketball_body": [2.535, 3.181, 0.201],
        "p3_rugby_ball_body": [2.451, 3.441, 0.211],
        "p3_card_tin_body": [1.796, 0.667, 0.03134999999999991],
        "p3_diecast_body": [2.37, 1.465, 0.023030000000000002],
        "p3_dino_crested_body": [2.672, 1.416, 0.05503000000000006],
        "p3_goggles_body": [2.68, 0.667, 0.03034000000000007],
        "p3_plush_hippo2_body": [2.043, 2.55, 0.07612999999999999],
        "p3_stopwatch_body": [2.42, 0.667, 0.031360000000000006],
    },
    13: {
        "bin_tangram_body": [0.94, 0.74, 0.38563],
        "p3_eraser_r6_body": [2.114, 0.667, 0.01386000000000002],
        "p3_notebook_green_body": [2.672, 1.416, 0.014420000000000025],
    },
    14: {
        "dh_family_body": [1.111, 2.53, 0.06524],
        "dh_sofa_body": [2.37, 1.465, 0.05676000000000001],
        "p3_dh_lamp_body": [2.043, 2.55, 0.09724999999999999],
        "p3_dh_sink_body": [1.738, 2.55, 0.05272999999999999],
        "p3_dh_table_body": [1.433, 2.54, 0.03933999999999999],
    },
    15: {
        "p3_magnifier_r6_body": [2.68, 0.667, 0.0167399999999999],
        "shelf_book_bird_atlas_book": [2.42, 0.667, 0.017400000000000006],
        "shelf_book_bug_book_book": [2.114, 0.667, 0.015400000000000006],
    },
    17: {
        "drawer_r_set_square_body": [2.672, 1.416, 0.015749999999999965],
        "p3_eraser_r6_body": [2.68, 0.667, 0.01386000000000002],
        "p3_notebook_green_body": [3.194, 1.84, 0.54542],
        "p3_notebook_pink_body": [3.511, 2.0, 0.54243],
        "p3_ruler_body": [2.686, 1.064, 0.012440000000000043],
        "study_pencil_blue_body": [2.37, 1.465, 0.013570000000000007],
    },
    18: {
        "drawer_l_highlighter_body": [2.68, 0.667, 0.019939999999999992],
        "p3_magnifier_r6_body": [2.42, 0.667, 0.0167399999999999],
    },
    19: {"aq_bug_jar_body": [0.295, 2.4, 0.39], "aq_fish_food_body": [0.158, 2.32, 0.375]},
    20: {
        "bin_die_body": [2.114, 0.667, 0.015580000000000005],
        "craft_bean_scoop_scoop": [1.474, 0.667, 0.02132000000000004],
        "craft_spool_body": [1.796, 0.667, 0.029019999999999997],
    },
    21: {"p3_stopwatch_body": [3.193, 1.826, 0.567]},
    23: {"bin_die_body": [1.48, 0.71, 0.016], "p3_card_tin_body": [3.193, 1.826, 0.568]},
    24: {
        "p3_magnifier_r6_body": [1.615, 1.801, 0.513],
        "p3_eraser_r6_body": [2.114, 0.667, 0.01386000000000002],
        "p3_notebook_green_body": [2.42, 0.667, 0.014420000000000025],
        "p3_notebook_pink_body": [2.686, 1.064, 0.01442999999999998],
    },
    29: {
        "bedside_watch_r3_body": [2.68, 0.667, 0.014],
        "basket_excavator_body": [0.94, 0.74, 0.4305],
        "basket_fire_engine_body": [2.672, 1.416, 0.05973],
        "floor_ambulance_body": [3.511, 2.0, 0.5732],
        "p3_diecast_body": [2.37, 1.465, 0.023030000000000002],
        "p3_police_car2_body": [2.686, 1.064, 0.03283],
    },
    30: {
        "craft_scissors_r3_body": [1.796, 0.667, 0.015160000000000002],
        "craft_watercolours_r3_body": [2.114, 0.667, 0.02197999999999998],
        "p3_eraser_r6_body": [0.94, 0.74, 0.37586],
        "p3_notebook_green_body": [2.672, 1.416, 0.014420000000000025],
    },
}
ITEMS = {
    10: [
        ("p3_dino_crested_body", "a"),
        ("p3_plush_hippo2_body", "c"),
        ("p3_lantern_body", "b"),
    ],
    14: [
        ("p3_dh_table_body", "table"),
        ("p3_dh_sink_body", "right"),
        ("dh_family_body", "middle"),
        ("p3_dh_lamp_body", "left"),
        ("dh_sofa_body", "sofa"),
    ],
    15: [("shelf_book_bug_book_book", "q"), ("shelf_book_bird_atlas_book", "p"), ("p3_magnifier_r6_body", "stool")],
    18: [("drawer_l_highlighter_body", "q"), ("p3_magnifier_r6_body", "r")],
}
