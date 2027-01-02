"""Arrange the occupied child's room before settling. All poses are room-local."""

import mujoco

from benchmark.scene import world_pose
from robocare.room_view import forward

from .placements import BOOKS, clear_table_edge, drawing_tools

STACK = {
    "p3_notebook_green_body": (1.70, 0.71, 0.012),
    "p3_notebook_pink_body": (1.75, 0.68, 0.025),
}

STAGE = {
    1: {
        # Leave the center peg in its hole. Lay the others in the tray.
        **{
            f"craft_peg_{color}_peg": (0.37, y, 0.671, 0.5, -0.5, 0.5, 0.5)
            for color, y in zip(("red", "yellow", "green", "white"), (1.825, 1.895, 1.965, 2.035))
        },
        "craft_abacus_frame": (0.102, 1.641, 0.652),
    },
    3: {
        "p3_notebook_green_body": (2.35, 0.655, 0.012),
        "p3_notebook_pink_body": (2.38, 0.675, 0.025),
        "study_pencil_blue_body": (2.15, 0.67, 0.016),
    },
    4: {
        "floor_plant_body": (0.95, 2.70, 0.006),
        "dh_family_body": (1.52, 2.55, 0.006),
        "dh_sofa_body": (2.37, 1.465, 0.017),
        "p3_dh_lamp_body": (2.043, 2.55, 0.006),
        "p3_dh_sink_body": (1.78, 2.55, 0.006),
        "p3_dh_table_body": (1.32, 2.54, 0.006),
    },
    5: {
        "p3_cars_set_body": (1.97, 0.985, 0.031, 0.70710678, 0, 0, 0.70710678),
        "p3_police_car2_body": (1.98, 1.235, 0.015),
    },
    6: {
        "craft_stool_stool": (2.55, 2.24, 0.003),
        "bin_die_body": (2.55, 2.24, 0.306),
        "toy_basket_hamper": (2.575, 0.707, 0.012),
        "basket_excavator_body": (2.475, 0.644, 0.028),
        "basket_fire_engine_body": (2.675, 0.641, 0.028),
    },
    7: {
        "wr_basketball_body": (2.535, 3.181, 0.093),
        "p3_rugby_ball_body": (2.451, 3.441, 0.094),
        "p3_plush_hippo2_body": (2.26, 2.81, 0.006),
        "basket_excavator_body": (2.54, 2.805, 0.006),
    },
    8: {"seat_poems_book_spine": (3.33, 0.95, 0.597)},
    9: {"aq_fish_food_body": (0.29, 2.732, 1.041)},
    10: {
        "schoolbag_bag": (3.708, 2.535, 0.465),
        "bench_lunch_box_body": (1.72, 0.675, 0.02),
        "p3_straw_hat_body": (3.204, 1.88, 0.555),
        "p3_goggles_body": (3.312, 1.88, 0.677),
    },
    11: {
        "p3_dino_crested_body": (1.25, 1.48, 0.315),
        "p3_plush_hippo2_body": (3.19, 1.88, 0.639),
    },
    12: {
        "bin_die_body": (1.25, 1.48, 0.315),
        "p3_stopwatch_body": (1.21, 1.795, 0.508),
        "study_pencil_blue_body": (1.423, 1.795, 0.509, 1, 0, 0, 0),
    },
    13: BOOKS,
    14: {
        "bean_sorter_drawer_medium_drawer": (0.3517, 1.678, 0.659),
        "craft_bean_scoop_scoop": (1.86, 0.675, 0.016),
    },
    15: {
        **STACK,
        "p3_magnifier_r6_body": (3.19, 1.84, 0.559),
        "drawer_l_highlighter_body": (0.916, 0.315, 0.499),
    },
}

JOINTS = {
    1: {"craft_abacus_r12_l3": 0.011, "craft_abacus_r12_l4": 0.011},
    5: {"rug_railway_lever_e_rot": 0.428, "rug_railway_lever_w_rot": -0.428},
    8: {"bed_wall_lamp_arm": -0.98},
    11: {f"curtains_{side}_seg{n}_slide": 0.005 * n for side in "ab" for n in range(1, 5)},
}


def prepare(b, setup):
    k = int(setup["service"][-2:])
    m, d = b.model, b.data
    stage = dict(STAGE.get(k, {}))
    if k in (1, 13, 14):
        # Clear the approach to the cabinet by sliding the table and its load together.
        for name, j in b.layout_joints():
            if name.startswith("bingo_") or name in ("craft_table_table", "toy_crate_body", "floor_ambulance_body"):
                d.joint(j).qpos[0] += 0.61
    if k == 8:
        # Start the push-button lamp on its last lit setting so a press turns it off.
        lamp = b.sim.behaviors["lamp_bedside"]
        lamp.s["_lvl"] = len(lamp.p["levels"])
    if k == 3:
        stage.update(drawing_tools(b))
    if k == 12:
        stage.update(clear_table_edge(b))
    for name, pose in stage.items():
        j = m.body(name).jntadr[0]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        d.joint(j).qpos[: len(pose)] = world_pose(b, pose)
        d.joint(j).qvel[:] = 0
    for name, value in JOINTS.get(k, {}).items():
        d.joint(name).qpos[0] = value
    forward(m, d)
