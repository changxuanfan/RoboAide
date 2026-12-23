"""Requests originating in the living room or foyer."""
from roboaide.harness.service import OpeningSpec

from ..passage import CART, LOAD
from . import configure, xyz

OPENINGS = {
    "H03-01": OpeningSpec(".from_s03.passage"),
    "H03-02": OpeningSpec(".from_s03.radio"),
    "H03-03": OpeningSpec(".from_s03.laundry"),
    "H03-04": OpeningSpec(".from_s03.bell"),
    "H03-05": OpeningSpec(".from_s03.tea"),
}


def passage(b, setup):
    # The occupied chair already points west. Translate it as a unit to the
    # approach, and stage the loaded trolley partly across the kitchen side.
    stage = {"s03/floor_cushion_body": [1.589, 5.261, .115],
             "s02/bread_roll_body": [-1.46, 5.73, .766],
             "s02/walking_cane_quad_lower": [-.84, 3.79, .001]}
    for name in (CART, *LOAD):
        stage[name] = b.data.body(name).xpos + [1.324, -.0508, 0.]
    configure(b, setup, dict(seat_origin=[.51, 4.515, 90.], stage=stage))


def radio(b, setup):
    # Face the scale toward the room. Both radios begin on active presets.
    lounge = "s03/mu_radio_"
    kitchen = "s02/radio_sideboard_"
    q = b.data.joint(lounge + "radio_free").qpos
    q[0] += .12
    w, x, y, z = q[3:]
    q[3:] = [-z, -y, x, w]
    opening = {lounge + "tuning": 2.73, lounge + "volume": 1.72,
               kitchen + "tuning": 1.60, kitchen + "volume": .82}
    configure(b, setup, dict(opening=opening, keep=[lounge + "radio", kitchen + "radio"]))


def laundry(b, setup):
    opening = {"s03/utility_basin_lever": 1.12, "s03/bal_washer_door": .72, "s03/bal_washer_drawer": .12,
               "s02/tap_lever": .75, "s02/north_sink_door_l": .74, "s02/north_sink_door_r": .68}
    keep = [b.model.body(b.model.jnt_bodyid[b.model.joint(j).id]).name for j in opening]
    configure(b, setup, dict(opening=opening, keep=keep))


def bell(b, setup):
    from benchmark.s01.openings.bedroom import lock_table

    lock_table(b)
    stage = {"s03/f_call_bell_1_body": xyz("s03", [6.429, 1.717, .851]),
             "keypad_phone_phone": [.63, -2.335, .745, 1., 0., 0., 0.],
             "glasses_case_base": [1.534, -1.58, .752],
             "s02/glass_old_person_body": [-1.684, 5.643, .764],
             "s02/teacup_old_tray_body": [-1.65, 6.04, .773],
             "s02/teacup_blue_tray_cup": [-1.812, 5.72, .765]}
    # The breakfast tray and its contents start on the dining table.
    for body in ("tray_body_01_obj_00", "bowl_body", "spoon_body", "plate_small_body", "egg_body", "bread_roll_body"):
        stage[body] = b.data.body(body).xpos + [-1.753, 8., .022]
    configure(b, setup, dict(stage=stage, keep=["overbed_table_base"]))


def tea(b, setup):
    # Move the teapot with its tray to the entry bench. Set down the cups
    # independently and keep the cuff beside the monitor with the hose intact.
    stage = {"s03/ctable_pills_base": xyz("s03", [2.698, .227, .484]),
             "s03/ctable_hearing_case_base": xyz("s03", [2.726, .351, .484]),
             "s03/ct_cup_a_body": xyz("s03", [3.04, 1.59, .401]),
             "s03/ct_cup_b_body": xyz("s03", [3.17, 1.72, .401])}
    for body in ("s03/ct_tray_wood_body", "s03/teapot_body", "s03/teapot_lid"):
        stage[body] = b.data.body(body).xpos + [4.739, .038, .055]
    for body in ("s03/blood_pressure_monitor_arm_body", "s03/blood_pressure_cuff_tubed_shell_a"):
        stage[body] = b.data.body(body).xpos + [1.33, 1.766, .181]
    configure(b, setup, dict(stage=stage))
