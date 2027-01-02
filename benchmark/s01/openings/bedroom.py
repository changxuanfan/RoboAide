"""Physical bedroom arrangements before the ordinary gravity settle."""

import numpy as np

from benchmark.s01.setups import Mobility, move_opening_objects
from benchmark.shared.care import offer, seat_offered_item
from robocare.behaviors.devices import put_wheelchair_brake

from .care import place
from .reading import clear_table

STOOL = ("wooden_stool", "newspaper1", "beanie", "grip_dynamometer_dial")
QUARTER = 2**-0.5


def lock_table(b):
    for i in (0, 1):
        joint = b.model.joint(f"overbed_table_caster{i}_brake")
        b.data.joint(joint.id).qpos[0] = joint.range[1]


def mirror(b, setup):
    clear_table(b)
    lock_table(b)
    # Exchange the near row on the nightstand with the mirror on the desk.
    place(b, "pill_organizer", [1.79, -2.345, 0.752, QUARTER, 0, 0, QUARTER])
    place(b, "lidded_cup", [1.91, -2.38, 0.752])
    place(b, "glasses_case_hard", [1.908, -2.165, 0.757, QUARTER, 0, 0, QUARTER])
    place(b, "kept_on_bedside_table_candy_lying", [1.886, -2.065, 0.76])
    place(b, "pill_bottle", [-1.414, -1.408, 0.878])
    place(b, "table_mirror", [-1.44, -1.297, 0.879, 1, 0, 0, 0])


def hearing(b, setup):
    clear_table(b)
    offer(b, setup, "wc_cupped_rx")
    place(b, "hearing_aid_case", [0.25, -2.19, 0.742])
    place(b, "hearing_aid_left", [0.2304, -2.1857, 0.7487])
    place(b, "hearing_aid_right", [1.503, -1.585, 0.771])


def shoes(b, setup):
    move_opening_objects(b, STOOL, np.array([-0.82, 0.42, 0.0]))
    place(b, "cloth_shoe_left", [-0.44, 0.26, 0.003])
    place(b, "cloth_shoe_right", [-0.058, 0.51, 0.003])
    place(b, "slipper_right", [-0.205, 0.47, 0.003])


def water(b, setup):
    clear_table(b)
    # The cup occupies the near edge in front of the offered hand.
    place(b, "lidded_cup", [0.328, -2.159, 0.743])
    lock_table(b)
    offer(b, setup, "wc_cupped_rx")
    seat_offered_item(b, "tangerine1", "tangerine1_body")
    place(b, "in_fruit_bowl_01_walnut", [1.673631, -1.723604, 0.8052, 0.267795, -0.770833, 0.560117, -0.142727])


def lighting(b, setup):
    b.sim.behaviors["tv"].set_initial_power(False)
    place(b, "floor_lamp", [-1.175, 1.354, 0.003])


def gauge(b, setup):
    from .desktop import clear_notebook

    clear_table(b)
    clear_notebook(b)
    offer(b, setup, "wc_cupped_rx")
    place(b, "grip_dynamometer_dial", [0.257, -2.21, 0.742, 0, 0, 0, 1])
    place(b, "notebook", [0.273, -2.21, 0.79])


def window_aisle(b):
    # Leave clearance between the heater and the base at the foot of the bed.
    place(b, "fan_heater", [1.584, -0.3, 0.001])


def thermometer(b, setup):
    from benchmark.s01.setups import OverbedTable

    window_aisle(b)
    offer(b, setup, "wc_cupped_rx")
    seat_offered_item(b, "oximeter", "oximeter_base")
    dishes = ("bowl", "plate_small", "spoon")
    points = {name: b.data.qpos[b.objects[name]["qadr"] :][:7].copy() for name in dishes}
    OverbedTable.put_breakfast_on_cabinet(b)
    for name, point in points.items():
        place(b, name, point)


def remotes(b, setup):
    offer(b, setup, "wc_cupped_rx")
    clear_table(b)
    place(b, "remote_tv", [0.236, -2.2, 0.742, 1, 0, 0, 0])
    place(b, "remote_ac", [0.313, -2.2, 0.742, 1, 0, 0, 0])


def radio(b, setup):
    window_aisle(b)
    offer(b, setup, "wc_cupped_rx")
    # Favor the armchair side of the window, leaving both footrests supported.
    for name in ("wheelchair_frame_r_free", "wheelchair_cushion_cushion_free", "p_root"):
        b.data.joint(name).qpos[0] -= 0.21
    place(b, "on_wall_shelf_pocket_radio", [1.896, -0.853, 0.742])
    clear_table(b)
    place(b, "remote_tv", [0.29, -2.21, 0.742, 1, 0, 0, 0])


def ride(b, setup):
    clear_table(b)
    # Move the chair, cushion and seated occupant as one assembly.
    offer(b, setup, "wc_armrest_rx")
    Mobility.seat_at_transfer_start(b.model, b.data, b.resident.R, xy=(0.925, -0.38), yaw_deg=0.0)
    for side in "lr":
        put_wheelchair_brake(b.model, b.data, "wheelchair_brake_" + side, True)
    bag = [n for n in b.objects if n == "shopping_bag" or n.startswith("in_shopping_bag_")]
    move_opening_objects(b, bag, np.array([0.485, 0.25, 0.0]))
    move_opening_objects(b, STOOL, np.array([0.625, -1.675, 0.0]))
    place(b, "photo_frame_family", [0.428, -2.217, 0.746, QUARTER, 0, 0, QUARTER])


def carousel(b, setup):
    clear_table(b)
    group = [name for name in b.objects if name.startswith("pillbox_day")] + ["pillbox_rotary"]
    pos = b.data.joint("pillbox_rotary_base_free").qpos[:3]
    move_opening_objects(b, group, np.array([0.325, -2.21, 0.742]) - pos)
    place(b, "newspaper1", [0.331, -2.21, 0.786, 1, 0, 0, 0])


def commode(b, setup):
    move_opening_objects(b, ("commode", "commode_pail", "commode_pail_lid"), np.array([0.90, 3.14, 0.0]))


def window(b, setup):
    # The desk-side drape partly covers the central catch.
    for segment in range(1, 5):
        b.data.joint(f"curtains_a_seg{segment}_slide").qpos[0] = 0.01 * segment


def breakfast(b, setup):
    offer(b, setup, "wc_cupped_rx")
