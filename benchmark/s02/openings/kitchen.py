"""Arrange the kitchen before normal settling with the resident and robot present."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from benchmark.scene import world_pose
from robocare.room_view import forward


def joint(b, name):
    m = b.model
    j = m.body(name).jntadr[0]
    if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Expected a loose item for {name}")
    return b.data.joint(j)


def place(b, name, xyz):
    """Position a loose item's center of mass, retaining its current orientation."""
    joint(b, name).qpos[:3] += np.asarray(world_pose(b, xyz)) - b.data.body(name).xipos


def rice(b, setup):
    # Restore the full hinge travel of the already open lid. The ordinary latch
    # will engage again as soon as the lid closes.
    latch = b.sim.behaviors["rice_cooker_lid_latch"]
    latch.s["latched"] = False
    b.model.joint("rice_cooker_lid").range[:] = [latch.closed, latch.far]
    b.data.joint("rice_cooker_lid").qpos[0] = latch.far
    # Leave the two tabs clear of seams when the pot is returned upright.
    axis = Rotation.from_quat(b.data.body("rice_cooker_housing").xquat, scalar_first=True)
    pot = joint(b, "rc_pot_pot")
    pot.qpos[3:] = (axis * Rotation.from_euler("z", -33.75, degrees=True)).as_quat(scalar_first=True)
    forward(b.model, b.data)
    place(b, "rc_pot_pot", (1.32, 3.69, 0.725))


SPOON = "spoon_body"
PLATE = "plate_small_nv_b01_6_body"
SAUCER = "saucer_nv_a01_4_body"
CUP = "tea_cup_nv_a01_body"
SHUMAI = "open_dumpling_om_001_body"
BOWL = "bowl_rice_body"
ROLL = "bread_roll_body"
MAT = "mat_n_body"


def position(b, name, xyz, yaw=0):
    """Place the center of mass of a level item with the specified heading."""
    joint(b, name).qpos[3:] = Rotation.from_euler("z", yaw, degrees=True).as_quat(scalar_first=True)
    forward(b.model, b.data)
    place(b, name, xyz)


def slide(b, name, distance, contents):
    """Extend a drawer and move the loose contents with it."""
    d = b.data
    start = d.body(name).xpos.copy()
    d.joint(name).qpos[0] = distance
    forward(b.model, d)
    for item in contents:
        joint(b, item).qpos[:3] += d.body(name).xpos - start


def jam(b, setup):
    position(b, PLATE, (3.70, 3.14, 0.785))
    place(b, ROLL, (3.70, 3.14, 0.809))


def garlic(b, setup):
    from .tableware import settle

    # Open the drawer under the west cutting board, carrying its contents.
    slide(b, "west_drawer_b1", 0.23, drawer_contents("west_b1"))
    place(b, "garlic_board_body", (4.004, 2.474, 0.852))
    place(b, "bok_choy_board_body", (0.355, 2.282, 0.94))
    position(b, PLATE, (0.35, 1.45, 0.959))
    place(b, "garlic_press_steel_body", (0.365, 2.032, 0.941))
    settle(b, setup, "garlic_board_body")


def drawer_contents(zone):
    import json
    from pathlib import Path

    rows = json.loads((Path(__file__).parents[1] / "data/layout.json").read_text())["rows"]
    return [
        row["name"] + "_" + part
        for row in rows
        if row.get("zone", "").startswith(zone)
        for part in row.get("poses", {})
    ]


def scale(b, setup):
    # Move the original mechanical scale and its bowl as one. Keep
    # the stage active so the spring can settle under the weight of the bowl.
    scale = "kitchen_scale_dial_housing"
    tree = b.model.body_treeid[b.model.body(scale).id]
    b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    center = b.data.body(scale).xpos.copy()
    rot = (
        Rotation.from_euler("z", -36, degrees=True)
        * Rotation.from_quat(b.data.body(scale).xquat, scalar_first=True).inv()
    )
    for name in (scale, "scale_bowl_steel_bowl"):
        q = joint(b, name).qpos
        q[:3] = world_pose(b, (3.805, 3.103, 0.770)) + rot.apply(q[:3] - center)
        q[3:] = (rot * Rotation.from_quat(q[3:], scalar_first=True)).as_quat(scalar_first=True)
    # The previous tare is still set. Start both ends of the 6:1 linkage together.
    b.data.joint("kitchen_scale_dial_knob").qpos[0] = 1.2
    b.data.joint("kitchen_scale_dial_dial").qpos[0] = 0.2
    joint(b, MAT).qpos[:] = world_pose(b, (0.302, 2.329, 0.901, 0.70710678, 0.0, 0.0, 0.70710678))
    # The fruit must come off before the resident can see an empty-bowl zero.
    place(b, "lemon_om_001_body", (3.820, 3.124, 1.016))
    place(b, "tangerine_body", (4.245, 2.910, 0.791))


def spoon(b, setup):
    from .tableware import settle

    position(b, SPOON, (4.000, 2.476, 0.856))
    place(b, BOWL, (3.875, 2.746, 0.7905))
    place(b, "bowl_drying_1_body", (4.127, 2.722, 0.801))
    place(b, SHUMAI, (3.875, 2.746, 0.804))
    settle(b, setup, BOWL, SHUMAI, SPOON)


def tea(b, setup):
    b.sim.behaviors["tea_press_upper"].set_initial_liquid(0.035, 22.0, kind="tea")
    b.sim.behaviors["tea_press"].s.update(steep_s=60.0, steep_eff_s=60.0)
    position(b, CUP, (4.06, 3.14, 0.820))
    position(b, SAUCER, (3.70, 3.14, 0.789))


def cart(b, setup):
    place(b, SPOON, (2.414, 2.052, 0.92))


def pills(b, setup):
    from .tableware import settle

    position(b, MAT, (3.771, 2.552, 0.770))
    position(b, SPOON, (3.775, 2.55, 0.787), 45)
    place(b, ROLL, (2.424, 2.069, 0.935))
    position(b, "pill_organizer_base", (2.222, 2.315, 0.918), 180)
    settle(b, setup, SPOON)


def freezer(b, setup):
    # Exchange the front positions in two stacked drawers. Neither food
    # can simply drop into its destination while the other is still there.
    place(b, SHUMAI, (2.30, 0.531, 0.410))
    place(b, "rice_dumpling_om_001_body", (2.30, 0.531, 0.671))


def egg(b, setup):
    b.data.joint("egg_slicer_wire_frame").qpos[0] = 1.6
    # The intact egg's segments share an origin. The slicer releases them
    # only when its frame crosses the seated egg.
    for part in ("p0", "p1", "p2", "core", "p4", "p5", "p6"):
        joint(b, "boiled_egg_peeled_" + part).qpos[:] = world_pose(b, (2.29, 2.54, 0.922, 1.0, 0.0, 0.0, 0.0))
    position(b, PLATE, (4.151, 2.68, 0.777))
    position(b, SPOON, (3.813, 2.813, 0.778))


def aisle(b, setup):
    b.data.joint("oven_door").qpos[0] = 1.45
    b.data.joint("north_sink_door_l").qpos[0] = 0.96
    b.data.joint("north_sink_door_r").qpos[0] = 0.78


def armrest(b, setup):
    from .tableware import settle

    b.data.joint("wheelchair_arm_r").qpos[0] = 1.62
    position(b, SPOON, (3.875, 3.14, 0.79))
    settle(b, setup, SPOON)


def dishes(b, setup):
    b.data.joint("dishwasher_door").qpos[0] = 1.55
    slide(b, "dishwasher_rack_up", 0.392, ("dw_bowl_1_body", "dw_bowl_2_body"))
    place(b, "brush_sink_body", (0.79, 3.553, 0.962))
    for name, y in zip((CUP, "tea_cup_nv_a01_2_body", "tea_cup_nv_a01_3_body"), (2.035, 2.215, 2.395)):
        position(b, name, (0.384, y, 0.95))


def cane(b, setup):
    place(b, "walking_cane_quad_lower", (2.98652, 2.14, 0.098))
