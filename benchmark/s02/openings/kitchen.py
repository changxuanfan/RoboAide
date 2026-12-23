"""Arrange the kitchen before normal settling with the resident and robot present."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def joint(b, name):
    m = b.model
    j = m.body(name).jntadr[0]
    if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(f"Expected a loose item for {name}")
    return b.data.joint(j)


def place(b, name, xyz):
    """Position a loose item's center of mass, retaining its current orientation."""
    joint(b, name).qpos[:3] += np.asarray(xyz) - b.data.body(name).xipos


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
    mujoco.mj_forward(b.model, b.data)
    place(b, "rc_pot_pot", (1.32, 3.69, .725))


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
    mujoco.mj_forward(b.model, b.data)
    place(b, name, xyz)


def slide(b, name, distance, contents):
    """Extend a drawer and move the loose contents with it."""
    d = b.data
    start = d.body(name).xpos.copy()
    d.joint(name).qpos[0] = distance
    mujoco.mj_forward(b.model, d)
    for item in contents:
        joint(b, item).qpos[:3] += d.body(name).xpos - start


def jam(b, setup):
    position(b, PLATE, (3.70, 3.14, .785))
    place(b, ROLL, (3.70, 3.14, .809))


def garlic(b, setup):
    from .tableware import settle

    # Open the drawer under the west cutting board, carrying its contents.
    slide(b, "west_drawer_b1", .23, drawer_contents("west_b1"))
    place(b, "garlic_board_body", (4.004, 2.474, .852))
    place(b, "bok_choy_board_body", (.355, 2.282, .94))
    position(b, PLATE, (.35, 1.45, .959))
    place(b, "garlic_press_steel_body", (.365, 2.032, .941))
    settle(b, setup, "garlic_board_body")


def drawer_contents(zone):
    import json
    from pathlib import Path

    rows = json.loads((Path(__file__).parents[1] / "data/layout.json").read_text())["rows"]
    return [row["name"] + "_" + part for row in rows if row.get("zone", "").startswith(zone)
            for part in row.get("poses", {})]


def scale(b, setup):
    # Move the original mechanical scale and its empty bowl as one. Keep
    # the stage active so the spring can settle under the weight of the bowl.
    scale = "kitchen_scale_dial_housing"
    tree = b.model.body_treeid[b.model.body(scale).id]
    b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    center = b.data.body(scale).xpos.copy()
    rot = Rotation.from_euler("z", -36, degrees=True) * Rotation.from_quat(
        b.data.body(scale).xquat, scalar_first=True).inv()
    for name in (scale, "scale_bowl_steel_bowl"):
        q = joint(b, name).qpos
        q[:3] = (3.805, 3.103, .770) + rot.apply(q[:3] - center)
        q[3:] = (rot * Rotation.from_quat(q[3:], scalar_first=True)).as_quat(scalar_first=True)
    joint(b, MAT).qpos[:] = (.302, 2.329, .901, .70710678, 0., 0., .70710678)
    place(b, "lemon_om_001_body", (4.144, 2.909, .797))
    place(b, "tangerine_body", (4.245, 2.910, .791))


def spoon(b, setup):
    from .tableware import settle

    position(b, SPOON, (4.000, 2.476, .856))
    place(b, BOWL, (3.875, 2.746, .7905))
    place(b, "bowl_drying_1_body", (4.127, 2.722, .801))
    place(b, SHUMAI, (3.875, 2.746, .804))
    settle(b, setup, BOWL, SHUMAI, SPOON)


def tea(b, setup):
    b.sim.behaviors["tea_press_upper"].set_initial_liquid(.035, 22., kind="tea")
    b.sim.behaviors["tea_press"].s.update(steep_s=60., steep_eff_s=60.)
    position(b, CUP, (4.06, 3.14, .820))
    position(b, SAUCER, (3.70, 3.14, .789))


def cart(b, setup):
    place(b, SPOON, (2.414, 2.052, .92))


def pills(b, setup):
    position(b, MAT, (3.771, 2.552, .770))
    position(b, SPOON, (3.775, 2.55, .787), 45)
    place(b, ROLL, (2.424, 2.069, .935))
    position(b, "pill_organizer_base", (2.222, 2.315, .918), 180)


def freezer(b, setup):
    position(b, PLATE, (3.827, 2.829, .772))
    place(b, SHUMAI, (3.827, 2.829, .799))
    position(b, "pack_milk_pack", (3.88, 3.14, .83))
    place(b, "rice_dumpling_om_001_body", (2.23, .493, .704))


def egg(b, setup):
    b.data.joint("egg_slicer_wire_frame").qpos[0] = 1.6
    # The intact egg's segments share an origin. The slicer releases them
    # only when its frame crosses the seated egg.
    for part in ("p0", "p1", "p2", "core", "p4", "p5", "p6"):
        joint(b, "boiled_egg_peeled_" + part).qpos[:] = (2.29, 2.54, .922, 1., 0., 0., 0.)
    position(b, PLATE, (4.151, 2.68, .777))
    position(b, SPOON, (3.813, 2.813, .778))


def aisle(b, setup):
    b.data.joint("oven_door").qpos[0] = 1.45
    b.data.joint("north_sink_door_l").qpos[0] = .96
    b.data.joint("north_sink_door_r").qpos[0] = .78


def armrest(b, setup):
    from .tableware import settle

    b.data.joint("wheelchair_arm_r").qpos[0] = 1.62
    position(b, SPOON, (3.875, 3.14, .79))
    settle(b, setup, SPOON)


def dishes(b, setup):
    b.data.joint("dishwasher_door").qpos[0] = 1.55
    slide(b, "dishwasher_rack_up", .392, ("dw_bowl_1_body", "dw_bowl_2_body"))
    place(b, "brush_sink_body", (.79, 3.553, .962))
    for name, y in zip((CUP, "tea_cup_nv_a01_2_body", "tea_cup_nv_a01_3_body"),
                       (2.035, 2.215, 2.395)):
        position(b, name, (.384, y, .95))


def cane(b, setup):
    place(b, "walking_cane_quad_lower", (2.98652, 2.14, .098))
