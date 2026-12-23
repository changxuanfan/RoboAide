"""Room-independent openings for services in a single occupied apartment."""
import mujoco
import numpy as np
from scipy.optimize import least_squares

from .starts import CASTS, PLACES, xyz


def stage_hinge(m, d, prefix, angle):
    """Place the passive door and its closer together before settling, with the linkage intact."""
    e = m.equality(prefix + "closer_link").id
    i, j = m.eq_obj1id[e], m.eq_obj2id[e]
    p, q = m.eq_data[e, :3], m.eq_data[e, 3:6]

    def residual(x):
        d.joint(prefix + "closer_arm").qpos[0], d.joint(prefix + "closer_forearm").qpos[0] = x
        mujoco.mj_kinematics(m, d)
        return (d.xpos[i] + d.xmat[i].reshape(3, 3) @ p - d.xpos[j] - d.xmat[j].reshape(3, 3) @ q)[:2]

    x = np.zeros(2)
    for a in np.linspace(0, angle, 6):
        d.joint(prefix + "door").qpos[0] = a
        x = least_squares(residual, x, gtol=1e-10).x
        if not np.linalg.norm(residual(x)) < 1e-5:
            raise ValueError(f"unmatched door closer {prefix}")


def configure(b, setup, spec):
    """Apply a declared opening from a service prepare hook. HOME performs the sleep pass and warm-up."""
    m, d = b.model, b.data
    if b.t:
        raise RuntimeError("an opening requires a fresh apartment")
    keep = list(setup.get("keep_awake", ())) + list(spec.get("keep", ()))
    doors = dict(spec.get("doors", {}))
    if "hinge" in spec:
        doors["door_"] = spec["hinge"]
    for prefix, angle in doors.items():
        stage_hinge(m, d, prefix, angle)
        keep.append(prefix + "leaf")
    if "seat_origin" in spec or "chair" in spec:
        from benchmark.shared.care import move_seated

        x, y, heading = spec["seat_origin"] if "seat_origin" in spec else (*spec["chair"], 90.)
        move_seated(d, (x, y), heading - 90.)
    for name, value in spec.get("opening", {}).items():
        d.joint(name).qpos[:] = value
    for name, position in spec.get("stage", {}).items():
        body = m.body(name).id
        j = int(m.body_jntadr[body])
        if (m.body_rootid[body] != body or j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
                or len(position) not in (3, 7)):
            raise ValueError(f"expected a free body and a position or pose for {name}")
        d.joint(j).qpos[:len(position)] = position
        keep.append(name)
    setup["keep_awake"] = keep
    mujoco.mj_forward(m, d)


def awake(people, setup):
    """Keep residents, occupied supports and staged props active through the settling interval."""
    roots = [person["prefix"] + "root" for person in people.values()]
    if "old_person" in people:
        roots.extend(["wheelchair_frame_r", "wheelchair_cushion_cushion"])
        if people["old_person"]["room"] == "s04":
            roots.append("s04/bath_door_leaf")
    return roots + list(setup.get("keep_awake", ()))


def route(b, key):
    """Open the connecting doors before staging the task. The kitchen stack is normally open."""
    bath_visit = key in {"H01-01", "H01-02", "H01-05"}
    kitchen = key.startswith(("H02-", "H03-")) or key in {"H01-03", "H01-04", "H05-04", "H06-04"}
    bedroom_door = key in {"H01-03", "H01-04", "H01-05", "H02-04", "H02-05", "H03-04", "H03-05", "H04-04", "H04-05"}
    through_foyer = key in {"H01-05", "H03-04", "H05-02", "H05-05", "H06-04", "H06-05"}
    child_room = key.startswith("H05-") or key == "H06-05"
    nursery = key.startswith("H06-") or key == "H05-05"
    doors, opening, stage, keep = {}, {}, {}, []


    # Keep the loaded, unoccupied bedroom chair together beside the bed on bath trips.
    if bath_visit:
        for name in ("wheelchair_frame_r", "wheelchair_cushion_cushion", "shopping_bag_body",
                     "in_shopping_bag_00_drink_box_1_body", "in_shopping_bag_01_bread_brioche_body",
                     "in_shopping_bag_02_apple_green_body"):
            stage[name] = b.data.body(name).xpos + [.26, -3.20, 0.]
        stage["wooden_stool_body"] = [-.2, 1.64, .001]
    if key == "H01-04":
        stage["wooden_stool_body"] = [3.92, 5.45, .001]

    # The cushion lies in the kitchen approach. H03-01 places it with the trolley.
    if kitchen and key != "H03-01":
        stage["s03/floor_cushion_body"] = [3.92, 6.08, .109]
    if bedroom_door:
        # Seat the leaf against the magnetic floor stop. The closer is
        # still active and takes over as soon as the door is pulled away.
        from benchmark.s01.bindings import ENTRY_DOOR_STOP_DEG

        doors["door_"] = np.deg2rad(ENTRY_DOOR_STOP_DEG)
        stage["s03/f_flower_pot_0x_body"] = [1.58, 3.09, .050]
    if key.startswith("H04-") or bath_visit:
        opening["s04/bath_door_door"] = np.pi / 3 if key == "H01-01" else np.pi / 2
        keep.append("s04/bath_door_leaf")

    # The sofa plant and pouf otherwise stand in front of the child's door.
    # The palm and shoe box occupy the narrow turn around the foyer cabinet.
    if child_room or through_foyer:
        for name in ("s03/rug_sharpener_body", "s03/rug_sharpener_drawer"):
            stage[name] = b.data.body(name).xpos + [0., .27, .003]
        stage["s03/plant_sofa_end_body"] = [1.55, 4.95, .01235]
        stage["s03/pouf_body"] = [3.8, 1.99, .001] if key == "H01-05" else [.82, -1.45, .001]
    if through_foyer:
        stage["s03/foyer_palm_body"] = [.93, 1.73, .001] if key == "H06-04" else [-4.29, 4.24, .001]
        stage["s03/foyer_shoe_box_box"] = [5.54, 3.07, .009]
    # Use the small floor pots as physical doorstops. The closers remain active.
    if child_room:
        doors["shell_door_s05_"] = 1.665
        stage["s02/plant_e_body"] = [4.128, 1.962, .0003]
    if nursery:
        doors["shell_door_s06_"] = 1.665
        # Park the rollator clear of the nursery entrance. Its hooked basket has a separate root.
        rear = "s03/rollator_four_wheel_rear"
        basket = "s03/rollator_basket_hooked_basket"
        shift = np.array([1.005, -.755]) - b.data.joint(rear + "_free").qpos[:2]
        for body in (rear, basket):
            pos = b.data.joint(body + "_free").qpos[:3].copy()
            pos[:2] += shift
            stage[body] = pos
        stage["s02/plant_e_body"] = [6.64, 1.962, .0003]
        if child_room:
            stage["s05/floor_plant_body"] = [4.095, 1.835, .00075]
    if key == "H06-02":
        sheep = "s06/rug_lacing_sheep_body"
        stage[sheep] = b.data.body(sheep).xpos + [.20, -.35, .022]
    if key in {"H03-03", "H05-01"}:
        stage["s03/bal_mop_bucket_bucket"] = [.735, 6.98, .014]
        stage["s03/f_dustbin_0_body"] = [2.285, 7.035, .001]
        opening["shell_balcony_slider_door"] = 1.55
        keep.append("shell_balcony_slider_leaf")
    setup = {}
    configure(b, setup, dict(doors=doors, opening=opening, stage=stage, keep=keep))
    return setup["keep_awake"]


# Import after the common helpers, which the individual openings use.
from . import from_s01, from_s02, from_s03, from_s04, from_s05, from_s06

OPENINGS = {
    **from_s01.OPENINGS,
    **from_s02.OPENINGS,
    **from_s03.OPENINGS,
    **from_s04.OPENINGS,
    **from_s05.OPENINGS,
    **from_s06.OPENINGS,
}
