"""Room-independent openings for services in a single occupied apartment."""

import numpy as np

from . import from_s01, from_s02, from_s03, from_s04, from_s05, from_s06
from .placement import configure, stage_hinge
from .starts import BABIES, CASTS, PLACES, xyz

__all__ = ["CASTS", "OPENINGS", "PLACES", "awake", "configure", "route", "stage_hinge", "xyz"]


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
        for name in (
            "wheelchair_frame_r",
            "wheelchair_cushion_cushion",
            "shopping_bag_body",
            "in_shopping_bag_00_drink_box_1_body",
            "in_shopping_bag_01_bread_brioche_body",
            "in_shopping_bag_02_apple_green_body",
        ):
            stage[name] = b.data.body(name).xpos + [0.26, -3.20, 0.0]
        stage["wooden_stool_body"] = [-0.2, 1.64, 0.001]
    if key == "H01-04":
        stage["wooden_stool_body"] = [3.92, 5.45, 0.001]

    # The cushion lies in the kitchen approach. H03-01 places it with the trolley.
    if kitchen and key != "H03-01":
        stage["s03/floor_cushion_body"] = [3.92, 6.08, 0.109]
    if bedroom_door:
        # Seat the leaf against the magnetic floor stop. The closer is
        # still active and takes over as soon as the door is pulled away.
        from benchmark.s01.bindings import ENTRY_DOOR_STOP_DEG

        doors["door_"] = np.deg2rad(ENTRY_DOOR_STOP_DEG)
        stage["s03/f_flower_pot_0x_body"] = [1.58, 3.09, 0.050]
    if key.startswith("H04-") or bath_visit:
        opening["s04/bath_door_door"] = np.pi / 3 if key == "H01-01" else np.pi / 2
        keep.append("s04/bath_door_leaf")

    # The sofa plant and pouf otherwise stand in front of the child's door.
    # The palm and shoe box occupy the narrow turn around the foyer cabinet.
    if child_room or through_foyer:
        for name in ("s03/rug_sharpener_body", "s03/rug_sharpener_drawer"):
            stage[name] = b.data.body(name).xpos + [0.0, 0.27, 0.003]
        stage["s03/plant_sofa_end_body"] = [1.55, 4.95, 0.01235]
        stage["s03/pouf_body"] = [3.8, 1.99, 0.001] if key == "H01-05" else [0.82, -1.45, 0.001]
    if through_foyer:
        stage["s03/foyer_palm_body"] = [0.93, 1.73, 0.001] if key == "H06-04" else [-4.29, 4.24, 0.001]
        stage["s03/foyer_shoe_box_box"] = [5.54, 3.07, 0.009]
    # Use the small floor pots as physical doorstops. The closers remain active.
    if child_room:
        doors["shell_door_s05_"] = 1.665
        stage["s02/plant_e_body"] = [4.128, 1.962, 0.0003]
    if nursery:
        doors["shell_door_s06_"] = 1.665
        # Park the rollator clear of the nursery entrance. Its hooked basket has a separate root.
        rear = "s03/rollator_four_wheel_rear"
        basket = "s03/rollator_basket_hooked_basket"
        shift = np.array([1.005, -0.755]) - b.data.joint(rear + "_free").qpos[:2]
        for body in (rear, basket):
            pos = b.data.joint(body + "_free").qpos[:3].copy()
            pos[:2] += shift
            stage[body] = pos
        stage["s02/plant_e_body"] = [6.64, 1.962, 0.0003]
        if child_room:
            stage["s05/floor_plant_body"] = [4.095, 1.835, 0.00075]
    if BABIES.get(key.lower()) == "s06/crib":
        # Leave the crib empty for the infant. The lunch task uses the centre of the bench.
        x = 2.43 if key == "H06-04" else 2.225
        stage["s06/plush_hippo_body"] = xyz("s06", (x, 0.19, 0.49))
    if key == "H06-02":
        sheep = "s06/rug_lacing_sheep_body"
        stage[sheep] = b.data.body(sheep).xpos + [0.20, -0.35, 0.022]
    if key in {"H03-03", "H05-01"}:
        stage["s03/bal_mop_bucket_bucket"] = [0.735, 6.98, 0.014]
        stage["s03/f_dustbin_0_body"] = [2.285, 7.035, 0.001]
        opening["shell_balcony_slider_door"] = 1.55
        keep.append("shell_balcony_slider_leaf")
    setup = {}
    configure(b, setup, dict(doors=doors, opening=opening, stage=stage, keep=keep))
    return setup["keep_awake"]


OPENINGS = {
    **from_s01.OPENINGS,
    **from_s02.OPENINGS,
    **from_s03.OPENINGS,
    **from_s04.OPENINGS,
    **from_s05.OPENINGS,
    **from_s06.OPENINGS,
}
