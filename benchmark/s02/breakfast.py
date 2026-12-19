import mujoco

from roboaide import room_view

SINK_ITEMS = ("porridge_bowl", "side_dish", "plate", "chopsticks", "chopstick_2")
BUNS = ("bun_1", "bun_2")
RIGHT_HAND_ITEMS = ("medicine", "water_cup")
BREAKFAST_ITEMS = (*SINK_ITEMS, *BUNS, *RIGHT_HAND_ITEMS, "food_box", "food_box_lid")
LID_TOL_M = 0.006


def rows(model):
    """Behaviour rows of the breakfast opening: the water cup (LiquidContainer, 0.15 L of water) and the leftovers box lid
    (PressFitPlug on the box rim; its weld starts inactive: the lid lies beside the box). Returns (rows, frames)."""
    def has(b):
        return room_view.name2id(model, mujoco.mjtObj.mjOBJ_BODY, b) >= 0
    B, F = [], {}
    if has("water_cup_cup"):
        F["water_cup_opening"] = dict(body="water_cup_cup", pos=[0.0, 0.0, 0.119])
        B.append(dict(name="water_cup", type="LiquidContainer", bind=dict(opening="water_cup_opening", lid="water_cup_cup_lid"),
                      params=dict(capacity_l=0.2, radius=0.03, height=0.08, volume_l=0.15, temp_c=22.0)))
    if has("food_box_box") and has("food_box_lid_lid"):
        F["food_box_rim"] = dict(body="food_box_box", pos=[0.0, 0.0, 0.07])
        F["food_box_lid_seat"] = dict(body="food_box_lid_lid", pos=[0.0, 0.0, 0.0])
        B.append(dict(name="food_box_lid_fit", type="PressFitPlug",
                      bind=dict(force="food_box_lid_weld", lid="food_box_lid_seat", seat="food_box_rim", weld="food_box_lid_weld",
                                capture="food_box_lid_weld"), params=dict(release_force=6.0, tol=LID_TOL_M)))
    return B, F
