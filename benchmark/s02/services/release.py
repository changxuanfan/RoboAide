"""Exclude active grasps on service outcomes without requiring two empty hands."""
from copy import copy

# Include controls whose state can be propped up without bearing a payload.
# Payloads with measured support are handled below at their actual points of use.
_STATION = ("s03/reading_lamp_", "s03/side_lamp_")
_LOCAL = {
    1: ("kitchen_scale_dial_",),
    2: ("hawthorn_jam_jar_",),
    3: ("tap_", "north_sink_door_"),
    5: ("wheelchair_",),
    6: ("fridge_",),
    7: ("airpot_pump_", "stopper_airpot_"),
    8: ("rice_cooker_", "rc_pot_", "tap_"),
    9: ("kettle_sm_kitchenware_",),
    10: ("spoon_body", "spoon_old_person_body"),
    13: ("trolley_",),
    14: ("egg_slicer_wire_", "fridge_door_"),
    15: ("walking_cane_quad_",),
    16: ("oven_", "microwave_", "display_cab_door_"),
    17: ("dishwasher_",),
    18: ("fridge_door_",),
    19: ("trolley_", "oven_", "north_sink_door_"),
    20: ("tea_press_", "display_cab_door_"),
    21: ("display_cab_door_",),
    22: ("west_drawer_a2", "west_drawer_b1"),
    23: ("pill_organizer_",),
    25: ("fridge_drawer_",),
    26: ("tap_", "north_sink_door_"),
    27: ("oven_",),
    28: ("win_s02_n_",),
    29: ("wheelchair_",),
    30: ("fridge_",),
}
_VISIT = {
    3: ("s02/display_cab_door_",),
    6: ("s03/side_lamp_",),
    7: (*_STATION, "s03/living_fan_heater_"),
    9: (*_STATION, "s03/alarm_pendant_", "s02/s02_call_panel_"),
    10: ("s02/trolley_",),
}


def released(history, backend):
    held = backend.robot.state().get("holding")
    if not held:
        return True
    model = backend.model
    roots = {int(model.body_rootid[model.geom_bodyid[g]])
             for obj in held for g in backend.objects[obj]["geoms"]}
    controls = (_VISIT if hasattr(backend, "home") else _LOCAL).get(history.n, ())
    if any(model.body(root).name.startswith(controls) for root in roots):
        return False

    # Re-evaluate the pure endpoint without held items or supports. This permits
    # an unrelated held copy of a cup when two other cups already satisfy the task.
    def unassisted(b, item, supports):
        if int(model.body_rootid[model.body(item).id]) in roots:
            return False
        available = [k for k in supports if int(model.body_rootid[model.body(k).id]) not in roots]
        return bool(available) and history.supported(b, item, available)

    probe = copy(history)
    probe.supported = unassisted
    return bool(probe.check(backend)[0])
