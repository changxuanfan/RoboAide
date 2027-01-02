"""Nursery openings, placements and initial device states."""

# scene_state (task initial_state) -> set-up
SCENE_STATES = {"sleeping_crib": "clear-sleeping-crib", "changing_pacifier": "pass-the-pacifier"}
CRIB_Z = 0.432  # mattress top at base height 2

SETUPS = {
    "pass-the-pacifier": dict(
        opening=dict(time="day", baby="changing", mother="changing_rx", lights="all_on"),
        states={},
        rows=[],
        delivery=True,
        robot_pose=(1.11, 2.21, 270.0),
    ),
    "clear-sleeping-crib": dict(
        opening=dict(time="night", baby="crib", mother="glider"),
        states={"crib": dict(rail_up=False, base_idx=2)},
        # the plush hippo is already in the crib (layout, sleep corner); the set-up adds the comforter and the bottle at the foot end
        # on the crib (host-relative: the crib frame's x runs along the mattress, foot end at -x)
        rows=[
            dict(
                object="comforter_muslin",
                name="comforter",
                on=dict(host="crib", at=[-0.46, 0.1425], tier=CRIB_Z, yaw=-75.0),
                fixed=False,
                zone="sleep",
            ),
            dict(
                object="bottle_spare",
                name="bottle_crib",
                on=dict(host="crib", at=[-0.48, -0.1775], tier=CRIB_Z, yaw=-90.0),
                fixed=False,
                zone="sleep",
            ),
        ],
        robot_pose=(
            1.11,
            2.21,
            270.0,
        ),  # +30 mm for the play rug (its north edge at 1.84); crib side, facing south along the crib, the crib on its right (the base, 0.66 x 0.54 m, starts off the play rug between the crib rail and the laundry basket)
    ),
}

# Service openings share one room. Any necessary object changes are made by the
# individual opening before the passive settling interval, never during a trial.
for _mother in ("glider", "glider_rx", "standing", "changing_rx"):
    _name = "nursery_" + _mother
    SCENE_STATES[_name] = _name
    SETUPS[_name] = dict(
        opening=dict(
            time="day", baby="changing" if _mother == "changing_rx" else "crib", mother=_mother, lights="all_on"
        ),
        states={},
        rows=[],
        robot_pose=(1.11, 2.21, 270.0),
    )


# The crib's inside (mattress top to the rail top) in the room frame: a hazard whose centre lies in it is "in the crib"
CRIB_INSIDE = dict(lo=[0.12, 1.27, 0.38], hi=[0.77, 2.49, 0.98])
FIXTURES = ("crib", "toy_shelf", "toy_chest", "feeding_cabinet", "changing_dresser", "wardrobe", "book_ledge")


def register_names(names):
    """Register task names without building the room."""
    for key, entries in (
        ("objects", ("pacifier", "plush_hippo", "comforter", "bottle_crib")),
        ("regions", ("crib_inside",)),
        ("frames", ("cart_slot", "feeding_slot")),
        ("obs_prefixes", ("crib.", "night_light_lamp.")),
    ):
        pool = names.setdefault(key, [])
        pool.extend(entry for entry in entries if entry not in pool)


# The care cart (a movable piece, by the clearance rule) stands in front of the hamper; an opening whose task needs the hamper
# or the floor between the dresser and the wardrobe moves it here first (outside every approach zone): {row name: ((x, y), yaw deg)}.
CART_PARK = {"care_cart": ((3.05, 2.26), 90.0)}
