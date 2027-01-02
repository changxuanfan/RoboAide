"""Fixed requester and robot starts, in the room adapters' local frames and degrees."""

from benchmark.common import load_home

ROOMS = load_home()["rooms"]


def xyz(room, pose):
    """Translate a room-local point or free pose to HOME, retaining height and orientation."""
    ox, oy = ROOMS[room]["origin"]
    x, y, *rest = pose
    return [x + ox, y + oy, *rest]


STARTS = {
    "s01": [
        ((1.14, -0.93, 160), "edge"),
        ((1.14, -0.93, 160), "edge"),
        ((0.45, 1.25, -90), "wheelchair_rx"),
        ((0.21, -1.51, 120), "edge"),
        ((1.14, -0.93, 160), "edge"),
    ],
    "s02": [
        ((3.68, 1.10, 75), "old_person_table"),
        ((3.68, 1.10, 75), "old_person_table_rx"),
        ((3.68, 1.10, 75), "old_person_table_rx"),
        ((1.2, 1.6, 90), "old_person_table"),
        ((2.65, 1.1, 60), "old_person_table"),
    ],
    "s03": [
        ((1.96, 1.6, 180), "wc_coffee_rx@wc_coffee_east"),
        ((1.56, 1.56, 55), "sofa@sofa_seat_0"),
        ((1.55, 2.9, 10), "sofa@sofa_seat_0"),
        ((6.54, 0.79, 45), "sofa@entry_bench"),
        ((1.56, 1.56, 55), "sofa@sofa_seat_0"),
    ],
    "s04": [
        ((2.68, 1.38, 175), "vanity_aside"),
        ((3.15, 2.16, 180), "shower_seat_rx"),
        ((3.04, 2.06, -155), "vanity_aside"),
        ((3.04, 2.06, -155), "vanity_aside"),
        ((3.04, 2.06, -155), "vanity_aside"),
    ],
    "s05": [
        ((1.9, 2.05, 140), "stand@entry_side"),
        ((1.30, 2.72, -45), "stand_rx@study"),
        ((1.95, 2.00, -25), "stand@bedfoot"),
        ((1.30, 2.72, -45), "stand_rx@study"),
        ((1.30, 2.72, -75), "sit_chair_knees_up@desk_seat"),
    ],
    "s06": [
        ((2.23, 2.13, -90), "glider"),
        ((2.3, 2.10, 90), "changing_rx"),
        ((1.0, 2.9, -90), "glider_rx"),
        ((2.23, 2.13, -90), "glider"),
        ((2.23, 2.13, -90), "glider_rx"),
    ],
}
BABIES = {
    "h05-05": "s06/crib",
    "h06-01": "s06/crib",
    "h06-02": "s06/changing",
    "h06-04": "s06/crib",
}
CASTS = {}
PLACES = {}
for room, starts in STARTS.items():
    requester = {"s05": "child", "s06": "mother"}.get(room, "old_person")
    for index, (pose, opening) in enumerate(starts, start=1):
        state = f"h{room[1:]}-{index:02d}"
        CASTS[state] = {requester: f"{room}/{opening}"}
        if state in BABIES:
            CASTS[state]["baby"] = BABIES[state]
        PLACES[state] = tuple(xyz(room, pose))
