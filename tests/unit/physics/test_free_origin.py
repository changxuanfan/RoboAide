"""Free objects keep their body origin near their geometry.

MuJoCo places a free body's freejoint at the body frame and integrates its rotation about that point. An object authored in its
parent's frame (a stopper whose origin is the airpot's, 0.29 m below it) swings its geometry on that lever when it spins: measured
with a 28 g cylinder dropped 1.4 m at a tilt onto a 12 mm board, geometry 0-0.1 m from the body origin 0/6 landings bad, 0.3 m one
landing at 5e6 m/s; stopper_airpot as published 4/10 landings gained speed and 3 ended below the board, moved to its geometry 10/10
clean. The stress drops showed the same as +10-23 J jumps, 35-14146 m/s and objects through drawer floors.

Rule: for every object that is not fixed, the distance from its origin to its bounding box (0 when the origin is inside or on it)
is at most 0.1 m or at most half the object's largest extent (a tall object with its origin at its foot is fine).
Exceptions are listed with their reason; the asset tools move an origin (and the rooms' rows with it).
    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_free_origin.py
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide import paths
from tests.helpers import Check

LIMIT_M = 0.10
LIMIT_SIZE = 0.5
EXEMPT = {
    "wheelchair_cushion": "placed in the wheelchair frame by room code (S01 soft.py/adapter.py/bindings.py, "
                          "S02 room.py, S03 room.py/people.py, S04 bindings.py, home old_person_scene.py)",
    # wall-mounted or built-in: their origin is the wall or floor point they hang from, and every scene places them fixed
    "mirror_cabinet_round_af2": "wall-mounted; S04 layout places it fixed",
    "seat_shower_teak": "wall-mounted fold-down seat; S04 shower.py places it fixed",
    "pillow_child": "look over a spring-column surface; S05 mechanisms.py places it fixed",
    "cabinet_mirror_wide": "wall-mounted; no scene places it as a free object",
    "fish_feeder": "clipped to the tank rim; S05 mechanisms.py places it fixed",
    # free, but never dropped: it hangs on the shower column by a breakable weld and comes away only in the descale task
    "head_rain_twin": "the rain head's free twin, in the column's frame (S04 column.py); moving its origin needs a re-origined look",
}


def offset(meta):
    lo, hi = (np.array(v, float) for v in meta["bounds"])
    return float(np.linalg.norm(np.maximum(0.0, np.maximum(lo, -hi)))), float((hi - lo).max())


def main():
    c = Check("free objects keep their origin near their geometry")
    far, checked = [], 0
    for name in sorted(os.listdir(paths.OBJECTS)):
        p = os.path.join(paths.object_dir(name), "object.json")
        if not os.path.isfile(p):
            continue
        meta = json.load(open(p, encoding="utf-8"))
        if (meta.get("placement") or {}).get("fixed") or not meta.get("bounds"):
            continue
        checked += 1
        d, size = offset(meta)
        if d > LIMIT_M and d > LIMIT_SIZE * size and name not in EXEMPT:
            far.append((name, round(d, 3), round(size, 3)))
    c.ok(f"no free object has its origin more than {LIMIT_M} m and more than {LIMIT_SIZE} x its size from its geometry "
         f"({checked} objects)", not far, far[:10])
    stale = [n for n in EXEMPT if not os.path.isfile(os.path.join(paths.object_dir(n), "object.json")) or
             offset(json.load(open(os.path.join(paths.object_dir(n), "object.json"), encoding="utf-8")))[0] <= LIMIT_M]
    c.ok("every exception is still needed", not stale, stale)
    c.done()


if __name__ == "__main__":
    main()
