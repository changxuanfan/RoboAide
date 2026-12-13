"""S02 clear-breakfast: the leftovers box holds both buns of the task and its lid closes over them. The check is on the asset
bounds the grader's food_box region is derived from: the two buns, side by side on the box's long axis in their resting
orientation, fit the region with the lid's seat above them, and the lid covers the rim."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s02.devices import breakfast as BF


def _layout_objects(names):
    import json
    path = os.path.join(os.path.dirname(BF.__file__), "..", "data", "layout.json")
    rows = json.load(open(path))
    rows = rows["rows"]
    return [next(r["object"] for r in rows if r.get("name") == n) for n in names]


def test_two_buns_fit_the_food_box():
    spec = BF.REGIONS["food_box"]
    lo, hi = BF._region_box(spec)
    sizes = []
    for obj in _layout_objects(BF.BUNS):
        b = np.asarray(BF._object_json(obj)["bounds"], float)
        sizes.append(b[1] - b[0])
    sizes = np.array(sizes)
    long_side, short_side = (hi - lo)[0], (hi - lo)[1]
    assert sizes[:, 0].sum() <= long_side or sizes[:, 1].sum() <= long_side, (sizes, hi - lo)
    assert (np.minimum(sizes[:, 0], sizes[:, 1]) <= short_side).all(), (sizes, hi - lo)
    rim = BF._object_json(spec["cavity"][0])["bounds"][1][2]
    assert (sizes[:, 2] <= rim).all(), (sizes, rim)          # the lid seats on the rim above the buns


def test_lid_covers_the_rim():
    box = np.asarray(BF._object_json(BF.REGIONS["food_box"]["cavity"][0])["bounds"], float)
    lid = np.asarray(BF._object_json("food_box_lid")["bounds"], float)
    assert (lid[0][:2] <= box[0][:2]).all() and (lid[1][:2] >= box[1][:2]).all(), (lid, box)
