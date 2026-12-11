"""Comfortable joint angles in every published household opening (a review of S06's glider still found "mum's arm is turned
inward like it's broken").

Each record's settled joint angles (joints_deg) must lie inside roboaide.resident.comfort's comfortable ranges: forearm rotation,
wrist flexion and deviation, elbow (no hyperextension, not at the flexion stop), shoulder rotation, knee rotation and flexion, ankle,
hip; every other axis within 90 % of its anatomical range. A failing record names the axis, its angle and the range.

    PYTHONPATH=. .venv/bin/python tests/unit/resident/test_household_comfort.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

if __name__ == "__main__":
    from roboaide.resident import comfort
    from roboaide.resident import household_poses as ho
    from tests.unit.behaviors.rig import Check
    c = Check("household comfort")
    recs = ho.load_openings()
    for key in sorted(recs):
        bad = comfort.check(recs[key]["joints_deg"], recs[key].get("role"))
        c.ok(f"{key}: every joint inside its comfortable range", not bad,
             json.dumps([dict(joint=f"{b}:{a}", deg=v, range=list(r)) for b, a, v, r in bad])[:400] if bad else "")
    sys.exit(c.done())
