"""The layout table of the S01 room (benchmark/s01/data/layout.json) is well formed. Needs the asset pack; builds nothing.

    PYTHONPATH=. .venv/bin/python tests/test_layout.py

Every row is an object, a camera, a piece of model text or a step, with the keys of its kind; every object is in the asset
catalogue; every "when" names options of the room and values they take; in each opening every instance has a name of its own; no
row holds a path of the machine that wrote the table.
"""
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from roboaide import paths                       # noqa: E402
from tests.helpers import Check                  # noqa: E402
from benchmark.s01 import room                   # noqa: E402

KEYS = dict(object={"object", "name", "xy", "yaw", "z", "pose", "mass", "fixed", "raw", "collide"}, camera={"camera", "pos", "target", "fovy"},
            xml={"xml", "into"}, step={"step"})


def kind(row):
    return next((k for k in KEYS if k in row), None)


if __name__ == "__main__":
    c = Check("the layout table of the S01 room")
    with open(room.LAYOUT, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    with open(os.path.join(paths.ASSETS, "objects.json"), encoding="utf-8") as f:
        catalogue = set(json.load(f))
    bad = [row for row in rows if kind(row) is None or not set(row) - {"when"} <= KEYS[kind(row)]]
    c.ok(f"each of the {len(rows)} rows is an object, a camera, a piece of model text or a step, with the keys of its kind", not bad, bad[:2] or "")
    missing = sorted({row["object"] for row in rows if "object" in row} - catalogue)
    c.ok("every object of the table is in the asset catalogue", not missing, missing[:5] or "")
    bad = [row["into"] for row in rows if "xml" in row and row["into"] not in ("world", "contact", "equality", "actuator")]
    c.ok("model text goes into the world, the contacts, the equalities or the actuators", not bad, bad[:3] or "")
    bad = [row["step"] for row in rows if "step" in row and row["step"] not in room.STEPS]
    c.ok("every step is one the room module does", not bad, bad[:3] or "")
    bad = [row["when"] for row in rows
           if any(k not in room.OPTIONS or not values or not set(values) <= set(room.OPTIONS[k]) for k, values in row.get("when", {}).items())]
    c.ok('every "when" names options of the room and values they take', not bad, bad[:2] or "")
    openings = [o for o in (dict(zip(room.OPTIONS, v)) for v in itertools.product(*room.OPTIONS.values())) if o["state"] == "semi" or not o["worn_cannula"]]
    twice, counts = set(), set()
    for o in openings:
        names = [row.get("name", row["object"]) for row in room.layout(**o) if "object" in row]
        counts.add(len(names))
        twice |= {n for n in names if names.count(n) > 1}
    c.ok(f"in each of the {len(openings)} openings every instance has a name of its own ({min(counts)} to {max(counts)} instances)", not twice, sorted(twice)[:5] or "")
    stray = [json.dumps(row)[:80] for row in rows if paths.ROOT in json.dumps(row) or "/home/" in json.dumps(row)]
    c.ok("no row holds a path of a machine", not stray, stray[:2] or "")
    c.done()
