"""The asset pack as the engine expects it. Needs the pack (assets/); builds nothing.

    PYTHONPATH=. .venv/bin/python tests/test_assets.py

1. Every object folder has a row in the catalogue (assets/objects.json) and every row a folder.
2. A name is put together from its row: kind, then feature, then number; a name carries no code of where the object came from.
3. Every row names a licence and whom to credit.
4. Every object folder holds what the loader reads: object.json, collision.zip with exactly the pieces the description names,
   and a look for every visible part.
5. A description holds no record of how the object was made: no path of a builder's machine, no name of a file outside the pack.
6. Every object is used: the room's code and data name it, or another object's description does.
7. The table of collisions between the parts of one object (benchmark/s01/data/selfcollide.json) fits the objects: a row was made
   for the structure the object has now, and an object of three or more parts has a row. Without one the room excludes every
   collision inside the object and only warns, so a change to a description could switch an object's rules off unnoticed.
"""
import json
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from roboaide import paths                       # noqa: E402
from tests.helpers import Check                  # noqa: E402

LICENCES = {"CC-BY-4.0", "CC0-1.0", "Apache-2.0"}
CODES = re.compile(r"(^|_)(it|gn|gen|gso|oo|ph|abo|fx|tr|cn|v\d+|s\d\d)(_|$)")          # prefixes and suffixes of sources, batches and versions
STRAY = re.compile(r"/home/|/datadisk|assets_cache|meta\.json|\.venv")


def compose(row):
    return "_".join(str(x) for x in (row["kind"], row.get("feature"), row.get("number")) if x not in (None, ""))


def strings(value):
    if isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)
    elif isinstance(value, str):
        yield value


def main():
    c = Check("asset pack")
    if not os.path.isfile(os.path.join(paths.ASSETS, "objects.json")):
        c.ok("the asset pack is here (assets/objects.json; see docs/assets.md)", False)
        c.done()
    catalogue = json.load(open(os.path.join(paths.ASSETS, "objects.json"), encoding="utf-8"))
    folders = set(os.listdir(paths.OBJECTS))
    c.ok("every object folder has a catalogue row and every row a folder", folders == set(catalogue),
         dict(folders=len(folders), rows=len(catalogue), only_folder=sorted(folders - set(catalogue))[:5], only_row=sorted(set(catalogue) - folders)[:5]))
    wrong = [n for n, r in catalogue.items() if n != compose(r)]
    coded = [n for n in catalogue if CODES.search(n) or not re.fullmatch(r"[a-z][a-z0-9]*(_[a-z0-9]+)*", n)]
    c.ok("every name is kind, feature, number of its row and carries no source, batch or version code", not wrong and not coded, dict(not_composed=wrong[:5], coded=coded[:5]))
    c.ok("every row names a licence and whom to credit", all(r.get("licence") in LICENCES and r.get("attribution") for r in catalogue.values()),
         [n for n, r in catalogue.items() if r.get("licence") not in LICENCES or not r.get("attribution")][:5])
    incomplete, stray, referenced = [], [], set()
    for name in sorted(folders):
        d = os.path.join(paths.OBJECTS, name)
        desc = json.load(open(os.path.join(d, "object.json"), encoding="utf-8"))
        pieces = {p + ".obj" for b in desc["bodies"].values() for p in b["collision"]}
        with zipfile.ZipFile(os.path.join(d, "collision.zip")) as z:
            packed = set(z.namelist())
        visible = [k for k, b in desc["bodies"].items() if b["visual"]]
        looks = ["look.blend"] if os.path.isfile(os.path.join(d, "look.blend")) else ["look.glb"] if len(visible) == 1 else [f"look.{k}.glb" for k in visible]
        expected = {"object.json", "collision.zip", *looks}
        if packed != pieces or set(os.listdir(d)) != expected:
            incomplete.append((name, sorted(set(os.listdir(d)) ^ expected)[:3], len(packed ^ pieces)))
        text = [s for s in strings(desc) if STRAY.search(s)]
        if text:
            stray.append((name, text[0][:80]))
        for group, key in (("dispenser", "sheet_asset"), ("blister", "pill")):
            if isinstance(desc.get(group), dict) and desc[group].get(key):
                referenced.add(desc[group][key])
    c.ok("every object folder holds its description, exactly its collision pieces and a look for every visible part", not incomplete, incomplete[:5])
    c.ok("no description names a file outside the pack or a builder's machine", not stray, stray[:5])
    listed = [os.path.join(dp, f) for top in ("benchmark", "roboaide") for dp, _, fn in os.walk(os.path.join(ROOT, top)) for f in fn if f.endswith((".py", ".json", ".yaml"))]
    text = "\n".join(open(f, encoding="utf-8", errors="replace").read() for f in listed)
    c.ok("the room's code and data are there to be searched", len(listed) > 100, len(listed))
    words = set(re.findall(r"[a-z][a-z0-9_]*", text))
    numbered = {m.group(1) for m in re.finditer(r"([a-z][a-z_]*)\{", text)}          # names made in a loop: f"book{i}"
    unused = [n for n in sorted(catalogue) if n not in words and n not in referenced and not any(n.startswith(p) and n[len(p):].isdigit() for p in numbered)]
    c.ok("every object of the pack is used by the room", not unused, unused[:10])
    from roboaide.physics import selfcollide
    from roboaide.physics.asset import Asset
    rows = selfcollide.table(selfcollide.TABLE)["assets"]
    stale, missing = set(), set()
    for name in sorted(folders):
        meta = Asset(name).meta
        row = rows.get(name)
        if row is not None and row.get("signature") != selfcollide.signature(meta):
            stale.add(name)
        if row is None and 2 < len(meta.get("bodies", ())) <= 40 and not meta.get("self_collide"):
            missing.add(name)
    c.ok("every row of the self-collision table was made for the structure its object has now", not stale, sorted(stale))
    c.ok("every object of three or more parts has a row in the self-collision table", not missing, sorted(missing))
    c.ok("no row of the self-collision table is for an object that is not in the pack", not set(rows) - folders, sorted(set(rows) - folders)[:5])
    c.done()


if __name__ == "__main__":
    main()
