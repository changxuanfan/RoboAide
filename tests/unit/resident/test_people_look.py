"""Regression check that every person a room builds is drawn with its own look in production images (images="blender"): each skin of
each person in the compiled model has an entry in the backend's scene_look["skins"] (roboaide/resident/render_look.with_people).
Without one the renderer falls back to the plain MuJoCo rgba: bald, flat grey, eyebrow cards, no fabric. Build only, nothing is
rendered.

Openings: every S01 state, every S02 opening with the old person, every S04 opening, the S06 openings, and S03 with the old person
and the child placed (S03's people come from its resident option).
Usage:
  .venv/bin/python tests/unit/resident/test_people_look.py            # all openings (8 processes, about 2 minutes)
  .venv/bin/python tests/unit/resident/test_people_look.py s02/breakfast ...
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
S03_PEOPLE = ["old_person/wc_coffee_rx@wc_coffee_east", "child/stand@child_front_door"]


def openings():
    from benchmark.s01 import adapter as s01
    from benchmark.s02 import room as s02
    from benchmark.s04 import room as s04
    from benchmark.s06 import setups as s06
    out = [f"s01/{s}" for s in s01.SCENE_STATES]
    out += [f"s02/{k}" for k, v in s02.openings().items() if v.get("person")]
    out += [f"s04/{k}" for k in s04.openings()]
    out += [f"s06/{k}" for k in s06.SCENE_STATES]
    return out + ["s03/empty"]


def one(key):
    import importlib

    room, state = key.split("/")
    opts = dict(images="blender", robot="standin")
    if room == "s03":
        opts["resident"] = S03_PEOPLE
    b = importlib.import_module(f"benchmark.{room}.adapter").build(scene_state=state, options=opts)
    m = b.model
    looks = (b.scene_look or {}).get("skins") or {}
    people = set()                                  # kinematic trees that own skin bones
    for s in range(m.nskin):
        a = m.skin_boneadr[s]
        people.add(int(m.body_rootid[m.skin_bonebodyid[a]]))
    skins = [m.skin(s).name for s in range(m.nskin)]
    missing = [n for n in skins if n not in looks]
    return dict(key=key, people=len(people), skins=len(skins), missing=missing)


def run(key):
    env = dict(os.environ, PYTHONPATH=ROOT)
    env.setdefault("MUJOCO_GL", "egl")
    p = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--one", key], cwd=ROOT, env=env, capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("PL_RESULT "):
            return json.loads(line[len("PL_RESULT "):])
    return dict(key=key, error=(p.stderr or p.stdout)[-2000:])


def main(keys, procs=8):
    sys.path.insert(0, ROOT)
    keys = keys or openings()
    with ThreadPoolExecutor(procs) as ex:
        res = list(ex.map(run, keys))
    bad = 0
    for r in res:
        if "error" in r:
            bad += 1
            print(f"FAIL  {r['key']}: could not be built  [{r['error'].splitlines()[-1] if r['error'] else ''}]")
            continue
        ok = r["skins"] > 0 and not r["missing"]
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {r['key']}: every person skin has its look  [{r['people']} people, {r['skins']} skins, "
              f"{len(r['missing'])} without a look{': ' + ', '.join(r['missing'][:6]) if r['missing'] else ''}]")
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        sys.path.insert(0, ROOT)
        print("PL_RESULT " + json.dumps(one(sys.argv[2])), flush=True)
    else:
        sys.exit(main(sys.argv[1:]))
