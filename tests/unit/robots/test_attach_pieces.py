"""A robot's hand or arm attached into another spec compiles for every robot: the in-memory collision pieces (meshpack) come
along. MuJoCo copies the attached meshes, which name their pieces by path, but not the bytes; meshpack.attach_body and
meshpack.attach put them into the new spec (meshpack.carry). Also: without that the two robots whose pieces are held in memory
(TIAGo++, RB-Y1) do not compile, and no code calls MjsFrame.attach_body except through meshpack.
Run: .venv/bin/python tests/unit/robots/test_attach_pieces.py"""
import os
import re
import sys
import warnings

import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.robots import hands, meshpack

FAIL = 0
IN_MEMORY = ("tiago_dual", "rby1a")          # robots whose collision pieces come from collision.npz


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]", flush=True)


def fresh_attach(robot, carry=True):
    """hands.hand(robot), then its hand body attached into a new spec (as a grasp study does); returns the compiled model or the
    error text."""
    spec_h, desc, *_ = hands.hand(robot)
    spec = mujoco.MjSpec()
    frame = spec.worldbody.add_body(name="mount").add_frame()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if carry:
                meshpack.attach_body(spec, frame, spec_h.body(desc.hand_body), "h_")
            else:
                frame.attach_body(spec_h.body(desc.hand_body), "h_", "")
            return spec.compile()
    except Exception as e:
        return str(e).replace(ROOT, "<repo>")


for robot in hands.HANDS:
    got = fresh_attach(robot)
    check(f"{robot}: hand() attached into a new spec compiles", isinstance(got, mujoco.MjModel),
          f"{got.nmesh} meshes" if isinstance(got, mujoco.MjModel) else got[:160])
    try:
        model = hands._alone(robot)
        check(f"{robot}: the hand alone (hands._alone, the same attach inside the package) compiles", model.nbody > 1, f"{model.nbody} bodies")
    except Exception as e:
        check(f"{robot}: the hand alone (hands._alone, the same attach inside the package) compiles", False, str(e).replace(ROOT, "<repo>")[:160])
    try:
        model, _data = hands.arm(robot)[:2]
        check(f"{robot}: the arm attached on a mount (hands.arm) compiles", model.nbody > 1, f"{model.nbody} bodies")
    except Exception as e:
        check(f"{robot}: the arm attached on a mount (hands.arm) compiles", False, str(e).replace(ROOT, "<repo>")[:160])

for robot in IN_MEMORY:
    got = fresh_attach(robot, carry=False)
    check(f"{robot}: without carrying the pieces the attached hand does not compile (the case this test guards)",
          isinstance(got, str) and "Error opening file" in got, got[:120] if isinstance(got, str) else "compiled")

raw = []
for top in ("roboaide", "benchmark", "tests"):
    for dp, dn, fn in os.walk(os.path.join(ROOT, top)):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in fn:
            p = os.path.join(dp, f)
            if not f.endswith(".py") or p.endswith(os.path.join("robots", "meshpack.py")) or p == os.path.abspath(__file__):
                continue
            with open(p, encoding="utf-8") as fh:
                for i, line in enumerate(fh, 1):
                    if re.search(r"(?<!meshpack)\.attach_body\(", line) and not line.lstrip().startswith("#"):
                        raw.append(f"{os.path.relpath(p, ROOT)}:{i}")
check("no MjsFrame.attach_body call outside meshpack (every body attach keeps the pieces)", not raw, ", ".join(raw[:5]))
sys.exit(1 if FAIL else 0)
