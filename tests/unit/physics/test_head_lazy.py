"""model.HEAD and the test rig's HEAD / HEAD_DEG are built from PHYSICS when read: unchanged text by default, and a change of
PHYSICS["timestep"] after import reaches models compiled from them (a string made at import kept the import-time step, which once
made a whole dt A/B run at 1 ms).
Run: .venv/bin/python tests/unit/physics/test_head_lazy.py"""
import os
import sys

import mujoco

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics import model
from tests.unit.behaviors import rig

FAIL = 0


def check(name, ok, detail=""):
    global FAIL
    FAIL += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}  [{detail}]")


def dt_of(head):
    return float(mujoco.MjModel.from_xml_string(head + "<worldbody/></mujoco>").opt.timestep)


base = float(model.PHYSICS["timestep"])
check("model.HEAD is head()", model.HEAD == model.head())
check("rig.HEAD_DEG is rig.HEAD in degrees", rig.HEAD_DEG == rig.HEAD.replace('angle="radian"', 'angle="degree"', 1))
check("default: the heads compile at PHYSICS' timestep", dt_of(model.HEAD) == dt_of(rig.HEAD) == base, (dt_of(model.HEAD), base))
model.PHYSICS["timestep"] = 0.002
try:
    check("PHYSICS timestep changed after import: model.HEAD, rig.HEAD and rig.HEAD_DEG follow",
          dt_of(model.HEAD) == dt_of(rig.HEAD) == dt_of(rig.HEAD_DEG) == 0.002, (dt_of(model.HEAD), dt_of(rig.HEAD), dt_of(rig.HEAD_DEG)))
    check("rig.build follows too", float(rig.build("")[0].opt.timestep) == 0.002)
finally:
    model.PHYSICS["timestep"] = base
check("restored", dt_of(model.HEAD) == base)
try:
    getattr(model, "NO_SUCH_NAME")  # noqa: B009
    check("an unknown attribute still raises AttributeError", False)
except AttributeError:
    check("an unknown attribute still raises AttributeError", True)
sys.exit(1 if FAIL else 0)
