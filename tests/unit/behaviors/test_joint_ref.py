"""Optional joint "ref" in an asset's meta (roboaide/physics/asset.py): a joint with "ref" writes ref="..." (MuJoCo's qpos0 of the
joint, in the build's angle unit) and nothing else in the body XML changes; a joint without it writes no ref attribute.
Run: .venv/bin/python tests/unit/behaviors/test_joint_ref.py"""
import copy
import math
import os
import re
import sys

import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.physics.asset import Asset
from tests.unit.behaviors.rig import Check

C = Check("joint ref in asset meta")
REF = re.compile(r' ref="[^"]*"')

# fan_heater: the tip-over switch is a slide joint (ref in metres), the housing's pitch a hinge (ref in the angle unit)
meta = copy.deepcopy(Asset("fan_heater").meta)
for b in meta["bodies"].values():
    (b.get("joint") or {}).pop("ref", None)


def build(refs, angle="radian"):
    a = Asset("fan_heater")
    a.meta = copy.deepcopy(meta)
    for body, ref in refs.items():
        a.meta["bodies"][body]["joint"]["ref"] = ref
    return a, a.body_xml(pos=(0, 0, 0), fixed=False, prefix="h_", angle=angle)


_, plain = build({})
C.ok("without ref: no ref attribute is written", not REF.search(plain))
for angle in ("degree", "radian"):
    _, p = build({}, angle)
    _, x = build({"tip": 0.0055, "housing": 10.0}, angle)
    hinge = 10.0 if angle == "degree" else math.radians(10.0)
    C.ok(f"with ref ({angle}): ref written on exactly those two joints, nothing else changes",
         REF.sub("", x) == p and x.count(' ref="') == 2 and ' ref="0.0055"' in x and f' ref="{hinge:.6g}"' in x)

a, withref = build({"tip": 0.0055, "housing": 10.0})
try:
    m = mujoco.MjModel.from_xml_string(f"<mujoco><compiler angle='radian'/><asset>{a.asset_xml}</asset><worldbody>{withref}</worldbody></mujoco>")
    tip = float(m.qpos0[m.jnt_qposadr[m.joint("h__tip").id]])
    pitch = float(m.qpos0[m.jnt_qposadr[m.joint("h__pitch").id]])
    C.ok("MuJoCo takes it as qpos0 of the joint", abs(tip - 0.0055) < 1e-12 and abs(pitch - math.radians(10.0)) < 1e-6, (tip, pitch))
except Exception as e:
    C.ok("MuJoCo takes it as qpos0 of the joint", False, f"{type(e).__name__}: {e}"[:200])
C.done()
