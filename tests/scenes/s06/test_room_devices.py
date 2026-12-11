"""S06 room with its mechanism prototypes (third test layer: a device that passes alone must also pass in the room): the room compiles
with every device, the opening states hold at rest for 3 s (everything awake), nothing drifts or sinks, and every device's state reads
as the opening says."""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06 import adapter, bindings, room
from roboaide.behaviors import World
from roboaide.physics.step import step_capped
from tests.unit.behaviors.rig import Check

C = Check("S06 room with mechanism prototypes")
model, data, scene = adapter.build_room()
room.apply_device_states(model, data, scene)
specs, frames = bindings.make(model, data, scene)
w = World(model, data, specs, frames=frames)
C.ok("the room compiles with every prototype and its bindings", len(w.behaviors) >= 18, f"{len(w.behaviors)} behaviours, {model.nbody} bodies, {model.ngeom} geoms")
free = [b for b in range(model.nbody) if model.body_jntnum[b] and model.jnt_type[model.body_jntadr[b]] == mujoco.mjtJoint.mjJNT_FREE]


def run(sec):
    for _ in range(int(round(sec / model.opt.timestep))):
        step_capped(model, data)
        w.step()


run(1.0)
p1 = data.xpos[free].copy()
run(2.0)
moved = np.linalg.norm(data.xpos[free] - p1, axis=1)
worst = int(np.argmax(moved))
C.ok("at rest: no free body moves more than 1 mm between 1 s and 3 s", moved.max() <= 0.001,
     f"worst {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, free[worst])} {1000 * moved.max():.3f} mm over {len(free)} free bodies")
C.ok("no numerical failure", np.isfinite(data.qpos).all() and np.abs(data.qvel).max() < 10)
deep = []
for i in range(data.ncon):
    c = data.contact[i]
    d = mujoco.mj_geomDistance(model, data, c.geom1, c.geom2, 0.01, None)
    if d < -0.003:
        deep.append((mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1), mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2), round(1000 * d, 1)))
C.ok("no contact deeper than 3 mm (mj_geomDistance)", not deep, str(sorted(set(deep))[:6]))
s = lambda k: w.behaviors[k.split(".")[0]].s[k.split(".")[1]]
C.ok("crib: side up and secured, base at height 2 and locked", s("crib.secured") and s("crib.base_idx") == 2 and s("crib.base_locked"))
C.ok("changing dresser: all closed, bottom drawer latched", s("changing_dresser.top_closed") and s("changing_dresser.mid_closed") and s("changing_dresser.latched"))
C.ok("bottle warmer: off, ring off, chamber empty", s("bottle_warmer.mode") == "off" and s("bottle_warmer.ring") == "off" and not s("bottle_warmer.occupied"))
C.ok("steriliser: hood shut, idle, no water", s("steriliser.hood_shut") and not s("steriliser.running") and not s("steriliser.water_ok"))
C.ok("wipes warmer: off, lid shut, one stack in (60 wipes)", not s("wipes_warmer.power_on") and s("wipes_warmer.lid_shut") and s("wipes_warmer.count") == 60)
C.ok("diaper pail: sealed", s("diaper_pail.sealed"))
C.ok("mobile: clamped on the crib rail, not running", s("mobile.clamped") and s("mobile.on_crib") and not s("mobile.running"))
C.ok("humidifier: off, tank seated, >= 1 m from the crib", s("humidifier.mode") == "off" and s("humidifier.tank_seated") and s("humidifier.distance_to_target_m") >= 1.0,
     f"{s('humidifier.distance_to_target_m'):.2f} m")
print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
