"""S01 forehead-temperature-fever: the beanie is worn over his forehead and stays there (pack 0.3.0 beanie collision).

The generated beanie's look is a solid with a 6 cm cavity, and its collision followed it: on his head the hat was raised 24 mm onto
the crown, slid 60 mm back (he is reclined 30 deg, friction 0.5) before the episode began, left the forehead bare, and hat_on_head,
which measured the back rim, was false from the start - the task's 'push the brim up, leave the hat on' was done and failed at once.
The collision is now a 10 mm shell under the look's outer surface (the stretched knit). Checks: at the start and after 3 s the hat
is on his head, it has not moved in his head frame (< 3 mm), and the thermometer's cover ray from the forehead hits it; with the
brim pushed up (the hat turned back 10 and 12 deg about his crown) and 1 s to settle, the forehead is bare and the hat is still on;
pushed back 30 deg it comes off (it does from about 21 deg; the checked angles keep a margin of 9 deg to that edge, a single 15 deg
push sat on it); pulled 40 mm down over his eyes it is not on; lifted 0.3 m off it is not on.
    python tests/scenes/s01/test_worn_hat.py"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
from roboaide.harness.records import EpisodeRecords
from roboaide.harness.runner import build_episode, realize

PUSH_DEG = (10, 12)        # brim pushes inside the window where the forehead is bare and the hat stays on
OFF_DEG = 30               # past the window: the hat comes off
from roboaide.harness.task import Task
from tests.unit.behaviors.rig import Check

TASK = "benchmark/s01/tasks/forehead-temperature-fever"


def main():
    C = Check("S01 worn beanie")
    os.chdir(ROOT)
    task = Task(TASK)
    man = dict(task=dict(dir=TASK, hashes=dict(task=task.hashes()["task"])), randomization=realize(task, 0),
               scene=dict(options=task.meta.get("scene_options", {})), config=dict(overrides={}))
    ep = build_episode(None, man, log=EpisodeRecords(None))
    ep.begin()
    b = ep.b
    m, d = b.model, b.data
    port = b.resident
    hat = m.body("beanie_body").id
    head = m.body(port.R.prefix + "head").id
    qa = m.jnt_qposadr[m.body_jntadr[hat]]
    va = m.jnt_dofadr[m.body_jntadr[hat]]
    meshes = [g for g in range(m.ngeom) if m.geom_bodyid[g] == hat and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
              and (m.geom_contype[g] or m.geom_conaffinity[g])]
    site = m.site("p_forehead").id

    def cover():                                         # the thermometer's 'covers' input: ray from the forehead along its normal
        hits = [h for h in (mujoco.mj_rayMesh(m, d, g, d.site_xpos[site], d.site_xmat[site].reshape(3, 3)[:, 2]) for g in meshes) if h >= 0]
        return min(hits) if hits else -1.0

    def run(sec):
        for _ in range(int(round(sec / b.dt))):
            b.step()

    def shift(dz):                                       # move the hat along his head axis, at rest
        d.qpos[qa:qa + 3] += d.xmat[head].reshape(3, 3)[:, 2] * dz
        d.qvel[va:va + 6] = 0
        mujoco.mj_forward(m, d)

    def local():                                         # the hat's position in his head frame (he breathes)
        return (d.xpos[hat] - d.xpos[head]) @ d.xmat[head].reshape(3, 3)

    def tip_back(deg):                                   # push the brim up: turn the hat back about his head's left-right axis through its crown
        Rh = d.xmat[head].reshape(3, 3)
        top = d.xpos[head] + Rh[:, 2] * 0.17
        a = np.radians(deg) * np.sign(port.human.forehead_local()[1])      # forehead at -y: a negative turn about +x lifts the front
        rot = np.zeros(4); mujoco.mju_axisAngle2Quat(rot, Rh[:, 0], a)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, rot); R = R.reshape(3, 3)
        d.qpos[qa:qa + 3] = top + R @ (d.qpos[qa:qa + 3] - top)
        qn = np.zeros(4); mujoco.mju_mulQuat(qn, rot, d.qpos[qa + 3:qa + 7].copy()); d.qpos[qa + 3:qa + 7] = qn
        d.qvel[va:va + 6] = 0
        mujoco.mj_forward(m, d)

    p0 = local()
    C.ok("on his head at the start", port.hat_on_head())
    C.ok("it covers his forehead at the start", 0 <= cover() <= 0.05, f"{cover() * 1000:.1f} mm")
    run(3.0)
    moved = float(np.linalg.norm(local() - p0))
    C.ok("it stays put (3 s)", moved < 0.003, f"{moved * 1000:.1f} mm")
    C.ok("still on and covering after 3 s", port.hat_on_head() and 0 <= cover() <= 0.05)
    q = d.qpos[qa:qa + 7].copy()
    for deg in PUSH_DEG:                                 # well inside the window (bare from under 10 deg, off from about 21 deg)
        d.qpos[qa:qa + 7] = q
        tip_back(deg)
        run(1.0)
        C.ok(f"brim pushed up (turned back {deg} deg), 1 s later: forehead bare", not (0 <= cover() <= 0.05), f"{cover():.3f}")
        C.ok(f"brim pushed up {deg} deg, 1 s later: still on his head", port.hat_on_head())
    d.qpos[qa:qa + 7] = q
    tip_back(OFF_DEG)
    run(1.0)
    C.ok(f"pushed back {OFF_DEG} deg: it comes off", not port.hat_on_head())
    d.qpos[qa:qa + 7] = q
    shift(-0.04)
    C.ok("pulled 40 mm down over his eyes: not on", not port.hat_on_head())
    d.qpos[qa:qa + 7] = q
    shift(0.3)
    C.ok("lifted 0.3 m off: not on", not port.hat_on_head())
    C.done()


if __name__ == "__main__":
    main()
