"""S05 every opening builds a full World (a sleep-policy rule once passed the awake, stress and settle gates, none of which builds a
World, and broke every review and episode with a setFixed FatalError).

Through the room's real entry point (benchmark.s05.adapter.build: the scene, the model, World() with the room's bindings, the backend,
and with sleep the shared speed.SLEEP_TOL + speed.passive_trees_may_sleep): the default opening with sleep off and on, then each value of
each opening option over the default (room.OPTIONS) with sleep on. For each: 0.2 s of backend steps (robot, physics, World), capture,
0.1 s, restore and check the state is back, 0.1 s, mj_setConst (the mass-change path, World._flush_inertial), 0.05 s, mj_resetData and
0.05 s again; finite throughout.
    PYTHONPATH=. .venv/bin/python tests/scenes/s05/test_world_openings.py [--lane i/n]"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s05 import adapter, room
from tests.unit.behaviors.rig import Check


def openings():
    d = room.DEFAULT_OPENING
    out = [("default, sleep off", dict(scene_state=d["posture"], time=d["time"], adult=d["adult"], sleep=False)),
           ("default, sleep on", dict(scene_state=d["posture"], time=d["time"], adult=d["adult"], sleep=True))]
    for k, vals in room.OPTIONS.items():
        for v in vals:
            if v != d.get(k):
                o = dict(scene_state=d["posture"], time=d["time"], adult=d["adult"], sleep=True)
                o["scene_state" if k == "posture" else k] = v
                out.append((f"{k}={v}", o))
    return out


def run_one(C, label, o):
    try:
        b = adapter.build(scene_state=o["scene_state"], options=dict(time=o["time"], adult=o["adult"], sleep=o["sleep"]))
    except Exception as e:
        C.ok(f"{label}: World builds", False, f"{type(e).__name__}: {e}")
        return
    model, data, w = b.model, b.data, b.sim

    def steps(sec):
        for _ in range(int(round(sec / model.opt.timestep))):
            b.step()
    try:
        steps(0.2)
        st = w.capture_state()
        q0 = data.qpos.copy()
        steps(0.1)
        w.restore_state(st)
        back = float(np.abs(data.qpos - q0).max())
        steps(0.1)
        mujoco.mj_setConst(model, data)
        steps(0.05)
        mujoco.mj_resetData(model, data)
        mujoco.mj_forward(model, data)
        steps(0.05)
        ok = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and back < 1e-9)
        C.ok(f"{label}: World builds, steps, captures and restores", ok,
             f"{len(w.behaviors)} behaviours, sleep {bool(model.opt.enableflags & int(mujoco.mjtEnableBit.mjENBL_SLEEP))}, "
             f"restore error {back:.1e}, max |qvel| {np.abs(data.qvel).max():.3f}")
    except Exception as e:
        C.ok(f"{label}: World steps and restores", False, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    lane = sys.argv[sys.argv.index("--lane") + 1] if "--lane" in sys.argv else None
    ops = openings()
    if lane:
        i, n = (int(x) for x in lane.split("/"))
        ops = ops[i::n]
    C = Check("S05 World on every opening")
    for label, o in ops:
        run_one(C, label, o)
        print(flush=True)
    C.done()
