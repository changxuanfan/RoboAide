"""S03 every opening builds a full World and runs (a guard against S06's setFixed FatalError: a sleep-policy rule passed
the awake, stress and settle gates, none of which builds a World, and broke every review and episode).

Units (one per opening): every scene state x dry / wet, every people snapshot of room_state (empty|dry), and one lineup robot. Each is
built the way play builds it (adapter.build, sleep on with the shared SLEEP_TOL and passive-tree rule), then: 0.2 s of steps, capture,
0.1 s, restore and check the state is back, 0.1 s, mj_setConst (the mass-change path, World._flush_inertial), 0.05 s, mj_resetData,
mj_forward and 0.05 s again; finite throughout.
    python tests/scenes/s03/test_world_openings.py [--lane i/n | --unit k]"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s03 import adapter, room
from tests.unit.behaviors.rig import Check

PEOPLE = ("child/stand_hook_rx@child_front_door", "old_person/wc_grip_rx@wc_foyer", "old_person/wc_forward_rx@wc_reading",
          "old_person/wc_coffee_rx@wc_coffee_east", "mother/sit_sofa_thighs@sofa_seat_0", "child/stand_rx@child_balcony",
          "old_person/wc_armrests@wc_balcony_door", "old_person/wc_lap_up@wc_coffee_east", "old_person/sofa@sofa_seat_0")


def units():
    out = [(f"{s}|{'wet' if r else 'dry'}", s, dict(raining=r, sleep=True)) for s in room.OPTIONS["state"] for r in room.OPTIONS["raining"]]
    out += [(f"empty|dry {p}", "empty", dict(resident=p, sleep=True)) for p in PEOPLE]
    out.append((f"empty|dry robot {adapter.LINEUP_ROBOTS[0]}", "empty", dict(robot=adapter.LINEUP_ROBOTS[0])))
    return out


def run_one(C, label, state, opts):
    try:
        b = adapter.build(state, options=dict(opts, images="mujoco"))
    except Exception as e:
        C.ok(f"{label}: World builds", False, f"{type(e).__name__}: {e}")
        return
    m, d, w = b.model, b.data, b.sim

    def steps(sec):
        for _ in range(int(round(sec / m.opt.timestep))):
            b.step()
    try:
        steps(0.2)
        st = w.capture_state()
        q0 = d.qpos.copy()
        steps(0.1)
        w.restore_state(st)
        back = float(np.abs(d.qpos - q0).max())
        steps(0.1)
        mujoco.mj_setConst(m, d)
        steps(0.05)
        mujoco.mj_resetData(m, d)
        mujoco.mj_forward(m, d)
        steps(0.05)
        ok = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and back < 1e-9)
        C.ok(f"{label}: World builds, steps, captures, restores, setConst, resets", ok,
             f"{len(w.behaviors)} behaviours, sleep {bool(m.opt.enableflags & mujoco.mjtEnableBit.mjENBL_SLEEP)}, restore error {back:.1e}, "
             f"max |qvel| {np.abs(d.qvel).max():.3f}")
    except Exception as e:
        C.ok(f"{label}: World steps and restores", False, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    us = units()
    if "--list" in sys.argv:
        print(len(us))
        sys.exit(0)
    if "--unit" in sys.argv:
        us = [us[int(sys.argv[sys.argv.index("--unit") + 1])]]
    elif "--lane" in sys.argv:
        i, n = (int(x) for x in sys.argv[sys.argv.index("--lane") + 1].split("/"))
        us = us[i::n]
    C = Check("S03 World on every opening")
    for label, state, opts in us:
        run_one(C, label, state, opts)
        print(flush=True)
    C.done()
