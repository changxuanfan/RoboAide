"""S01: every opening builds a full World and survives steps, a capture / restore, a mass-change path and a reset (as an
S06 setFixed FatalError showed, a change can pass the awake, stress and settle gates, none of which builds a World, and still break
every episode).

Openings: each task's opening as an episode builds it (adapter.build_opening: the backend with its World), and the room alone in each
of the five states, full and lite, plus the walker-folded and worn-cannula options (room + bindings + World). For each: 0.2 s of steps,
capture, 0.1 s, restore and check the state came back, 0.1 s, mj_setConst (the mass-change path), then the episode reset (the
World restored to the opening as built, as a new episode starts; mj_resetData would put the room at its unsettled layout pose) and
0.1 s again; every qpos / qvel finite throughout. One process per opening (a pool; -j N, default the CPUs this job may use).
    PYTHONPATH=. python tests/scenes/s01/test_world_openings.py [-j N]"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
os.environ.setdefault("MUJOCO_GL", "egl")


def openings():
    from benchmark.s01 import room as s01
    out = [("task", t) for t in sorted(os.listdir(os.path.join(ROOT, "benchmark", "s01", "tasks")))]
    for st in s01.OPTIONS["state"]:
        for lite in (False, True):
            out.append(("room", dict(state=st, lite=lite)))
    out.append(("room", dict(state="edge", lite=False, walker_folded=True)))
    out.append(("room", dict(state="semi", lite=False, worn_cannula=True)))
    return out


def one(unit):
    import mujoco
    import numpy as np
    kind, arg = unit
    label = f"task {arg}" if kind == "task" else "room " + ", ".join(f"{k}={v}" for k, v in arg.items())
    t0 = time.time()
    try:
        from benchmark.s01 import adapter
        if kind == "task":
            b, _, _ = adapter.build_opening(arg)
            m, d, w = b.model, b.data, b.sim

            def adv():
                b.step()
        else:
            from benchmark.s01 import bindings as s01_bindings
            from benchmark.s01 import room as s01
            from roboaide.behaviors import World
            kw = dict(arg)
            m, d, res, scene = adapter.room_with_resident(kw.pop("state"), **kw)
            B, FR, FL, _ = s01_bindings.make(m, d)
            w = World(m, d, B, frames=FR, fields=FL)

            def adv():
                mujoco.mj_step(m, d)
                s01.hold(m, d)
                w.step()
    except Exception as e:
        return label, False, f"World build: {type(e).__name__}: {str(e)[:200]}", time.time() - t0

    def run(sec):
        for _ in range(int(round(sec / m.opt.timestep))):
            adv()
        return bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
    try:
        st0 = w.capture_state()                                  # the opening as built: the episode reset goes back here
        ok = run(0.2)
        st = w.capture_state()
        q0 = d.qpos.copy()
        ok &= run(0.1)
        w.restore_state(st)
        mujoco.mj_forward(m, d)
        back = float(np.abs(d.qpos - q0).max())
        ok &= run(0.1)
        mujoco.mj_setConst(m, d)
        ok &= run(0.05)
        w.restore_state(st0)
        mujoco.mj_forward(m, d)
        ok &= run(0.1)
        good = ok and back < 1e-9
        return label, good, f"finite {ok}, restore max |dq| {back:.2e}", time.time() - t0
    except Exception as e:
        return label, False, f"{type(e).__name__}: {str(e)[:200]}", time.time() - t0


def main():
    j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else len(os.sched_getaffinity(0))
    units = openings()
    t0 = time.time()
    with ProcessPoolExecutor(max(1, min(j, len(units)))) as ex:
        res = list(ex.map(one, units))
    fails = 0
    for label, good, what, sec in res:
        print(f"{'PASS' if good else 'FAIL'}  {label}: World builds, steps, capture/restore, setConst, episode reset  [{what}; {sec:.0f} s]")
        fails += not good
    print(f"== {len(res)} openings, {fails} failed, {time.time() - t0:.0f} s wall with -j {min(j, len(units))}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
