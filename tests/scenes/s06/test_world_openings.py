"""S06 every opening builds a full World (a guard: a sleep-policy rule passed the awake, stress and settle
gates, none of which builds a World, and broke every review and episode: World() -> _flush_inertial -> setFixed FatalError).

For the default opening, each value of each opening option over the default (people placed for the baby / carer values) and each
task set-up: build the room, apply the device states, the bindings, World() (its set-up mass changes), 0.2 s of steps, capture, 0.1 s,
restore and check the state is back, 0.1 s, mj_setConst (the mass-change path), mj_resetData and steps again; finite throughout.
    python tests/scenes/s06/test_world_openings.py [--lane i/n]"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06 import adapter, bindings, room, setups
from roboaide.behaviors import World
from roboaide.physics.step import step_capped
from tests.unit.behaviors.rig import Check


def openings():
    out = [("default", {}, False, None)]
    for k, vals in room.OPTIONS.items():
        for v in vals:
            if v != room.DEFAULT_OPENING.get(k):
                out.append((f"{k}={v}", {k: v}, k in ("baby", "mother"), None))
    out.append(("people (default infant + carer)", {}, True, None))
    for name, s in setups.SETUPS.items():
        out.append((f"task {name}", dict(s.get("opening", {})), True, name))
    return out


def run_one(C, label, op, people, task):
    kw = dict(op)
    if task:
        s = setups.SETUPS[task]
        kw.update(extra_rows=s.get("rows", ()), states=s.get("states"))
    try:
        model, data, scene = adapter.build_room(people=people, **kw)
        room.apply_device_states(model, data, scene)
        specs, frames = bindings.make(model, data, scene)
        w = World(model, data, specs, frames=frames)
    except ValueError as e:
        if "no published household opening" in str(e):          # a posture not published yet: the opening is not offered
            print(f"SKIP  {label}: {e}")
            return
        C.ok(f"{label}: World builds", False, f"{type(e).__name__}: {e}")
        return
    except Exception as e:
        C.ok(f"{label}: World builds", False, f"{type(e).__name__}: {e}")
        return
    adv = scene.get("advance") or (lambda: step_capped(model, data))

    def steps(sec):
        for _ in range(int(round(sec / model.opt.timestep))):
            adv()
            w.step()
    try:
        steps(0.2)
        st = w.capture_state()
        q0 = data.qpos.copy()
        steps(0.1)
        w.restore_state(st)
        back = float(np.abs(data.qpos - q0).max())
        steps(0.1)
        mujoco.mj_setConst(model, data)                        # the mass-change path (World._flush_inertial, e.g. the dispenser tank)
        steps(0.05)
        mujoco.mj_resetData(model, data)                       # a full reset, then steps again
        mujoco.mj_forward(model, data)
        steps(0.05)
        ok = bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all() and back < 1e-9)    # |qvel| reported only (layout poses fall)
        C.ok(f"{label}: World builds, steps, captures and restores", ok,
             f"{len(w.behaviors)} behaviours, restore error {back:.1e}, max |qvel| {np.abs(data.qvel).max():.3f}")
    except Exception as e:
        C.ok(f"{label}: World steps and restores", False, f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    lane = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--lane=")), None)
    if "--lane" in sys.argv:
        lane = sys.argv[sys.argv.index("--lane") + 1]
    ops = openings()
    if lane:
        i, n = (int(x) for x in lane.split("/"))
        ops = ops[i::n]
    C = Check("S06 World on every opening")
    for label, op, people, task in ops:
        run_one(C, label, op, people, task)
        print(flush=True)
    C.done()
