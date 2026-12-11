"""Cap proxies stay where the build parks them.

A ThreadedCap (roboaide/behaviors/devices.py) has a free stand-in twin of its cap, collision and display off while the cap is screwed
on, and writes free_qpos=parked on every engaged step. If `parked` were read at the behaviour's setup (the twin's layout pose),
then after the home build parks the twin at its jointed cap's pose (benchmark/home/behaviors.py park_twin_caps), on the first physics
step every twin would jump back to its layout pose with zero velocity (S02 sesame-oil twin 115 mm, soy / condiment 7 mm, S04 shower
head 5.8 mm, shelf cap 4.6 mm, ...): moves the awake gate cannot see (no velocity, asleep long before 3 s) but the home settle records.
Checks (home build with S02 + S04, behaviours primed): every parked twin's free joint at build == after 1 and 200 steps (bit for bit
in position, < 1e-9 m) and == its behaviour's parked pose; at least the 8 twins of the probe list (PROBE) are parked; the twins stay
non-colliding and invisible.
Run: PYTHONPATH=. .venv/bin/python tests/scenes/home/test_cap_proxy.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import mujoco
import numpy as np

from tests.helpers import Check

PROBE = ("sesame_oil_bottle_cap_cap", "soy_bottle_cap_free", "condiment_0_cap_free", "thermos_green_cap_free", "fermented_tofu_jar_cap_cap",
         "hawthorn_jam_jar_cap_cap", "f_mc_shelf2_e_6_cap_free", "shower_head_twin_head")


def main():
    c = Check("cap_proxy")
    from benchmark.home import behaviors as BH
    from benchmark.home import build as HB
    H = HB.build(people=None, behaviours=True, rooms=("s02", "s04"))
    m, d, w = H["model"], H["data"], H["worlds"]
    parked = ((H["meta"].get("behaviours") or {}).get("home") or {}).get("parked_twin_caps", [])
    c.ok("the probe list's twins are parked", all(any(p.endswith(n) for p in parked) for n in PROBE), sorted(parked))
    beh = {}
    for world in w.values():
        for b, *_ in world._order:
            if type(b).__name__ == "ThreadedCap":
                beh[b._bind.get("free_collide") or b._bind.get("free")] = b
    rows = []
    for name in parked:
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        j = m.body_jntadr[bid]
        a = m.jnt_qposadr[j]
        rows.append((name, a, d.qpos[a:a + 7].copy(), bid))
    mujoco.mj_forward(m, d)
    if not rows:
        c.done()
        return
    worst = {1: 0.0, 200: 0.0}
    for k in range(1, 201):
        mujoco.mj_step(m, d)
        BH.step(w)
        if k in worst:
            worst[k] = max(float(np.max(np.abs(d.qpos[a:a + 3] - q0[:3]))) for _, a, q0, _ in rows)
    c.ok("every parked twin at build == after 1 step (position, m)", worst[1] < 1e-9, worst[1])
    c.ok("every parked twin at build == after 200 steps (position, m)", worst[200] < 1e-9, worst[200])
    bad = [n for n, a, q0, _ in rows if n in beh and float(np.max(np.abs(np.asarray(beh[n].parked) - q0))) > 1e-12]
    c.ok("every twin's behaviour parks it where the build put it (ThreadedCap.parked)", not bad, bad)
    gs = [g for _, _, _, bid in rows for g in range(m.ngeom) if m.geom_bodyid[g] == bid]
    c.ok("the twins stay non-colliding and invisible", gs and not any(m.geom_contype[gs]) and not any(m.geom_conaffinity[gs])
         and not np.any(m.geom_rgba[gs, 3]), len(gs))
    c.done()


if __name__ == "__main__":
    main()
