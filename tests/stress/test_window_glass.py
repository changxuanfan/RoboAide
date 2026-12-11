"""Closed windows and glass doors hold objects.

Every window / glass-door asset in the pack (tests/stress/data/window_panes.json: the c_*_glass boxes of their looks) is built alone,
closed, and 18 rays are cast through each pane (centre and 8 points at 60 % of the half-size, from both faces). Each must hit a
colliding geom of the asset before passing the pane. Rays see colliding geoms only (room.ray_colliding).
    PYTHONPATH=. .venv/bin/python tests/stress/test_window_glass.py      (PASS / FAIL lines, exit 1 on a failure; needs the pack)
"""
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import mujoco
import numpy as np

from tests.stress.room import ray_colliding

PANES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "window_panes.json")))["panes"]


def pane_rays(m, d, lo, hi):
    """[(start, direction, hit geom or -1)] for 9 points x 2 faces of the pane box lo..hi (its thinnest axis is the normal)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    ax = int(np.argmin(h))
    u, v = [i for i in range(3) if i != ax]
    out = []
    for fu in (0, -0.6, 0.6):
        for fv in (0, -0.6, 0.6):
            p = c.copy()
            p[u] += fu * h[u]
            p[v] += fv * h[v]
            for sgn in (1, -1):
                start = p.copy()
                start[ax] += sgn * 0.4
                vec = np.zeros(3)
                vec[ax] = -sgn
                dist, g = ray_colliding(m, d, start, vec)       # colliding geoms only (the glass look is no wall)
                out.append((start, vec, g if 0 <= dist <= 0.4 + h[ax] + 0.005 else -1))
    return out


def _asset_model(name):
    from roboaide.physics.asset import Asset
    a = Asset(name)
    m = mujoco.MjModel.from_xml_string(f'<mujoco><compiler angle="degree"/><asset>{a.asset_xml}</asset>'
                                       f'<worldbody>{a.body_xml(fixed=True)}</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def _check(name):
    m, d = _asset_model(name)
    bad = []
    for p in PANES[name]:
        miss = [r for r in pane_rays(m, d, *p["box"]) if r[2] < 0]
        if miss:
            bad.append(f'{p["look"]}: {len(miss)}/18 rays pass')
    assert not bad, f"{name}: " + "; ".join(bad)


def test_pane_rays_on_a_synthetic_sash():
    m = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="sash"><geom type="box" size="0.4 0.01 0.5"/></body>'
                                       '</worldbody></mujoco>')
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert all(r[2] >= 0 for r in pane_rays(m, d, [-0.3, -0.01, -0.4], [0.3, 0.01, 0.4]))
    m2 = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="frame_only"><geom type="box" pos="0.45 0 0" size="0.05 0.01 0.5"/>'
                                        '</body></worldbody></mujoco>')
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    assert all(r[2] < 0 for r in pane_rays(m2, d2, [-0.3, -0.01, -0.4], [0.3, 0.01, 0.4]))      # an empty sash opening is caught
    m3 = mujoco.MjModel.from_xml_string('<mujoco><worldbody><body name="look_glass"><geom type="box" size="0.4 0.01 0.5" contype="0" '
                                        'conaffinity="0"/></body></worldbody></mujoco>')
    d3 = mujoco.MjData(m3)
    mujoco.mj_forward(m3, d3)
    assert all(r[2] < 0 for r in pane_rays(m3, d3, [-0.3, -0.01, -0.4], [0.3, 0.01, 0.4]))      # glass that is look only is caught


for _n in PANES:
    globals()[f"test_closed_{_n}_holds"] = (lambda n=_n: _check(n))


if __name__ == "__main__":
    bad = 0
    for name, f in sorted(globals().items()):
        if not (name.startswith("test_") and callable(f)):
            continue
        try:
            f()
            print(f"PASS {name}")
        except Exception as e:
            bad += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}"[:400])
    print("== all passed" if not bad else f"== {bad} failed")
    sys.exit(1 if bad else 0)
