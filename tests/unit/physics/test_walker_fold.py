"""The folding walker, alone, folds and unfolds on each side with its lock pin lifted, and none of its own parts jams on the
way. The lock pin sits in a hole of the side frame, which a convex collision hull fills (the pin was 0.85 mm into its frame,
3.5 kN); the asset excludes the pin from its own frame (pack 0.3.0). The pin meets the fold through the strike pairs the room
adds (S01 specs), which this asset-only scene does not have."""
import os

import numpy as np
import pytest

from roboaide import paths

NAME = "walker_fold_lock"
TORQUE = 4.0               # N m on a fold: a hand of ~10 N on the frame
PIN_LIFT = 6.0             # N up on a lock pin: the thumb that holds it out of its slot


def _scene():
    from tests.unit.physics.test_asset_rest_contacts import rest_scene
    return rest_scene(NAME)


def _drive(m, d, taus, lift, seconds):
    import mujoco

    from roboaide.physics import step
    for _ in range(int(seconds / m.opt.timestep)):
        d.qfrc_applied[:] = 0
        for side, tau in taus.items():
            d.qfrc_applied[m.joint(f"o_{side}_fold").dofadr[0]] = tau
            d.qfrc_applied[m.joint(f"o_{side}_fold_lock").dofadr[0]] = PIN_LIFT if lift else 0.0
        step.step(m, d, 1)
    d.qfrc_applied[:] = 0
    mujoco.mj_forward(m, d)


def _folds(m, d):
    return {s: float(d.qpos[m.joint(f"o_{s}_fold").qposadr[0]]) for s in ("left", "right")}


def _fold_ends(m):
    out = {}
    for s in ("left", "right"):
        lo, hi = m.jnt_range[m.joint(f"o_{s}_fold").id]
        out[s] = lo if abs(lo) > abs(hi) else hi
    return out


@pytest.mark.skipif(not os.path.isdir(os.path.join(paths.OBJECTS, NAME)), reason="asset pack not fetched")
def test_walker_folds_both_ways():
    m, d = _scene()
    ends = _fold_ends(m)
    start = _folds(m, d)
    _drive(m, d, {s: TORQUE * np.sign(e) for s, e in ends.items()}, True, 3.0)        # pin up: folds
    folded = _folds(m, d)
    assert all(abs(folded[s]) > 0.5 * abs(ends[s]) for s in ends), (ends, folded)
    _drive(m, d, {s: -TORQUE * np.sign(e) for s, e in ends.items()}, True, 3.0)       # and back open
    back = _folds(m, d)
    assert all(abs(back[s] - start[s]) < 0.05 for s in ends), (start, back)
    worst = min([d.contact[i].dist for i in range(d.ncon) if m.geom_bodyid[d.contact[i].geom1] and m.geom_bodyid[d.contact[i].geom2]
                 and not d.contact[i].exclude] or [0.0])
    assert worst > -0.001, worst
