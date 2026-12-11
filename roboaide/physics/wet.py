"""Wet-floor friction: a contact hook (roboaide.physics.step.register_contact_hook) that lowers sliding friction on contacts with a
wet floor. For a contact touching a wettable floor geom whose point lies in a grid cell with standing film deeper than min_film:
    mu = min(mu_pair, mu_wet(surface))
(mu_pair is MuJoCo's max-of-pair value; mu_wet per surface class with sources in roboaide.behaviors.liquid_grid.SURFACES). Both sliding
coefficients (friction[0], friction[1]) are written; torsion and rolling are unchanged; solref / solimp untouched.

Why it works after mj_step1: under the discrete integrator the constraint rows (and the regularised cone's mu) are built in mj_step2
from data.contact, so a change made between step1 and step2 is used by the solver. Measured on a 1 kg box pushed at 1 m/s on a
mu 0.7 floor: slide 0.0736 m dry (theory v^2 / (2 mu g) 0.0728), 0.1281 m at mu_wet 0.40 (0.1274), 0.2127 m at 0.25 (0.2039);
writing friction[0] alone is not enough (the second tangent keeps 0.7: 0.0724 / 0.1016 m).
Pyramidal cones would need the rows rebuilt; the hook does nothing unless the model uses the elliptic cone (world.PHYSICS does).

Cost: one dict lookup per step while no floor is wet (the hook returns before touching data.contact); while wet, a vectorised pass
over the contacts. Rooms that never spill never register it.
Switch: WET_FRICTION (module) and the liquid field's wet_friction parameter."""
import weakref

import mujoco

WET_FRICTION = True
STATS = dict(steps=0, written=0)
_ENTRIES = {}               # id(data) -> (weakref(data), weakref(provider)); provider: apply_wet_friction(model, data) and .wet
_REGISTERED = [False]
_ELLIPTIC = int(mujoco.mjtCone.mjCONE_ELLIPTIC)


def hook(model, data):
    if not _ENTRIES:
        return 0
    e = _ENTRIES.get(id(data))
    if e is None:
        return 0
    if e[0]() is not data:
        _ENTRIES.pop(id(data), None)
        return 0
    p = e[1]()
    if p is None or not p.wet or not WET_FRICTION or model.opt.cone != _ELLIPTIC:
        return 0
    n = p.apply_wet_friction(model, data)
    STATS["steps"] += 1
    STATS["written"] += n
    return n


def attach(data, provider):
    """Route the wet friction of this MjData to provider (a liquid_grid.SpillGrid). Registers the hook on first use (last in order)."""
    for k in [k for k, v in _ENTRIES.items() if v[0]() is None or v[1]() is None]:
        del _ENTRIES[k]
    _ENTRIES[id(data)] = (weakref.ref(data), weakref.ref(provider))
    if not _REGISTERED[0]:
        from roboaide.physics import step
        step.register_contact_hook(hook)
        _REGISTERED[0] = True


def detach(data):
    _ENTRIES.pop(id(data), None)
