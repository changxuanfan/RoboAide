"""Wet-floor friction: a contact hook (robocare.physics.step.register_contact_hook) that lowers sliding friction on contacts with a
wet floor. For a contact touching a wettable floor geom whose point lies in a grid cell with standing film deeper than min_film:
    mu = min(mu_pair, mu_wet(surface))
(mu_pair is MuJoCo's max-of-pair value; mu_wet per surface class with sources in robocare.behaviors.liquid_grid.SURFACES). Both sliding
coefficients (friction[0], friction[1]) are written; torsion and rolling are unchanged; solref / solimp untouched.

Why it works after mj_step1: under the discrete integrator the constraint rows (and the regularised cone's mu) are built in mj_step2
from data.contact, so a change made between step1 and step2 is used by the solver. Measured on a 1 kg box pushed at 1 m/s on a
mu 0.7 floor: slide 0.0736 m dry (theory v^2 / (2 mu g) 0.0728), 0.1281 m at mu_wet 0.40 (0.1274), 0.2127 m at 0.25 (0.2039);
writing friction[0] alone is not enough (the second tangent keeps 0.7: 0.0724 / 0.1016 m).
Pyramidal cones would need the rows rebuilt; the hook does nothing unless the model uses the elliptic cone (world.PHYSICS does).

Each MjData may have several room-local grids. Empty and dry registrations do not inspect contacts.
Neither a grid nor its MjData is kept alive here.
Switch: WET_FRICTION (module) and the liquid field's wet_friction parameter."""

import weakref

import mujoco
import numpy as np

WET_FRICTION = True
STATS = dict(steps=0, written=0)
_ENTRIES = weakref.WeakKeyDictionary()  # MjData -> WeakSet of independent room grids
_REGISTERED = [False]
_ELLIPTIC = int(mujoco.mjtCone.mjCONE_ELLIPTIC)


def hook(model, data):
    if not _ENTRIES or not WET_FRICTION or model.opt.cone != _ELLIPTIC:
        return 0
    providers = _ENTRIES.get(data)
    if not providers:
        return 0
    grids = [p for p in providers if p.wet]
    if not grids:
        return 0
    # Apply overlapping films once per contact, independent of registration or restore order.
    if len(grids) == 1:
        n = grids[0].apply_wet_friction(model, data)
    else:
        n = grids[0].apply_wet_friction(model, data, grids[1:])
    STATS["steps"] += 1
    STATS["written"] += n
    return n


def attach(data, provider):
    """Register one SpillGrid, idempotently. Room and patch names are not unique across worlds."""
    _ENTRIES.setdefault(data, weakref.WeakSet()).add(provider)
    if not _REGISTERED[0]:
        from robocare.physics import step

        step.register_contact_hook(hook)
        _REGISTERED[0] = True


def detach(data, provider=None):
    """Forget just this grid, or all grids when disposing of the entire data instance."""
    grids = _ENTRIES.get(data)
    if grids is not None:
        if provider is not None:
            grids.discard(provider)
        if provider is None or not grids:
            del _ENTRIES[data]


def film_changed(grid, old_mu):
    """A newly lubricated contact may no longer support a static load."""
    from . import contacts, speed

    m, d = grid.model, grid.data
    if (
        not WET_FRICTION
        or m.opt.cone != _ELLIPTIC
        or grid not in _ENTRIES.get(d, ())
        or not speed.sleep_enabled(m)
        or d.ntree_awake == m.ntree
    ):
        return
    reduced = np.isfinite(grid.mu)
    if old_mu is not None and old_mu.shape == grid.mu.shape:
        reduced &= ~np.isfinite(old_mu) | (grid.mu < old_mu)
    if not reduced.any():
        return
    table = contacts.table(m, d)
    if not table.n:
        return
    from robocare import acceleration
    from robocare.behaviors.liquid_grid import SpillGrid

    native = acceleration.current()
    if (
        native is not None
        and type(grid) is SpillGrid
        and "mu_wet_at" not in vars(grid)
        and table.geom.dtype == np.dtype("long")
    ):
        hit = native.wet_loads(
            table.geom,
            table.pos,
            table.active.view(np.uint8),
            grid.gmask.view(np.uint8),
            grid.z,
            grid.mu,
            reduced.view(np.uint8),
            grid.x0,
            grid.y0,
            grid.dx,
        )
        if not hit:
            return
    else:
        floor = (table.geom >= 0) & grid.gmask[np.maximum(table.geom, 0)]
        rows = np.flatnonzero(floor.any(axis=1) & table.active)
        if not len(rows):
            return
        p = table.pos[rows]
        i = np.floor((p[:, 0] - grid.x0) / grid.dx).astype(int)
        j = np.floor((p[:, 1] - grid.y0) / grid.dx).astype(int)
        k = np.flatnonzero(np.isfinite(grid.mu_wet_at(p)))
        hit = rows[k[reduced[j[k], i[k]]]]
    trees = {int(t) for t in table.tree[hit].flat if t >= 0 and d.tree_asleep[t] >= 0}
    if trees:
        speed.wake_islands(m, d, trees)
