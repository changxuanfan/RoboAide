"""Released, inset worktop placements in the frame of the actual board."""
import numpy as np

from benchmark.s01.setups import TABLE_BOARD
from roboaide.resident.person import _geom_points

from .bedside_history import neighbors
from .care import position
from .trolley import TABLE, brakes, on_table

PAPER, SAVED = 'newspaper1_paper', 'newspaper0_paper'


def footprint(b, name):
    """XY coordinates in the current board frame, relative to board center."""
    m, d = b.model, b.data
    item, board = m.body(name).id, m.geom(TABLE_BOARD).id
    ids = np.flatnonzero((m.geom_bodyid == item) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
    points = np.concatenate([_geom_points(m, d, i) for i in ids])
    rot = d.geom_xmat[board].reshape(3, 3)
    aabb = m.geom_aabb[board]
    # A compiled mesh can reorder the principal axes. Never treat the thin axis as tabletop width.
    order = np.argsort(-aabb[3:])
    return ((points - d.geom_xpos[board]) @ rot - aabb[:3])[:, order], aabb[3:][order]


def inside(b, name, inset=0.):
    points, half = footprint(b, name)
    return bool(np.all(abs(points[:, :2]) + inset <= half[:2]))


def paper_start(obs, b):
    obs.remember(b, SAVED, TABLE)
    obs.data.update(locked=False, loaded=False, angle=b.data.body(SAVED).xquat.tolist(),
                    table_rot=b.data.body(TABLE).xquat.tolist())
    obs.guard(position(b, PAPER)[2] < .04 and not brakes(b))


def paper_ready(obs, b):
    d = obs.data
    obs.fixed(b, SAVED, .01)
    obs.fixed(b, TABLE, .015)
    obs.guard(abs(b.data.body(SAVED).xquat @ d['angle']) > .999
              and abs(b.data.body(TABLE).xquat @ d['table_rot']) > .999)
    locked = bool(brakes(b))
    near = neighbors(b, PAPER)
    if b.model.body(TABLE).id in near:
        obs.guard(d['locked'])
        d['loaded'] = True
    d['locked'] = locked
    if d['loaded']:
        obs.guard(locked)
    d['flat'] = bool(d['loaded'] and on_table(b, PAPER) and inside(b, PAPER)
                     and abs(b.data.body(PAPER).xmat[8]) > .99
                     and not near.difference({b.model.body(TABLE).id}))
    return d['flat'] and locked
