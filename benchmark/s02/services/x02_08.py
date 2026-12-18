from benchmark.home.service import configure
from roboaide.behaviors.devices import PressFitPlug

from .visits import LIDS, TALL, visit

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
_dining = visit(8)


def plug(b, lid):
    fit = b.model.equality(lid + '_fit').id
    tin = TALL[LIDS.index(lid)]
    unit = b.sim.rooms[lid.split('/')[0]].behaviors[lid]
    if (not isinstance(unit, PressFitPlug) or b.model.eq_obj1id[fit] != b.model.body(tin).id
            or b.model.eq_obj2id[fit] != b.model.body(lid).id):
        raise ValueError('Unmatched tin and removable cover')
    return fit, unit


def prepare(b, setup):
    if b.t:
        raise ValueError('An uncovered tin is an opening, not a reset action')
    _dining(b, setup)
    # This opening needs two loose, supported lids. Only initialize the two
    # corresponding physical catches, before settling. No fit geometry, forces,
    # trigger thresholds or model properties are changed. The cart is untouched.
    staged = {}
    for lid, y in zip(LIDS, (5.961, 6.132), strict=True):
        fit, unit = plug(b, lid)
        if unit.s['detach_count'] or unit.s['attach_count']:
            raise ValueError('Expected an unused fit at setup')
        b.data.eq_active[fit] = False
        unit.s.update(attached=False, seated=False)
        staged[lid] = [-1.824, y, .779, 1., 0., 0., 0.]
    configure(b, setup, {'stage': staged})
