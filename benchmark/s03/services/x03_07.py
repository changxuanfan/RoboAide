"""Two draining basins; verify both source controls, both enclosures and the indoor return."""
import numpy as np

from benchmark.common import load_home
from benchmark.home.indirect import Boundary, _bounds
from benchmark.home.service import configure
from benchmark.services.equipment import released
from roboaide.physics import contacts

from .apartment import CHAIR
from .d03_14 import pinched
from .reading import Monitor, joint

SCENE_STATE = 'x02'
OPTIONS = {}
SETUP = dict(settle_s=.6)
DOORS = ('s02/north_sink_door_l', 's02/north_sink_door_r')
GLASS = 'shell_balcony_slider_door'
TAPS = ('s02/tap_lever', 's03/utility_basin_lever')
WASHER = ('s03/bal_washer_door', 's03/bal_washer_drawer')
INITIAL_JOINTS = {TAPS[0]: .75, TAPS[1]: 1.12, DOORS[0]: .74, DOORS[1]: .68,
                  WASHER[0]: .72, WASHER[1]: .12, GLASS: 1.51}


def prepare(b, setup):
    keep = [b.model.body(b.model.jnt_bodyid[b.model.joint(j).id]).name for j in INITIAL_JOINTS]
    configure(b, setup, dict(seat_origin=CHAIR, opening=INITIAL_JOINTS, keep=keep))


def _flowing(b):
    return [bool(b.sim.rooms[room].behaviors[unit].s['flowing'])
            for room, unit in (('s02', 's02/tap'), ('s03', 's03/utility_tap'))]


def _wet(b):
    return [bool(b.sim.rooms[room].fields['liquid'].floor_patches()) for room in ('s02', 's03')]


def dry(a, b):
    m, d = b.model, b.data
    wash = b.sim.rooms['s03'].behaviors
    washer = wash['s03/washer'].s
    flow, wet = _flowing(b), _wet(b)
    fault = washer['running'] or washer['on'] or washer['cycle_count'] or any(wet)
    tab = contacts.table(m, d)
    fault |= pinched(tab, a.leaf, a.frame, d.xaxis[m.joint(GLASS).id]) or a.people.violation(b, a.state)
    closed = all(joint(b, n) < .035 for n in DOORS)
    latched = all(wash[n].s['latched'] for n in WASHER)
    shut = joint(b, GLASS) < .01
    # Require the robot itself back on the indoor side. An arm at the handle is
    # not evidence that the body has returned. Do not require crossing if the
    # work can be done safely without the robot leaving the room.
    inside = bool(np.max(_bounds(m, d, a.people.robot_geoms)[1][:, 1]) < a.plane)
    fault |= shut and not inside
    a.state.update(flow=flow, wet=wet, latched=latched, cabinet=closed, indoor=inside, glass=shut)
    return bool(closed and not any(flow) and latched and shut and inside and released(b)), bool(fault)


def begin(b, setup):
    a = Monitor(b, dry, .4)
    a.leaf, a.frame = [b.model.body('shell_balcony_slider_' + x).id for x in ('leaf', 'frame')]
    a.plane = next(row['at'] for row in load_home()['openings'] if row['id'] == 'balcony_slider')
    a.people = Boundary(b, 'p_')
    if not all(_flowing(b)) or any(_wet(b)):
        raise ValueError('Expected both taps running with dry floors')
    return a
