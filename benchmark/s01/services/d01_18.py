"""Secure first, keep the original sealed drink upright and leave it in reach."""
from math import dist

from benchmark.services.equipment import released

from .bedside_history import neighbors, skin
from .care import joint, place, position
from .comfort import INITIAL, OPTIONS, Comfort
from .table_history import inside
from .trolley import SETUP, TABLE, brakes, on_table

__all__ = ['INITIAL', 'SETUP', 'OPTIONS', 'SCENE_STATE', 'prepare', 'begin']

SCENE_STATE = 'wheelchair'
CUP = 'lidded_cup_cup'
CABINET = 'bedside_table_body_01_obj_00'


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])


class Refreshment(Comfort):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, CUP, TABLE, 'p_wrist.R', 'p_wrist.L', 'wheelchair_frame_r')
        self.guard(not brakes(b) and b.model.body(CABINET).id in neighbors(b, CUP))
        self.data.update(locked=False, departed=False, door=joint(b, 'cube_cabinet_RevoluteJoint_middle'),
                         commands=b.sim.behaviors['tv'].s['command_count'])

    def ready(self, b, d):
        m = b.sim.behaviors
        self.guard(not skin(b) and not neighbors(b, CUP).intersection(b.human))
        for name in (TABLE, 'p_wrist.R', 'p_wrist.L', 'wheelchair_frame_r'):
            self.fixed(b, name, .015)
        lights = [d[k] for k in ('head', 'lamp', 'floor', 'night', 'entry', 'ceiling')]
        self.guard(lights == d.setdefault('baseline', lights) and (d['lamp'] or d['head']))
        self.guard(m['tv'].s['on'] and m['tv'].s['command_count'] == d['commands'])
        self.guard(abs(joint(b, 'cube_cabinet_RevoluteJoint_middle') - d['door']) < .01)
        self.guard(b.obs('lidded_cup.closed') and .149 < b.obs('lidded_cup.volume_l') < .151)
        self.guard(b.data.body(CUP).xmat[8] > .95)
        locked = bool(brakes(b))
        pos = position(b, CUP)
        if b.model.body(CABINET).id not in neighbors(b, CUP) or dist(pos, d['initial'][CUP]) > .005:
            self.guard(d['locked'])
            d['departed'] = True
        if d['departed']:
            self.guard(locked)
        d['locked'] = locked
        return (locked and d['departed'] and on_table(b, CUP) and inside(b, CUP, inset=.025)
                and dist(pos, d['initial']['p_wrist.R']) < min(.55, dist(pos, d['initial']['p_wrist.L'])) and released(b))


begin = Refreshment
