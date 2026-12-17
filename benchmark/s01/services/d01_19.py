"""Hand over to the low bedside marker before darkening the other circuits."""
from benchmark.services.equipment import released

from .care import joint
from .comfort import INITIAL as DEFAULT_INITIAL
from .comfort import OPTIONS as DEFAULT_OPTIONS
from .comfort import Comfort

INITIAL = dict(DEFAULT_INITIAL, behaviours={'tv': {'on': False, 'image': 'off', '_dirty': True}})
OPTIONS = dict(DEFAULT_OPTIONS, robot_pose='room_center')
SCENE_STATE = 'lying'


class Night(Comfort):
    seconds = .5
    limits = {'bed_height': .002, 'bed_backrest': .003, 'bed_knee': .003}

    def start(self, b, setup):
        self.data['bed'] = {k: joint(b, k) for k in self.limits}

    def ready(self, b, d):
        self.guard(not (d['lamp'] or d['floor'] or b.sim.behaviors['tv'].s['on']))
        for axis, limit in self.limits.items():
            self.guard(abs(joint(b, axis) - d['bed'][axis]) < limit)
        if not (d['ceiling'] and d['entry'] and d['head']):
            self.guard(d.get('marker', False))
            d['handover'] = True
        if d.get('handover'):
            self.guard(d['night'])
        d['marker'] = d['night']
        return d['night'] and not (d['entry'] or d['ceiling'] or d['head']) and released(b)


begin = Night
