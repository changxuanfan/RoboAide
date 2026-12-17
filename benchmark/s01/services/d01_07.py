"""Reading light at the armchair with a separate shaded area."""
from benchmark.services.equipment import released

from .bedside_history import skin
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .comfort import Comfort

SCENE_STATE = 'armchair'


class ChairLight(Comfort):
    seconds = .5

    def ready(self, b, d):
        self.guard(not skin(b) and d['left'] > .8)
        if not d['ceiling']:
            self.guard(d.get('prior_floor', False))
            d['transferred'] = True
        if d.get('transferred'):
            self.guard(d['floor'])
        d['prior_floor'] = d['floor']
        return d['floor'] and not d['ceiling'] and not d['entry'] and .12 < d['right'] < .44 and released(b)


begin = ChairLight

OPTIONS = dict(OPTIONS, robot_pose='door')
