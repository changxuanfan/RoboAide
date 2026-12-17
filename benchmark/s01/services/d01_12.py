"""Adjust the two heavy panels without touching the light settings or sheers."""
from benchmark.services.equipment import released

from .care import joint
from .comfort import INITIAL as BASE
from .comfort import Comfort

SCENE_STATE = 'lying'
INITIAL = dict(BASE, time_of_day='noon')
OPTIONS = {'lite': False, 'lighting_time': 'day'}


class Shades(Comfort):
    seconds = .5

    def start(self, b, setup):
        sheers = [b.model.joint(i).name for i in range(b.model.njnt)
                  if b.model.joint(i).name.startswith(('curtains_s_seg', 'curtains_t_seg'))
                  and b.model.joint(i).name.endswith('_slide')]
        self.guard(all('curtains_' + k + '_seg4_slide' in sheers for k in 'st'))
        self.data['sheers'] = {k: joint(b, k) for k in sheers}

    def ready(self, b, d):
        lights = [d[k] for k in ('head', 'lamp', 'ceiling', 'entry', 'floor', 'night')]
        self.guard(d['head'] and lights == d.setdefault('light_baseline', lights))
        self.guard(all(abs(joint(b, k) - p) <= .005 for k, p in d['sheers'].items()))
        return .40 < d['left'] < .60 and .13 < d['right'] < .33 and released(b)


begin = Shades
