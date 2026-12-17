"""Adjust only the supported reading sections, preserving light throughout."""
from benchmark.s01.bed_service import BUTTONS
from benchmark.services.equipment import released

from .bedside_history import skin
from .care import joint, position
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .comfort import Comfort

SCENE_STATE = 'lying'


class Reading(Comfort):
    seconds = 1.

    def start(self, b, setup):
        self.remember(b, 'p_head', 'p_foot.L', 'p_foot.R')
        dev = b.sim.behaviors
        self.data.update(targets=dict(dev['bed_control'].s['targets']), calls=dev['call'].s['call_count'],
                         angles=[joint(b, x) for x in ('bed_backrest', 'bed_knee', 'bed_height')])

    def ready(self, b, d):
        dev = b.sim.behaviors
        self.guard(not skin(b) and not dev['call'].s['active'] and dev['call'].s['call_count'] == d['calls'])
        if not d['head']:
            self.guard(d.get('prior_lamp', False))
            d['switched'] = True
        if d.get('switched'):
            self.guard(d['lamp'])
        d['prior_lamp'] = d['lamp']
        target = dev['bed_control'].s['targets']
        self.guard(abs(target['height'] - d['targets']['height']) < 1e-8)
        pressed = [k for k in BUTTONS if dev['bed_handset_' + k].s['pressed']]
        self.guard(not any(k.startswith('height') for k in pressed))
        d['rise'] = [float(position(b, n)[2] - p[2]) for n, p in d['initial'].items()]
        back, knee, lift = (joint(b, x) - a for x, a in zip(('bed_backrest', 'bed_knee', 'bed_height'), d['angles']))
        self.guard(abs(lift) < .002 and -.012 < back < .08 and -.012 < knee < .075)
        return (d['lamp'] and not d['head'] and .03 < back < .065 and .025 < knee < .055
                and d['rise'][0] > .012 and min(d['rise'][1:]) > .01 and not pressed
                and all(target[k] > d['targets'][k] for k in ('backrest', 'knee')) and released(b))


begin = Reading
