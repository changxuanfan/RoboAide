"""Close both heavy panels before any inspection movement. Do not move the slippers."""
from benchmark.services.equipment import released

from .bedside_history import skin
from .care import joint, place
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .comfort import Comfort

SCENE_STATE = 'armchair'
SETUP = {'settle_s': .45}


def prepare(b, setup):
    place(b, 'commode', [-.750008, -2.104077, .050302])
    place(b, 'commode_pail', [-.749911, -2.07658, .220564])
    place(b, 'commode_pail_lid', [-.750332, -2.076745, .42621])


class Inspection(Comfort):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, 'slipper_left_body', 'slipper_right_body', 'p_root', 'commode_pail_pail', 'commode_pail_lid_lid')
        self.data.update(controls={k: joint(b, 'commode_' + k) for k in ('arm_l', 'arm_r', 'arm_pin_l',
                                                                          'arm_pin_r', 'seat', 'lid')},
                         prior_closed=False, started=False)

    def ready(self, b, d):
        for name in d['initial']:
            self.fixed(b, name, .015)
        c = b.sim.behaviors['commode'].s
        d['parts'] = {k: c[k] for k in ('arm_l_up', 'arm_r_up', 'lid_open', 'seat_up', 'pail_seated', 'pail_covered', 'upright')}
        self.guard(not skin(b) and c['pail_seated'] and c['pail_covered'] and c['upright'])
        # Two per cent of carrier travel is a provisional mechanical tolerance, not a claim of visual occlusion.
        closed = bool(max(d['left'], d['right']) < .02)
        if any(abs(joint(b, 'commode_' + k) - q) > (.001 if 'pin' in k else .015) for k, q in d['controls'].items()):
            d['started'] = True
        if d['started']:
            self.guard(closed and d['prior_closed'])
        d['prior_closed'] = closed
        return closed and d['started'] and all(d['parts'].values()) and released(b)


begin = Inspection

OPTIONS = dict(OPTIONS, robot_pose='door')
