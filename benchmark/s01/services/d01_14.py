"""Set a small screened opening and provide shade to both sides."""
from benchmark.services.equipment import released

from .care import joint
from .comfort import INITIAL, OPTIONS, Comfort

__all__ = ['INITIAL', 'OPTIONS', 'SCENE_STATE', 'begin']

SCENE_STATE = 'armchair'


class Vent(Comfort):
    def ready(self, b, d):
        d['gap'] = joint(b, 'window_sash_in')
        d['max_gap'] = max(d.get('max_gap', 0.), d['gap'])
        self.guard(d['max_gap'] <= .10 and abs(joint(b, 'window_restrictor')) < .04)
        self.guard(abs(joint(b, 'window_screen')) < .01 and abs(joint(b, 'window_sash_out')) < .01)
        return (.045 < d['gap'] < .09 and joint(b, 'window_lock') > 2.25
                and .16 < d['left'] < .40 and .42 < d['right'] < .66 and released(b))


begin = Vent

OPTIONS = dict(OPTIONS, robot_pose='room_center')
