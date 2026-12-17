"""Private low-volume listening after television."""
from benchmark.services.equipment import released

from .comfort import INITIAL, Comfort
from .comfort import OPTIONS as DEFAULT_OPTIONS

__all__ = ['INITIAL', 'OPTIONS', 'SCENE_STATE', 'begin']

OPTIONS = dict(DEFAULT_OPTIONS, robot_pose='aisle_north')
SCENE_STATE = 'armchair'


class Radio(Comfort):
    seconds = .5

    def ready(self, b, d):
        m = b.sim.behaviors
        radio = m['radio'].s
        # Appliance level is the power step. The separate dial sets loudness.
        volume = m['on_wall_shelf_pocket_radio_volume'].s
        was_off = d.get('tv') is False
        d.update(radio=bool(radio['running']), tv=bool(m['tv'].s['on']),
                 low=bool(volume['index'] == 0 and volume['seated']))
        self.guard(not d['radio'] or (was_off and not d['tv'] and d['low']))
        return d['radio'] and d['low'] and not d['tv'] and d['left'] < .25 and d['right'] < .25 and released(b)


begin = Radio
