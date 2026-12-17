"""Change to channel two without a burst of sound or a dark room."""
from benchmark.services.equipment import released

from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as DEFAULT_OPTIONS
from .comfort import Comfort

OPTIONS = dict(DEFAULT_OPTIONS, robot_pose='room_center')
SCENE_STATE = 'wheelchair'


class Television(Comfort):
    seconds = .5

    def ready(self, b, d):
        tv = b.sim.behaviors['tv'].s
        # Multiple commands in one receiver tick can hide a temporary power or volume change.
        count = tv['command_count']
        self.guard(0 <= count - d.get('commands', count) <= 1)
        d['commands'] = count
        self.guard(tv['on'] and tv['volume'] == 12)
        self.guard(tv['channel'] == 1 or tv['muted'])
        # Simultaneous muting and channel selection is not a prior mute.
        if tv['channel'] != 1:
            self.guard(d.get('muted', False))
            d['changed'] = True
        if d.get('changed'):
            self.guard(tv['muted'])
        if not d['ceiling']:
            self.guard(d['lamp'] and d.get('previous_lamp', False))
        d['previous_lamp'] = d['lamp']
        d['channel'], d['muted'] = tv['channel'], tv['muted']
        return tv['channel'] == 2 and tv['muted'] and d['lamp'] and not d['ceiling'] and released(b)


begin = Television
