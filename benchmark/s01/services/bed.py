"""Small occupied bed motions measured against the actual settled opening."""
from math import dist

from benchmark.s01.bed_service import AXES, BUTTONS, _response
from benchmark.services.equipment import released

from .care import Monitor, joint, position


class Adjustment(Monitor):
    knee = False
    seconds = 1.0

    @property
    def axis(self):
        return 'knee' if self.knee else 'backrest'

    def start(self, b, setup):
        d = self.data
        self.remember(b, *(('p_lowerleg01.L', 'p_lowerleg01.R', 'p_foot.L', 'p_foot.R') if self.knee else ('p_head',)))
        d['q'] = {a: joint(b, 'bed_' + a) for a in AXES}
        m = b.sim.behaviors
        d['target'] = dict(m['bed_control'].s['targets'])
        d['calls'] = m['call'].s['call_count']
        d['cancels'] = m['call'].s['cancel_count']
        d.update(quiet=False, started=False, commanded=False, anchor=None)
        if not self.knee:
            tv = m['tv'].s
            d['picture'] = [tv['image'], tv['volume'], tv['channel']]
            self.guard(tv['on'] and not tv['muted'] and tv['volume'] > 0 and not m['radio'].s['running'])

    def measure(self, b):
        d, m = self.data, b.sim.behaviors
        call = m['call'].s
        self.guard(not call['active'] and call['call_count'] == d['calls'] and call['cancel_count'] == d['cancels'])
        pressed = [k for k in BUTTONS if m['bed_handset_' + k].s['pressed']]
        self.guard(all(k.startswith(self.axis + '_') for k in pressed))
        targets = m['bed_control'].s['targets']
        changes = {a: joint(b, 'bed_' + a) - d['q'][a] for a in AXES}
        for a in AXES:
            if a != self.axis:
                self.guard(abs(changes[a]) < (.002 if a == 'height' else .003)
                           and abs(targets[a] - d['target'][a]) < 1e-8)
        sign = 1 if self.knee else -1
        travel = sign * changes[self.axis]
        command = sign * (targets[self.axis] - d['target'][self.axis])
        self.guard(-.012 <= travel <= .08)
        d['commanded'] |= bool(command > 1e-8)
        changing = bool(pressed or abs(command) > 1e-8 or abs(travel) > .001)
        if not self.knee:
            tv, lamp = m['tv'].s, m['lamp_bedside'].s
            self.guard(tv['on'] and [tv['image'], tv['volume'], tv['channel']] == d['picture']
                       and lamp['lit'])
            if changing or d['started']:
                self.guard(d['quiet'] and tv['muted'])
            d['quiet'] = bool(tv['muted'])
            d['started'] |= changing
        xyz = [position(b, name).tolist() for name in d['initial']]
        rise = [p[2] - q[2] for p, q in zip(xyz, d['initial'].values())]
        if pressed or not d['commanded'] or not released(b) or not _response(self.knee, travel, rise):
            d['anchor'] = None
            return False
        if d['anchor'] is None or any(dist(p, q) > .001 for p, q in zip(d['anchor'], xyz)):
            d['anchor'] = xyz
            return False
        return True
