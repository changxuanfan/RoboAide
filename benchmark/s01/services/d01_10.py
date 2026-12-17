"""Verify receiver state and physical vent travel under the powered drive."""
from benchmark.services.equipment import released

from .bedside_history import neighbors, skin
from .care import Monitor, joint

SCENE_STATE = 'edge'
OPTIONS = {'lite': False}
INITIAL = {'behaviours': {'ac': {'on': False, 'mode': 'fan', 'setpoint_c': 26, 'swing': False}}}


class Cooling(Monitor):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, 'p_head', 'p_root')
        drive = b.model.joint('ac_flap')
        self.flap = b.model.body(int(b.model.jnt_bodyid[drive.id])).name
        self.span = float(drive.range[1] - drive.range[0])
        x = b.sim.behaviors['ac'].s
        self.guard(self.span > 0 and not x['on'] and x['mode'] == 'fan' and x['setpoint_c'] == 26 and not x['swing'])
        self.data.update(commands=x['command_count'], oscillated=False, start=None)

    def measure(self, b):
        x, d = b.sim.behaviors['ac'].s, self.data
        for person in d['initial']:
            self.fixed(b, person, .02)
        self.guard(not skin(b) and not neighbors(b, self.flap))
        d.update({k: x[k] for k in ('on', 'mode', 'setpoint_c', 'swing', 'louvre_frac')})
        d['flap'] = joint(b, 'ac_flap')
        single = 0 <= x['command_count'] - d['commands'] <= 1
        d['commands'] = x['command_count']
        if not (single and x['powered'] and x['on'] and x['mode'] == 'cool' and x['setpoint_c'] == 27. and x['swing']):
            d.update(start=None, oscillated=False)
            return False
        if d['start'] is None:
            d['start'] = [x['louvre_frac'], d['flap']]
        d['oscillated'] |= bool(abs(d['start'][0] - x['louvre_frac']) > .08
                                and abs(d['start'][1] - d['flap']) > .08 * self.span)
        return d['oscillated'] and released(b)


begin = Cooling

OPTIONS = dict(OPTIONS, robot_pose='door')
