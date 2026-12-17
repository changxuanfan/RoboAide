"""Use the dedicated fan rocker; no light control or alarm interaction."""
from benchmark.services.equipment import released
from roboaide.physics import contacts

from .checks import Monitor, device, lights, panel

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': .8}
OPTIONS = {'robot_pose': [3.05, 2.2, 180.]}
ROCKERS = ('bath_switch_rocker0', 'mirror_switch_rocker0', 'bath_path_light_rocker0',
           'bath_night_light_rocker', 'mirror_switch_rocker1', 'magnifier_rocker')


class Extract(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.switches = {b.model.body(k).id for k in ROCKERS}
        self.lamps = tuple(k for k, v in b.sim.behaviors.items() if k.startswith('bath_') and 'lit' in v.s)
        if len(self.switches) != 6 or not self.lamps:
            raise ValueError('Missing bathroom lights')

    def check(self, b):
        fan = device(b, 'bath_fan')
        levels = lights(b) + [bool(device(b, k)['lit']) for k in self.lamps]
        self.veto(self.state.setdefault('lighting', levels) != levels)
        self.veto(panel(b)['active'] or panel(b)['log'])
        # No assumption about which side of the contact is the robot. A tool,
        # including a released one, can touch a rocker without toggling it.
        table = contacts.table(b.model, b.data)
        self.veto(any(i in self.switches or j in self.switches for i, j in table.body[table.active]))
        return fan['running'] and fan['rpm'] > 1000 and released(b)


def begin(backend, setup):
    return Extract(backend, setup)
