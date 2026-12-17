"""Return a clean towel before a transfer and leave the bath ventilating."""
from math import degrees

from benchmark.home.service import configure

from .care import joint, resting
from .x01_03 import BENCH, DRAWERS, PURSE
from .x01_delivery import Delivery

SCENE_STATE = 'x01'
SETUP = {'settle_s': 1.2}
TOWEL = 's04/f_ledge_s_7_body'


def prepare(b, setup):
    contents = [b.model.body(i).name for i in range(b.model.nbody)
                if b.model.body(i).name.startswith('s04/f_v_drawer_top_') and b.model.body_rootid[i] == i]
    configure(b, setup, dict(stage={TOWEL: [-2.456, .134, .677]},
                            opening={'s04/bath_door_door': [1.45]}, keep=[DRAWERS[0], *contents, 's04/bath_door_leaf']))


class Towel(Delivery):
    cargo = (TOWEL,)
    protected = (PURSE, BENCH, 'overbed_table_top')

    @staticmethod
    def locks(b):
        room = b.home['worlds']['s01'].behaviors
        return [bool(room[f'overbed_table_brake{i}'].s['locked']) for i in range(2)]

    def configure(self, b):
        self.data['locks'] = self.locks(b)
        self.guard(not any(self.data['locks']))
        self.guard(abs(joint(b, DRAWERS[0])) < .008)
        # Require the named roll, not the other bathroom roll.
        self.starts_on(b, TOWEL, b.model.body(b.model.jnt_bodyid[b.model.joint(DRAWERS[0]).id]).name)

    def ready(self, b, d):
        bath = b.home['worlds']['s04'].behaviors
        self.guard(bath['s04/hang_rail_towel_bath'].s['hanging'] and d['locks'] == self.locks(b))
        for i in range(2):
            brake = b.home['worlds']['s01'].behaviors[f'overbed_table_brake{i}']
            self.guard(degrees(joint(b, f'overbed_table_caster{i}_brake')) < brake.p['engage_deg'])
        drawer = b.model.body(b.model.jnt_bodyid[b.model.joint(DRAWERS[0]).id]).name
        self.confirm_drawer(b, TOWEL, drawer, DRAWERS[0])
        d.update(heat=bath['s04/rail_heat_switch'].s['on'], fan=bath['s04/bath_fan'].s['running'])
        return (d.get('accessed', False) and not d['heat'] and d['fan']
                and abs(joint(b, DRAWERS[0])) < .008 and resting(b, TOWEL, BENCH))


begin = Towel
