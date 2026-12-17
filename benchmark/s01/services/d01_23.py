"""The offered fruit must stop on the secured surface before case access."""
from benchmark.services.equipment import released

from .care import Monitor, joint, offer, place, resting
from .offered_start import seat
from .trolley import on_table
from .withdrawal import Withdrawal

OPTIONS = {'lite': False}
__all__ = ['SETUP', 'OPTIONS', 'SCENE_STATE', 'prepare', 'begin']

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': 1.25}


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    offer(b, 'wc_cupped_rx')
    seat(b, 'tangerine1', 'tangerine1_body')
    place(b, 'in_fruit_bowl_01_walnut', [1.673631, -1.723604, .8052, .267795, -.770833, .560117, -.142727])


class Snack(Withdrawal, Monitor):
    key = 'tangerine1'
    item = 'tangerine1_body'

    def start(self, b, setup):
        self.prepare_offer(b)
        self.remember(b, 'tangerine2_body', 'glasses_case_base')
        self.data['angle'] = joint(b, 'glasses_case_lid')
        self.guard(b.sim.behaviors['glasses_case'].s['closed'])

    def moved(self, b):
        return abs(joint(b, 'glasses_case_lid') - self.data['angle']) > .015

    def measure(self, b):
        self.fixed(b, 'tangerine2_body', .01)
        self.fixed(b, 'glasses_case_base', .015)
        self.guard(resting(b, 'tangerine2_body', 'fruit_bowl_bowl'))
        return (self.accepted(b) and b.sim.behaviors['glasses_case'].s['open']
                and on_table(b, 'glasses_case_base') and released(b))


begin = Snack
