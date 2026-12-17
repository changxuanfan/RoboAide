"""Clear the indicated scrap, preserving the saved paper."""
from math import dist

from benchmark.services.equipment import released

from .care import Monitor, place, position, resting
from .disposal import Disposal

SCENE_STATE = 'armchair'
SETUP = {'settle_s': .45}


def prepare(b, setup):
    place(b, 'paper_ball0', [1.17, -1.32, .032])


class Scrap(Monitor):
    def start(self, b, setup):
        self.remember(b, 'newspaper0_paper', 'wastebasket_basket')
        self.disposal = Disposal(b, ('paper_ball0_body',), floor_start=True)
        self.data['floor'] = bool(position(b, 'paper_ball0_body')[2] < .055)

    def measure(self, b):
        self.guard(not self.disposal.violation(b, self.data))
        self.fixed(b, 'newspaper0_paper', .02)
        bin_name = 'wastebasket_basket'
        self.fixed(b, bin_name, .02)
        self.guard(b.data.body(bin_name).xmat[8] > .97)
        center = position(b, bin_name)
        p = position(b, 'paper_ball0_body')
        return (self.data['floor'] and dist(p[:2], center[:2]) < .12
                and .005 < p[2] - center[2] < .28 and b.data.body(bin_name).xmat[8] > .97
                and (resting(b, 'paper_ball0_body', bin_name, .2)
                     or self.disposal.supported(b, 'paper_ball0_body', self.data)) and released(b))


begin = Scrap

OPTIONS = {'lite': False}

OPTIONS = dict(OPTIONS, robot_pose='room_center')
