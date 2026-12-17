"""Secure the table before the floor copy touches it. No bed adjustment."""
from benchmark.s01.bed_service import AXES, BUTTONS
from benchmark.services.equipment import released

from .bedside_history import skin
from .care import joint, place
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .comfort import Comfort
from .table_history import paper_ready, paper_start
from .trolley import SETUP as SETUP

SCENE_STATE = 'lying'


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    place(b, 'egg', [.195, -2.4, .774])
    # Reserve the work surface without deleting or moving props in the episode.
    place(b, 'milk_box', [.096, -2.39, .742, 1., 0., 0., 0.])
    place(b, 'bread_roll', [.439, -2.395, .742, .7071067811865476, 0., 0., .7071067811865476])
    place(b, 'newspaper1', [1.11, -1.23, .002, 1., 0., 0., 0.])


class Newspaper(Comfort):
    seconds = .5

    def start(self, b, setup):
        paper_start(self, b)
        self.data.update(axes={a: joint(b, 'bed_' + a) for a in AXES},
                         targets=dict(b.sim.behaviors['bed_control'].s['targets']))

    def ready(self, b, d):
        dev = b.sim.behaviors
        self.guard(not skin(b) and d['head'] and not d['lamp'])
        self.guard(not any(dev['bed_handset_' + k].s['pressed'] for k in BUTTONS))
        for a in AXES:
            self.guard(abs(dev['bed_control'].s['targets'][a] - d['targets'][a]) < 1e-8)
            self.guard(abs(joint(b, 'bed_' + a) - d['axes'][a]) < (.002 if a == 'height' else .003))
        return paper_ready(self, b) and released(b)


begin = Newspaper

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
