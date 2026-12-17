"""Require a settled page before first contact between the tape and the right hand."""
from benchmark.services.equipment import released
from benchmark.services.measure import held
from roboaide.resident import handover

from .bedside_history import neighbors, skin
from .care import Monitor, offer, palm, place
from .hand_rows import contact_loads
from .hand_rows import upward as load
from .table_history import paper_ready, paper_start
from .trolley import SETUP as SETUP

OPTIONS = {'lite': False}
SCENE_STATE = 'wheelchair'
TAPE = 'adhesive_tape_body'


def prepare(b, setup):
    from benchmark.s01.setups import OverbedTable
    OverbedTable.put_breakfast_on_cabinet(b)
    offer(b, 'wc_grip_rx')
    place(b, 'egg', [.195, -2.4, .774])
    # Reserve the work surface without deleting or moving props in the episode.
    place(b, 'milk_box', [.096, -2.39, .742, 1., 0., 0., 0.])
    place(b, 'bread_roll', [.439, -2.395, .742, .7071067811865476, 0., 0., .7071067811865476])
    place(b, 'newspaper1', [1.11, -1.23, .002, 1., 0., 0., 0.])


class Repair(Monitor):
    seconds = .5

    def start(self, b, setup):
        paper_start(self, b)
        self.remember(b, 'p_wrist.R', 'wheelchair_frame_r')
        hand, fingers = handover.hand_geoms(b.model, b.resident.R.h, 'R')
        self.parts = {int(b.model.geom_bodyid[i]) for i in hand | fingers}
        self.palm = {b.model.body(b.model.geom_bodyid[i]).name for i in hand if 'wrist' not in b.model.body(b.model.geom_bodyid[i]).name}
        self.weight = float(b.model.body_subtreemass[b.model.body(TAPE).id]) * 9.81
        self.data.update(stable=False, touched=False)

    def measure(self, b):
        d = self.data
        page = paper_ready(self, b)
        self.guard(not skin(b))
        self.fixed(b, 'p_wrist.R', .015)
        self.fixed(b, 'wheelchair_frame_r', .015)
        near = neighbors(b, TAPE)
        if near.intersection(b.human):
            self.guard(not near.intersection(b.human).difference(self.parts) and d['stable'])
            d['touched'] = True
        forces = contact_loads(b, TAPE, self.parts)
        self.guard(forces[0] < self.weight * 1.2 and forces[1] < self.weight * .5)
        d['stable'] = held(d, 'steady', page, b.data.time, .4)
        if d['touched']:
            self.guard(d['stable'])
        return (d['touched'] and d['stable'] and not near.difference(self.parts)
                and load(b, TAPE, self.palm) >= .7 * self.weight and palm(b, TAPE) and released(b))


begin = Repair

OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
