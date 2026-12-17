"""Restore the clock, file the bedside pack and provide low light before dimming."""
import numpy as np

from benchmark.home.custody import lost
from benchmark.home.service import configure
from benchmark.services.measure import load, mask, upright
from roboaide.physics import contacts

from .geometry import Bearing, bodies
from .x04_10 import REFILL, TABLE, Bedside, bedside_cluster
from .x04_guard import before, floor_contact

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
POCKET = 'on_shoe_bench_seat_01_tissue_pocket_pack_body'
CLOCK = 'alarm_clock_wshelf_body'
PHOTO = 'photo_frame_wshelf_body_01_obj_00'
STOOL = 's04/shower_stool_stool'


def prepare(b, setup):
    configure(b, setup, dict(stage={CLOCK: [-3.035, .825, .452], STOOL: [-3.035, .825, .0006]},
                             keep=[*bedside_cluster(b), POCKET, PHOTO, 'night_light_rocker',
                                   'bed_head_light_rocker', 'switch_door_rocker0', 'switch_door_rocker1'],
                             opening={'night_light_rocker': 0.}))


class Sleep(Bedside):
    anchors = (*Bedside.anchors, PHOTO, STOOL)
    cargo = (POCKET, REFILL)

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.clock = Bearing(b, CLOCK, bodies(b.model, 'world'))
        self.slim = Bearing(b, POCKET, mask(b.model, TABLE))

    def check(self, b):
        # HOME attaches both the fixed high shelf and floor tiles to world
        # cells. Keep the same dropped-distance rule and identify floor-level
        # contact by the height of the contact, not just its parent body.
        table = contacts.table(b.model, b.data)
        cargo = self.clock.cargo
        floor = floor_contact(table, cargo, self.floor)
        supported = load(b, cargo, ~cargo) >= .2 * self.clock.weight or b.robot.holds(CLOCK)
        self.veto(lost(self.state.setdefault('clock_custody', {}), float(b.data.body(CLOCK).xipos[2]),
                       supported, floor))
        room = b.sim.rooms['s01'].behaviors
        low, entry, bright, strip = [bool(room[n].s['lit']) for n in
                                     ('night_light', 'ceiling_entry', 'ceiling_main', 'bed_head_light')]
        self.readings['lights'] = [low, entry, bright, strip]
        dimmed = not (bright and strip)
        early = before(self.state, 'low', low, dimmed)
        self.veto(not entry or early or (dimmed and not low))
        c = b.data.body(CLOCK)
        self.readings['clock'] = bool(-1.79 < c.xipos[0] < -1.59 and -1.49 < c.xipos[1] < -1.1
                                      and 1.69 < c.xipos[2] < 1.86 and upright(b, CLOCK) > .92
                                      and c.xmat[1] < -.85 and self.clock.supported(b)
                                      and np.linalg.norm(c.xipos - b.data.body(PHOTO).xipos) < .30)
        return (self.drawer(b) and low and not bright and not strip and self.readings['clock']
                and self.slim.supported(b) and b.data.body(POCKET).xipos[2] > .84)


def begin(b, setup):
    return Sleep(b, setup)
