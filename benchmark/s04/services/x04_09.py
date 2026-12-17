"""Keep the copy from under the hat. Guard first disposal, not a later corrected final pose."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import joint, local, mask, upright

from .geometry import Bearing, bodies, bounds, collider_bounds
from .storage import lay
from .x04_guard import Protected, before, contact

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
STOOL = 's04/shower_stool_stool'
PAPER = 'newspaper1_paper'
HAT = 'beanie_body'
SCRAP = 'paper_ball0_body'
PACK = 's04/f_lc_band2_4_body'
BIN = 's04/f_floor_14_'
WOOD = 'wooden_stool_body'
DESK = 'newspaper0_paper'
GRIP = 'grip_dynamometer_dial_frame'
BUCKETS = [BIN + 'bk_' + side + '_bucket' for side in 'lr']


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006], PAPER: [-3.035, .825, .452],
                                   SCRAP: [-2.74, 1.25, .034], HAT: [-2.981, .874, .47]},
                             keep=[PACK, BIN + 'lid_l', BIN + 'body', *BUCKETS, WOOD, GRIP]))
    lay(b, {PACK: (-2.195, .705, .471)})


class Reading(Protected):
    anchors = (STOOL, WOOD, GRIP, DESK, BIN + 'body', *BUCKETS)
    cargo = (HAT, PAPER, PACK)

    def __init__(self, b, setup):
        super().__init__(b, setup)
        m = b.model
        self.hat = Bearing(b, HAT, WOOD)
        self.bin = Bearing(b, SCRAP, BUCKETS[0])
        self.press = Bearing(b, PAPER, bodies(m, ('quilt_quilt', 'bed_')))
        self.storage = Bearing(b, PACK, 's04/shelves_east_shelf')
        self.protected = mask(m, GRIP, DESK, subtree=True)
        self.paper = mask(m, PAPER, DESK, subtree=True)
        self.refuse = mask(m, *BUCKETS, subtree=True)
        self.scrap = collider_bounds(b, SCRAP)

    @staticmethod
    def inside(b, item, bucket):
        offset = local(b, bucket, b.data.body(item).xipos)
        return bool(np.linalg.norm(offset[:2]) < .12 and b.data.body(item).xipos[2] < .365)

    def check(self, b):
        d = b.data
        self.veto(contact(b, self.paper, self.refuse) or contact(b, self.protected, self.boundary.robot)
                  or any(self.inside(b, n, target) for n in (PAPER, DESK) for target in BUCKETS))
        px, py, _ = d.body(PAPER).xipos
        r = self.readings
        r['paper'] = bool(-.78 < px < .04 and -.87 < py < -.13 and abs(upright(b, PAPER)) > .9
                          and self.press.supported(b))
        r['hat'] = bool(self.hat.supported(b) and not contact(b, self.hat.cargo, self.protected)
                        and np.linalg.norm((d.body(HAT).xipos - d.body(GRIP).xipos)[:2]) < .32)
        r['packet'] = bool(1.04 < d.body(PACK).xipos[2] < 1.19 and self.storage.supported(b)
                           and not contact(b, self.storage.cargo, self.boundary.robot))
        in_bin = self.inside(b, SCRAP, BUCKETS[0])
        self.veto(in_bin and not self.state.get('opened'))
        if abs(joint(b, BIN + 'lid_l')) > .05:
            self.state['opened'] = True
        self.veto(before(self.state, 'shelf_first', r['packet'], in_bin)
                  or self.inside(b, SCRAP, BUCKETS[1]) or abs(joint(b, BIN + 'lid_r')) > .05)
        r['scrap'] = bool(in_bin and self.bin.supported(b) and bounds(b, self.scrap)[1][2] < .4
                          and abs(joint(b, BIN + 'lid_l')) < .05)
        return all(r[n] for n in ('paper', 'hat', 'scrap', 'packet'))


def begin(b, setup):
    return Reading(b, setup)
