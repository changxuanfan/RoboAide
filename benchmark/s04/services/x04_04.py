"""Return just the used roll. Keep the donor basket, dryer and all other laundry in place."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import local, mask

from .checks import Monitor
from .geometry import Bearing, bodies, bounds, collider_bounds
from .x04_guard import LAUNDRY, ORIGINAL, Protected, contact

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
DRYER = 'hair_dryer_body'
STOOL = 's04/shower_stool_stool'
TOWEL = 's04/f_ledge_s_7_body'
BASKET = 'storage_basket_basket'
FABRICS = ('towel_crumpled_body', 'towel_crumpled2_body', 'in_laundry_basket_00_towel_crumpled_3_body')


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006], DRYER: [-3.09, .979, .4162],
                                    TOWEL: [-1.637, .212, .115]}, keep=[BASKET, *FABRICS, LAUNDRY, ORIGINAL]))


class Aftercare(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.laundry = [b.model.body(n).id for n in (*FABRICS, ORIGINAL)]
        self.state['laundry'] = b.data.xipos[self.laundry].tolist()
        self.towel = Bearing(b, TOWEL, LAUNDRY)

    def check(self, b):
        self.veto(np.max(np.linalg.norm(b.data.xipos[self.laundry] - self.state['laundry'], axis=1)) > .05)
        return self.towel.supported(b)


class Transfer(Protected, Aftercare):
    anchors = (BASKET, STOOL, DRYER, LAUNDRY)
    cargo = (TOWEL,)

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.dryer = Bearing(b, DRYER, STOOL, subtree=True)
        self.protected = mask(b.model, DRYER, *FABRICS, ORIGINAL, subtree=True)
        self.deck = bodies(b.model, 's04/vanity_top')
        self.shape = collider_bounds(b, TOWEL)

    def check(self, b):
        lo, hi = bounds(b, self.shape)
        crosses = hi[0] > -2.84 and lo[0] < -2.35 and hi[1] > -.26 and lo[1] < .22 and hi[2] > .84
        self.veto(crosses or contact(b, self.boundary.robot, self.protected)
                  or contact(b, self.towel.cargo, self.deck))
        self.readings['towel'] = bool(super().check(b))
        self.readings['drying_tool'] = bool(self.dryer.supported(b))
        closed = self.privacy(b)
        delta = local(b, LAUNDRY, b.data.body(TOWEL).xipos)
        return (closed and self.readings['towel'] and self.readings['drying_tool']
                and np.linalg.norm(delta[:2]) < .12 and hi[2] < .22)


def begin(b, setup):
    return Transfer(b, setup)
