"""Two independently supported wash items, with continuous separation from used linen."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import local, mask, upright

from .geometry import bodies, bounds, collider_bounds
from .storage import Places, lay
from .x04_guard import LAUNDRY, ORIGINAL, Protected, contact

SCENE_STATE = 'x04'
SETUP = {'settle_s': .7}
STOOL = 's04/shower_stool_stool'
DISH = 'on_shoe_bench_soap_dish_body'
MUG = 'on_shoe_bench_tooth_mug_body'
DIRTY = 's04/f_ledge_s_7_body'
DRY = 's04/f_ledge_s_1_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={STOOL: [-3.035, .825, .0006]}, keep=[DISH, MUG, DIRTY, DRY, LAUNDRY, ORIGINAL]))
    lay(b, {DIRTY: (-3.035, .8, .451), DRY: (-2.62, .112, .84)})


class Reset(Places):
    deck = (('s04/vanity_top__split0', 's04/vanity_top__split1'), ([-2.84, -.26, .84], [-2.35, .22, .99]))
    slots = {MUG: deck, DRY: deck, DISH: deck, DIRTY: (LAUNDRY, ([-3.37, 1.52, .01], [-2.94, 1.97, .22]))}

    def check(self, b):
        return super().check(b) and upright(b, MUG) > .94


class Station(Protected, Reset):
    anchors = (STOOL, DRY, LAUNDRY, ORIGINAL)
    cargo = (MUG, DISH, DIRTY)

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.clean = mask(b.model, MUG, DRY, DISH, subtree=True)
        self.used = mask(b.model, STOOL, DIRTY, LAUNDRY, subtree=True)
        self.deck_mask = bodies(b.model, 's04/vanity_top')
        self.shape = collider_bounds(b, DIRTY)

    def check(self, b):
        self.veto(contact(b, self.clean, self.used) or contact(b, self.supports[DIRTY].cargo, self.deck_mask))
        if not super().check(b):
            return False
        gap = np.linalg.norm((b.data.body(MUG).xipos - b.data.body(DRY).xipos)[:2])
        dish = b.data.body(DISH).xipos
        return (gap < .22 and dish[0] < -2.63 and upright(b, DISH) > .94
                and np.linalg.norm(local(b, LAUNDRY, b.data.body(DIRTY).xipos)[:2]) < .12
                and bounds(b, self.shape)[1][2] < .22)


def begin(b, setup):
    return Station(b, setup)
