"""Clear a place for the resident's denture cup and restore bathroom privacy."""
from math import dist

from benchmark.home.service import configure
from benchmark.services.measure import held

from .care import joint, resting
from .x01_03 import BENCH, DOOR, LAMPS, PURSE
from .x01_05 import PHONE
from .x01_delivery import BATH, KEYS, PRIVACY, Delivery, keypad_idle, touching
from .x01_passage import Passage

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
CUP = 's04/f_v_deck_e2_0_body'


def prepare(b, setup):
    configure(b, setup, dict(stage={CUP: [-2.46, .116, .841], PHONE: [.264, 2.373, .45476]},
                            opening={DOOR: [.35], 's04/bath_door_door': [1.45]},
                            keep=[DOOR, 's04/bath_door_leaf']))


class Privacy(Delivery):
    cargo = (PHONE, CUP)
    protected = (PURSE, BENCH, *KEYS)

    def configure(self, b):
        self.lane = Passage(b)
        self.lane.exited(b, self.data)
        self.remember(b, PHONE)
        self.starts_on(b, PHONE, BENCH)
        self.starts_on(b, CUP, 's04/vanity_top__split0')
        self.data.update(ready=False, working=False, prior=False, settled=False, opening=joint(b, BATH))
        self.guard(joint(b, BATH) > 1.10 and joint(b, DOOR) > .10 and not touching(b, CUP, BENCH))

    def ready(self, b, d):
        bath = b.home['worlds']['s04'].behaviors
        self.guard(abs(joint(b, PRIVACY)) < .05 and keypad_idle(b))
        phone = (dist(b.data.body(PHONE).xipos[:2], (.06, 2.37)) < .10
                 and b.data.body(PHONE).xmat[8] > .8 and resting(b, PHONE, BENCH))
        if touching(b, CUP, BENCH):
            self.guard(d['settled'])
            d['working'] = True
        d['settled'] = held(d, 'phone', phone, b.data.time, .4)
        if d['working']:
            self.guard(d['settled'])
        d['ready'] = bool(d['working'] and joint(b, DOOR) < .05 and not any(bath[k].s['lit'] for k in LAMPS)
                          and dist(b.data.body(CUP).xpos[:2], d['initial'][PHONE][:2]) < .065
                          and b.data.body(CUP).xmat[8] > .97 and resting(b, CUP, BENCH))
        if joint(b, BATH) < d['opening'] - .03:
            self.guard(d['prior'] and d['ready'])
            d['closing'] = True
        if d.get('closing'):
            self.guard(d['ready'] and self.lane.exited(b, d))
        d['prior'] = held(d, 'ready_since', d['ready'], b.data.time, .20)
        return d['ready'] and abs(joint(b, BATH)) < .03


begin = Privacy
