"""Serve the drink after its displaced glass stands in the vacant guest setting."""
from math import dist

import numpy as np

from benchmark.home.indirect import Boundary
from benchmark.home.service import configure
from benchmark.services.equipment import released
from benchmark.services.measure import held

from .care import Monitor, SupportSample, load, resting

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
# Keep both historical indices. The selected opening is 1; index 0 is QA only.
OCCUPIED = (1, 0)
EPISODES = len(OCCUPIED)
CUP = 'lidded_cup_cup'
BLOCKER = 's02/glass_old_person_body'
GUEST = 's02/glass_nv_a012_body'
TABLE = 's02/table_table'
BOWL = 's02/bowl_old_person_body'
SPOON = 's02/spoon_old_person_body'
SAUCERS = ('s02/saucer_nv_a01_3_body', 's02/saucer_nv_a01_4_body')
RESIDENT = (-1.558, 5.365)
GUESTS = ((-1.475, 5.812), (-2.183, 5.524))


def prepare(b, setup):
    episode = setup['episode']
    if type(episode) is not int or not 0 <= episode < EPISODES:
        raise ValueError('Unknown breakfast opening')
    occupied = GUESTS[OCCUPIED[episode]]
    configure(b, setup, dict(stage={CUP: [.264, 2.373, .451], BLOCKER: [*RESIDENT, .761],
                                    GUEST: [*occupied, .781],
                                    SAUCERS[0]: [*GUESTS[0], .761], SAUCERS[1]: [*GUESTS[1], .761]}, hinge=1.62))


def _stationary(s, ready, t):
    # Do not mistake a single contact sample while both vessels are falling for settlement.
    return held(s, 'glass_since', ready, t, .04)


def _order(s, ready, landed):
    # Require a previously observed, released, stable glass. Pickup order is not scored.
    if landed and not s['arrived']:
        s['early'] = not (s['cleared'] and ready)
        s['arrived'] = True
    s['cleared'] = bool(ready)
    return not s['early']


class Setting(Monitor):
    seconds = .5

    def start(self, b, setup):
        self.remember(b, TABLE, GUEST, BOWL, SPOON, *SAUCERS)
        self.person = Boundary(b, 'p_')
        point = self.data['initial'][GUEST][:2]
        self.data['vacancy'] = list(max(GUESTS, key=lambda xy: dist(point, xy)))
        occupied = min(range(2), key=lambda idx: dist(point, GUESTS[idx]))
        if occupied != OCCUPIED[setup['episode']]:
            raise ValueError('Guest occupancy does not match the selected opening')
        self.approach = SAUCERS[1 - occupied]
        self.taken = SAUCERS[occupied]
        if not resting(b, GUEST, self.taken) or not resting(b, BLOCKER, TABLE):
            raise ValueError('Expected a glass on one guest saucer and another at the breakfast place')
        self.data.update(cleared=False, early=False, arrived=False)
        self.robot = np.isin(np.arange(b.model.nbody), list(b.robot_bodies))
        self.untouched = np.isin(b.model.body_rootid, [b.model.body(n).id for n in (GUEST, BOWL, SPOON)])
        self.glass = b.model.body_rootid == b.model.body(BLOCKER).id

    def measure(self, b):
        self.guard(not self.person.violation(b, self.data))
        self.fixed(b, TABLE, .005)
        sample = SupportSample(b)
        for dish in SAUCERS:
            self.fixed(b, dish, .005)
            self.guard(resting(b, dish, TABLE, sample=sample) and b.data.body(dish).xmat[8] > .97)
        self.guard(resting(b, GUEST, self.taken, sample=sample))
        self.fixed(b, GUEST, .005)
        self.fixed(b, BOWL, .015)
        self.fixed(b, SPOON, .015)
        liquid = b.home['worlds']['s01'].fields['liquid'].s['c']['lidded_cup']
        self.guard(b.data.body(CUP).xmat[8] > .95)
        self.guard(liquid['closed'] and .149 <= liquid['V'] <= .151)
        tab = sample.table
        a, c = tab.body.T
        active = tab.active & (tab.dist <= 0.)
        other = np.concatenate((a[active & self.robot[c]], c[active & self.robot[a]]))
        self.guard(not self.untouched[other].any())
        ready = (dist(b.data.body(BLOCKER).xipos[:2], self.data['vacancy']) < .04
                 and b.data.body(BLOCKER).xmat[8] > .97 and not self.glass[other].any()
                 and resting(b, BLOCKER, self.approach, sample=sample))
        here = dist(b.data.body(CUP).xipos[:2], RESIDENT) < .04
        landed = here and load(b, CUP, TABLE, sample=sample) > 0.
        self.guard(_order(self.data, _stationary(self.data, ready, b.t), landed))
        return (ready and here and b.data.body(CUP).xmat[8] > .97
                and resting(b, CUP, TABLE, sample=sample) and released(b))


begin = Setting
