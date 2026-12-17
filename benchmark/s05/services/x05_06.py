"""Watch the lit aquarium without operating the feeder, opening the lid or changing the far bank."""
from copy import deepcopy

import numpy as np

from benchmark.home.indirect import Boundary
from benchmark.home.service import configure
from benchmark.services.equipment import released
from benchmark.services.measure import held, joint

from .cross import OPENING
from .house import Household
from .safeguards import storage_open

SCENE_STATE = 'x05'
PERSONA = 'child'
SETUP = {'settle_s': .7}
BUTTON = 's05/aquarium_light_button'
CEILING = 's05/shell_sw_entry_rocker0'
EAST = 's03/shell_switch_panel_living_1_rocker1'
WEST = 's03/shell_switch_panel_living_1_rocker0'


def prepare(b, setup):
    spec = deepcopy(OPENING)
    # No book, lens, or curtain interventions in this opening.
    spec['keep'] = [BUTTON, CEILING, EAST, WEST]
    configure(b, setup, spec)


def _sequence(s, tank, ceiling, east, west):
    if 'far' not in s:
        if tank or not (ceiling and all(east)):
            raise ValueError('Expected a dark tank, bright ceiling and near bank')
        s.update(far=west, illuminated=False)
    wrong = west != s['far']
    wrong |= not tank if s['illuminated'] else not (ceiling and all(east))
    s['illuminated'] |= tank
    return tank and not ceiling and not any(east), wrong


class Tank(Household):
    def __init__(self, b, setup):
        super().__init__(b, 6)
        self.people = Boundary(b, 'mc_')
        self.lights = b.sim.rooms['s03'].behaviors

    def sample(self, b):
        s, d = self.state, b.data
        o = b.sim.rooms['s05'].observables()
        banks = [[bool(self.lights[f's03/downlights_living_{side}_{n}'].s['lit']) for n in range(1, 5)]
                 for side in ('e', 'w')]
        tank, ceiling = bool(o['s05/aquarium_light.lit']), bool(o['s05/ceiling_main.lit'])
        ok, bad = _sequence(s, tank, ceiling, *banks)
        bad |= (b.unstable or d.warning.number.any() or self.people.violation(b, s)
                or np.linalg.norm(d.xpos[self.protected] - s['positions'], axis=1).max() > .015
                or joint(b, 'shell_door_s05_door') < 1.2 or storage_open(o)
                or np.max(np.abs(d.qpos[self.cabinet] - s['closed'])) > .025
                or not o['s05/aquarium_lid.closed'] or o['s05/feeder.strokes'] > 0)
        s['checks'] = dict(tank=tank, ceiling=ceiling, east=banks[0], west=banks[1])
        s['unsafe'] = bool(s['unsafe'] or bad)
        s['complete'] = held(s, 'since', ok and not s['unsafe'] and released(b), b.t, .4)


begin = Tank
