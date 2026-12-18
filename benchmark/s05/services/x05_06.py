from copy import deepcopy

from benchmark.home.service import configure

from .cross import OPENING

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
