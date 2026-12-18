from benchmark.home.service import configure

from .foyer import foyer_opening

SCENE_STATE = 'x06'
OPTIONS = {}
SETUP = {'settle_s': .7}
INITIAL = {}
EPISODES = 1
NURSERY = 's06/shell_sw_entry_rocker0'
FOYER = 's03/shell_switch_foyer_rocker0'


def prepare(b, setup):
    spec = {'doors': {'shell_door_s06_': 1.665},
            'stage': {'s02/plant_e_body': [6.64, 1.962, .0003]},
            'keep': [b.model.body(b.model.jnt_bodyid[b.model.joint(j).id]).name for j in (NURSERY, FOYER)]}
    configure(b, setup, foyer_opening(b, setup, spec))
