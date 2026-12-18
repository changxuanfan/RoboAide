from benchmark.home.service import configure

from .x01_03 import DRAWERS

SCENE_STATE = 'x01'
SETUP = {'settle_s': 1.2}
TOWEL = 's04/f_ledge_s_7_body'


def prepare(b, setup):
    contents = [b.model.body(i).name for i in range(b.model.nbody)
                if b.model.body(i).name.startswith('s04/f_v_drawer_top_') and b.model.body_rootid[i] == i]
    configure(b, setup, dict(stage={TOWEL: [-2.456, .134, .677]},
                            opening={'s04/bath_door_door': [1.45]}, keep=[DRAWERS[0], *contents, 's04/bath_door_leaf']))
