from benchmark.home.service import configure

SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}


def prepare(b, setup):
    configure(b, setup, dict(opening={'s04/bath_door_door': [1.45]}, keep=['s04/bath_door_leaf']))
