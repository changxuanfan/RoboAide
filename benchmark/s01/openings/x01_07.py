from benchmark.home.openings import configure


def prepare(b, setup):
    configure(b, setup, dict(opening={'s04/bath_door_door': [1.45]}, keep=['s04/bath_door_leaf']))
