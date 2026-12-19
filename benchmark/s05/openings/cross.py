from copy import deepcopy

from benchmark.home.openings import configure

OPENING = {"doors": {"shell_door_s05_": 1.665}, "stage": {
    "s02/plant_e_body": [4.128, 1.962, .0003],
    "s03/pouf_body": [.8, 4.35, .0061],
    "s03/plant_sofa_end_body": [1.55, 4.95, .01235],
}}
AMB = "s05/floor_ambulance_body"
FIRE = "s05/basket_fire_engine_body"


def prepare(b, setup):
    spec = deepcopy(OPENING)
    if setup["service"] == "X05-02":
        spec["stage"]["s05/p3_notebook_pink_body"] = [4.3, -.171, .0115]
        spec["keep"] = [FIRE, AMB]
    configure(b, setup, spec)
