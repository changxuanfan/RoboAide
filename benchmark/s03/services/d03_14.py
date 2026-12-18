from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=1.3)
CARRIER = "crank_rack_carrier"
CRANK = "crank_rack_winch_crank"


def prepare(b, setup):
    r.dryer(b)
    b.data.joint("utility_basin_lever").qpos[0] = 0.0
    b.data.joint(CARRIER).qpos[0] -= 0.20
    b.data.joint(CRANK).qpos[0] -= 0.20 / 0.0079577
    for j in range(b.model.njnt):
        name = b.model.joint(j).name
        if name.startswith("laundry_") and name.endswith("hanger_free"):
            b.data.joint(j).qpos[2] += 0.20
