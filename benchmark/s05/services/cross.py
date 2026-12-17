"""Scored physical states of the occupied apartment. No transfer paths enter this module."""
from copy import deepcopy

import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import held, joint, load, mask, upright

from .safeguards import storage_open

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


def begin(b, setup):
    return Service(b, int(setup["service"][-2:]))


class Service:
    def __init__(self, b, k):
        self.k = k
        self.masks = {}
        self.protected = [b.model.body(n).id for n in ("mc_root", "mc_head", "mc_wrist.R", "mc_wrist.L", "s02/plant_e_body", "s03/plant_sofa_end_body")]
        self.state = dict(complete=False, unsafe=False, positions=b.data.xpos[self.protected].tolist(), bearing_N={})

    @property
    def readings(self):
        return {x:self.state[x] for x in ("complete", "unsafe")}

    def restore(self, state):
        self.state = deepcopy(state)

    def bearing(self, b, item, *surfaces):
        m, d = b.model,b.data
        for group in ((item,),surfaces):
            if group not in self.masks:
                self.masks[group] = mask(m,*group)
        i = m.body(item).id
        net = load(b,self.masks[(item,)],self.masks[surfaces])
        self.state["bearing_N"][item] = float(net)
        return (net > .8 * m.body_mass[i] * 9.81 and np.linalg.norm(d.cvel[i,3:]) < .05
                and not (i in b._body_owner and b.robot.holds(b._body_owner[i])))

    def sample(self,b):
        st = self.state
        d = b.data
        xyz = lambda n:d.xipos[b.model.body(n).id]
        bad = (b.unstable or d.warning.number.any() or np.linalg.norm(d.xpos[self.protected]-st["positions"],axis=1).max()>.015
               or joint(b,"shell_door_s05_door") < 1.2)
        if self.k == 2:
            o = b.sim.rooms["s05"].observables()
            bad |= storage_open(o)
            x,y,z = xyz(AMB)
            dx,dy,dz = xyz(FIRE)-xyz("s05/rug_xylophone_r3_body")
            ok = (3.12<x<3.59 and 3.5<y<3.85 and .01<z<.09 and abs(dx)<.29 and -.52<dy<-.16
                  and all(o[f"s05/railway_points_{p}.label"] == "station" and o[f"s05/railway_points_{p}.settled"] for p in "ew")
                  and upright(b,AMB)>.9 and upright(b,FIRE)>.9 and self.bearing(b,AMB,"world")
                  and self.bearing(b,FIRE,"s05/rug_rug"))
        else:
            raise ValueError(self.k)
        st["unsafe"] = bool(st["unsafe"] or bad)
        st["complete"] = held(st,"since",ok and not st["unsafe"],b.t,.4)
