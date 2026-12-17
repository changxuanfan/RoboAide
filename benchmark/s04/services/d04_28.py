"""Check the scale response under its own real test load."""
import mujoco
import numpy as np

from benchmark.services.measure import joint, load, local, mask
from roboaide.physics import contacts

from .care import guarded
from .storage import BASKET, PACK, TOP, Places, lay

SCENE_STATE = "wheelchair"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": .8}


def prepare(b, setup):
    # Micrometres of spring motion are visible on the 720:1 pointer. The
    # ordinary sleep cutoff freezes the rack before an unloaded return.
    # Keep only this calibrated instrument live; do not drive its reading.
    root = b.model.body('f_floor_3_base').id
    tree = int(b.model.body_treeid[root])
    if tree < 0 or b.model.body_treeid[b.model.jnt_bodyid[b.model.joint('f_floor_3_disc').id]] != tree:
        raise ValueError('Expected one physical dial scale')
    b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    lay(b, {PACK: (1.773, .251, .060)})
    b.data.joint("f_floor_3_wheel").qpos[0] = 1.76
    b.data.joint("f_floor_3_zero_ring").qpos[0] = .22


class Scale(Places):
    slots = {PACK: (TOP, ([2.68, .01, .84], [3.15, .55, .94]))}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        m = b.model
        self.base = mask(m, "f_floor_3_base", subtree=True)
        self.platform = mask(m, "f_floor_3_top")
        self.floor = mask(m, 0)
        self.basket = mask(m, BASKET, "f_floor_10_1_body", subtree=True)
        self.robot = mask(m,*b.robot_bodies)
        self.other = ~(self.base | self.basket)
        self.weight = float(m.body_mass[self.basket].sum()) * 9.81
        self.state["cloth"] = local(b,BASKET,b.data.body("f_floor_10_1_body").xipos).tolist()

    def check(self, b):
        box = b.data.body(BASKET)
        self.veto(box.xmat[8] < .92 or np.linalg.norm(
            local(b,BASKET,b.data.body("f_floor_10_1_body").xipos) - self.state["cloth"]) > .05)
        table = contacts.table(b.model,b.data)
        self.veto(table.normal_between(self.platform,self.robot)>.01)
        staged=super().check(b)
        disc = joint(b, "f_floor_3_disc")
        dial = joint(b, "f_floor_3_zero_ring")
        span = load(b, self.basket, self.platform) / self.weight
        self.readings["loaded_fraction"] = span
        self.readings["offset_rad"] = float(disc - dial)
        self.readings["dial_rad"] = float(disc)
        free = abs(load(b, self.base, ~self.base & ~self.floor)) < .1
        empty = abs(dial - disc) < .018 and abs(disc) < .002 and free
        if self.hold(b, "idle", empty and staged, .25):
            self.readings["zero"] = True
        self.veto(span>.15 and not self.readings.get("zero"))
        active = (self.readings.get("zero") and table.normal_between(self.basket,self.other)<.1 and .85 < span < 1.15 and disc > .006 and abs(dial) < .018
                  and abs(load(b, self.basket, self.other)) < .1 and not b.robot.holds("f_floor_10"))
        if self.hold(b, "loaded", active, .35):
            self.readings["tested"] = True
        x, y = box.xipos[:2]
        return (self.readings.get("tested") and empty and 2.09 < x < 2.63 and 1.83 < y < 2.32
                and load(b, self.basket, self.floor) > .85 * self.weight and staged)


@guarded
def begin(b, setup):
    return Scale(b, setup)
