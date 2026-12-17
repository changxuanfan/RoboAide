"""Recover the dropped glasses using the folding reacher and set up inspection."""

import mujoco
import numpy as np

from benchmark.services.measure import joint, load, mask
from roboaide.physics import contacts

from .care import guarded
from .checks import Monitor, device
from .geometry import Bearing, bodies

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}
FRAME = "reading_glasses_frame_01_obj_00"
HANDLE = "f_floor_15_handle"


def prepare(b, setup):
    def rotation(axis, angle):
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, np.array(axis, float), np.deg2rad(angle))
        return quat

    b.data.joint(FRAME + "_free").qpos[:] = np.r_[1.435, 1.13, .006, rotation([0, 0, 1], 90)]
    flat = np.empty(4)
    mujoco.mju_mulQuat(flat, rotation([1, 0, 0], 92.75), rotation([0, 1, 0], 90))
    b.data.joint(HANDLE + "_free").qpos[:] = np.r_[1.77, .69, .0165, flat]


class Retrieve(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.frame = mask(b.model, FRAME, subtree=True)
        self.jaws = [mask(b.model, "f_floor_15_jaw_" + letter) for letter in "ab"]
        self.other = ~(self.frame | self.jaws[0] | self.jaws[1])
        self.deck = Bearing(b, FRAME, bodies(b.model, "vanity_top"), subtree=True)
        self.stick = mask(b.model, HANDLE, subtree=True)
        self.shaft = mask(b.model, HANDLE, "f_floor_15_sleeve", "f_floor_15_lower")
        self.floor = mask(b.model, 0)
        self.robot=mask(b.model,*b.robot_bodies)
        self.weight = float(b.model.body_mass[self.stick].sum()) * abs(b.model.opt.gravity[2])

    def parked_flat(self, b):
        # Permit different in-plane headings, including a folded tool. A handle
        # in the bay does not imply that the jaws have been put down.
        d = b.data
        handle = d.body(HANDLE)
        x, y, _ = handle.xpos
        return (1.50 < x < 1.98 and .50 < y < .9
                # The jaws straddle the beam. One rises above 90 mm even
                # when the other rests flat on the floor.
                and np.max(d.xipos[self.shaft, 2]) < .075
                and min(float(d.xipos[j, 2][0]) for j in self.jaws) < .055
                and np.linalg.norm(handle.cvel) < .04
                and not b.robot.holds("f_floor_15")
                and .80 < load(b, self.stick, self.floor) / self.weight < 1.20)

    def check(self, b):
        tool = device(b, "reacher")
        self.veto(tool["magnet_on"] or not device(b, "bath_sconce_switch")["on"])
        frame = b.data.body(FRAME).xpos
        table = contacts.table(b.model, b.data)
        self.veto(table.normal_between(self.frame,self.robot)>.01 or b.robot.holds("reading_glasses"))
        if self.state.get("lift"):
            self.veto(table.normal_between(self.frame,self.floor)>.01)
        if not self.state.get("lift"):
            def touches(group):
                return any(table.active[i] and table.force(i)[0] > .01
                           for i in table.rows_between(self.frame, group))
            carried = (frame[2] > .05 and tool["holding"] and all(touches(jaw) for jaw in self.jaws)
                       and not touches(self.other))
            if self.hold(b, "carried", carried, .35):
                self.state["lift"] = True
        if self.state.get("lift"):
            inside = np.all((b.data.xipos[self.stick,0] > 1.1) & (b.data.xipos[self.stick,0]<2.21)
                            & (b.data.xipos[self.stick,1]>.22) & (b.data.xipos[self.stick,1]<1.45))
        else:
            inside=False
        self.readings["jaw_lift"] = bool(self.state.get("lift"))
        return (self.readings["jaw_lift"] and not tool["holding"] and inside and self.parked_flat(b)
                and self.deck.supported(b) and not device(b, "bath_mirror_switch")["on"]
                and joint(b, "magnifier_arm1") > .8)


@guarded
def begin(backend, setup):
    return Retrieve(backend, setup)
