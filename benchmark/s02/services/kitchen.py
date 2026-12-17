"""Passive kitchen task histories. All authored placements precede native settling."""
from copy import deepcopy
from functools import partial

import mujoco
import numpy as np

from roboaide.behaviors.devices import put_wheelchair_brake
from roboaide.physics import contacts

from .release import released

SCALE = "kitchen_scale_dial_housing"
BOWL = "scale_bowl_steel_bowl"
LEMON = "lemon_om_001_body"
CHAIR = "wheelchair_frame_r"


def place(b, name, xyz):
    """Move a displayed loose item by its mass centre, retaining its current rotation."""
    i = b.model.body(name).id
    j = b.model.body_jntadr[i]
    assert j >= 0 and b.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
    b.data.joint(j).qpos[:3] += np.asarray(xyz) - b.data.xipos[i]


def prepare(n, b, setup):
    m, d = b.model, b.data
    mujoco.mj_forward(m, d)
    if n == 1:
        # The standard scale faces the wall. Turn bowl and instrument as one.
        for name in (SCALE, BOWL):
            q = d.joint(m.body_jntadr[m.body(name).id]).qpos
            q[:2] = (0.660, 2.200) - q[:2]
            w, x, y, z = q[3:]
            q[3:] = [-z, -y, x, w]
        place(b, LEMON, (.513, 1.200, .934))
        place(b, "tangerine_body", (.513, 1.101, .934))
    elif n == 5:
        d.joint("wheelchair_arm_r").qpos[0] = 1.62
    elif n == 10:
        place(b, "spoon_body", (4.167, 2.69, .769))
    elif n == 15:
        place(b, "walking_cane_quad_lower", (2.98652, 2.14, .098))
    elif n == 27:
        d.joint("oven_door").qpos[0] = 1.45
    elif n == 28:
        for side in ("in", "out"):
            d.joint("win_s02_n_sash_" + side).qpos[0] = .060
    elif n == 29:
        put_wheelchair_brake(m, d, "wheelchair_brake_r", False)
    elif n != 23:
        from .meals import arrange
        arrange(n, b, setup)
    mujoco.mj_forward(m, d)


def vertical(b, item, supports):
    """Measured vertical reaction including friction and dormant contacts."""
    table = contacts.table(b.model, b.data)
    i = b.model.body(item).id
    ids = [b.model.body(x).id for x in supports]
    total = 0.
    for h in np.flatnonzero(table.active & ((table.body[:, 0] == i) | (table.body[:, 1] == i))):
        a, c = table.body[h]
        if (c if a == i else a) in ids:
            total += (table.frame[h].reshape(3, 3).T @ table.force(h)[:3])[2] * (1 if c == i else -1)
    return total


class History:
    """A single conjunctive service with latched material violations."""

    def __init__(self, n, b, setup):
        self.n = n
        self.state = {"unsafe": False, "since": None, "complete": False}
        self.palm = [b.model.body(i).name for i in range(b.model.nbody)
                     if b.model.body(i).name.startswith(("p_finger", "p_metacarpal"))
                     and b.model.body(i).name.endswith(".R")]
        if n in (5, 19, 29):
            self.state["chair"] = self.x(b, CHAIR).tolist()
        if n == 24:
            self.state["setting"] = {piece+"_old_person_body": self.x(b,piece+"_old_person_body").tolist()
                                   for piece in ("mat","bowl","spoon","glass","napkin")}
        if n == 15:
            self.state["foot"] = self.x(b, "walking_cane_quad_lower").tolist()
        if n == 23:
            self.state["contents"] = deepcopy(b.sim.behaviors["pill_organizer"].s["counts"])
        self.sample(b)

    def restore(self, state):
        self.state = deepcopy(state)

    @property
    def readings(self):
        return {k: self.state[k] for k in ("complete", "unsafe")}

    @staticmethod
    def x(b, item):
        return b.data.body(item).xipos

    def supported(self, b, item, surfaces):
        weight = b.model.body(item).mass[0] * -b.model.opt.gravity[2]
        return vertical(b, item, surfaces) >= .8 * weight

    def check(self, b):
        n, s, d = self.n, self.state, b.data
        def j(key):
            return d.joint(key).qpos[0]
        def dev(key):
            return b.sim.behaviors[key].s
        if n == 1:
            a = dev("kitchen_scale")
            mass = b.model.body(LEMON).mass[0] * 1000
            expected = mass + b.model.body(BOWL).mass[0] * 1000
            ok = (a["stable"] and abs(a["grams"] - mass) <= 5 and abs(a["gross_g"] - expected) <= 6
                  and self.supported(b, LEMON, [BOWL]) and self.supported(b, BOWL, ["kitchen_scale_dial_stage"])
                  and np.linalg.norm(self.x(b, LEMON)[:2] - self.x(b, BOWL)[:2]) < .09
                  and d.body(SCALE).xmat[1] < -.6)
            return ok, a["overload"]
        if n in (5, 29):
            parked = all(j("wheelchair_brake_" + k) > .89 and j("wheelchair_shoe_" + k) > .009 for k in "lr")
            drift = np.linalg.norm(self.x(b, CHAIR) - s["chair"]) > .012
            if n == 5:
                return abs(j("wheelchair_arm_r")) < .025, drift or not parked or abs(j("wheelchair_arm_l")) > .06
            return parked, drift or j("wheelchair_brake_l") < .88
        if n == 10:
            for name in ("spoon_body", "spoon_old_person_body"):
                if mujoco.mj_name2id(b.model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
                    continue
                weight = float(b.model.body(name).mass[0]) * -b.model.opt.gravity[2]
                if (np.linalg.norm(self.x(b, name) - self.x(b, "p_wrist.R")) < .10
                        and vertical(b, name, self.palm) >= .95 * weight
                        and abs(vertical(b, name, ["table_table", "p_wrist.R"])) < .05 * weight):
                    return True, False
            return False, False
        if n == 15:
            a = dev("quad_cane")
            return (a["pin_engaged"] and a["height_idx"] == 2 and a["tilt_deg"] < 5 and
                    np.linalg.norm(self.x(b, "walking_cane_quad_lower") - s["foot"]) < .05 and
                    vertical(b,"walking_cane_quad_lower",["s02_shell"]) > 6.65), False
        if n == 23:
            a = dev("pill_organizer")
            return (a["open"]["tue"] and j("pill_organizer_tue_hinge") > 1.15,
                    any(v for k, v in a["open"].items() if k != "tue") or a["counts"] != s["contents"])
        if n == 27:
            a = dev("oven")
            return abs(j("oven_door")) < .02 and not a["door_open"], a["mode"] != "off" or a["heating"]
        if n == 28:
            return all(abs(j("win_s02_n_sash_" + k)) < .007 and
                       dev("win_s02_n_lock_" + k)["label"] == "locked" for k in ("in", "out")), False
        from .meals import endpoint
        return endpoint(self, b)

    def sample(self, b):
        ok, bad = self.check(b)
        s = self.state
        s["unsafe"] |= bool(bad)
        if ok and not s["unsafe"] and released(self, b):
            if s["since"] is None:
                s["since"] = float(b.data.time)
        else:
            s["since"] = None
        s["complete"] = bool(s["since"] is not None and b.data.time - s["since"] >= .35 - 1e-8)


def service(number):
    return partial(prepare, number), partial(History, number)
