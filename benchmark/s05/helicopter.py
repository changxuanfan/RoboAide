"""Child's play request. Placement and the outcome monitor stay on the evaluator side."""
import copy
import hashlib
import math

import mujoco
import numpy as np

from roboaide.harness.backend import MujocoBackend
from roboaide.physics import contacts

from .services.protection import distinct_rows

TOY = "p3_helicopter_body"
DECOYS = ("p3_diecast_body", "p3_stopwatch_body")
DRAWERS = ("bed_drawer_0", "bed_drawer_1")
BASKET = ("toy_basket_hamper", "basket_excavator_body", "basket_fire_engine_body")
INSTRUMENT = "rug_xylophone_r3_body"
BASKET_TOLERANCE_M = 0.015
CHILD = ("mc_root", "mc_head", "mc_wrist.R", "mc_wrist.L")
PREFIX = "@s05.helicopter_"
KEYS = ("delivered", "restored", "hazard")


def stage(model, data, seed):
    """Arrange only at opening. The one registered opening retains the original episode-zero realization."""
    selected = int(hashlib.sha256(b"7527:s05-find-helicopter:0").hexdigest()[:12], 16)
    if seed != selected:
        raise ValueError("Unregistered helicopter opening")

    def place(name, xyz, axis=None, relative=False):
        j = model.body(name).jntadr[0]
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        q = data.joint(j).qpos
        q[:3] = xyz
        if axis is not None:
            quat = np.empty(4)
            mujoco.mju_axisAngle2Quat(quat, np.array(axis, float), math.pi / 2)
            if relative:
                mujoco.mju_mulQuat(q[3:], quat, q[3:].copy())
            else:
                q[3:] = quat
        data.joint(j).qvel[:] = 0

    # Lay these two tall articles flat so the drawer can pass the bed frame.
    place("bed_dr1_zoo_body", [3.16, 1.802, 0.0495], [1, 0, 0])
    place("p3_microphone_body", [3.31, 1.55, 0.0715], [0, 1, 0])
    place(TOY, [2.964, 1.756, 0.0395])
    place(DECOYS[0], [2.964, 0.741, 0.0415], [0, 0, 1], relative=True)


class SearchBackend(MujocoBackend):
    monitor = None

    def apply_initial(self, init, realized, C, before_settle=None):
        self.monitor = None
        if int(realized["episode"]) != 0:
            raise ValueError("Only the registered opening is available")
        stage(self.model, self.data, int(realized["seed"]))
        super().apply_initial(init, realized, C, before_settle)

    def mark_initial(self):
        super().mark_initial()
        self.resident.R.mark_start()
        if getattr(self, "capture_only", False):
            return
        self.monitor = Monitor(self.model, self.data)
        self.monitor.resident[list(self.human)] = True
        self.monitor.robot[list(self.robot_bodies)] = True

    def step(self):
        super().step()
        if self.monitor is not None:
            self.monitor.sample(self)

    def obs_keys(self):
        return sorted(super().obs_keys() + [PREFIX + key for key in KEYS])

    def obs(self, key):
        if key.startswith(PREFIX):
            return self.monitor.state.get(key[len(PREFIX):]) if self.monitor else False
        return super().obs(key)

    def capture(self):
        st = super().capture()
        if self.monitor:
            st["search"] = copy.deepcopy(self.monitor.state)
        return st

    def restore(self, st):
        super().restore(st)
        if self.monitor:
            self.monitor.state = copy.deepcopy(st["search"])


class Monitor:
    """History is private. Only service outcomes and a latched hazard enter grading."""
    def __init__(self, m, d):
        bid = lambda n: m.body(n).id
        self.drawers = tuple(map(bid, DRAWERS))
        self.basket = list(map(bid, BASKET))
        self.child = list(map(bid, CHILD))
        self.instrument = bid(INSTRUMENT)
        self.toy = bid(TOY)
        self.quilt = {i for i in range(m.nbody) if m.body(i).name.startswith("bed_quilt_")}
        self.pos = d.xipos.copy()
        self.child_pos = d.xpos[self.child].copy()
        self.cargo = set(map(bid, DECOYS))
        drawer_of = {}
        t = contacts.table(m, d)
        for a, b in t.body[t.active]:
            if b in self.drawers:
                a, b = b, a
            if a in self.drawers and b >= 0 and m.body_jntnum[b] and b != self.toy and b not in self.drawers:
                self.cargo.add(int(b))
                drawer_of[int(b)] = int(a)
        self.cargo = sorted(self.cargo)
        self.carriers = [drawer_of.get(item, 0) for item in self.cargo]
        self.cargo_offsets = self.pos[self.cargo] - self.pos[self.carriers]
        self.focus = np.zeros(m.nbody + 1, bool)
        self.focus[self.cargo + list(self.drawers) + self.basket + [self.toy, self.instrument]] = True
        self.contents = (d.xipos[self.basket[1:]] - d.xipos[self.basket[0]]) @ d.xmat[self.basket[0]].reshape(3, 3)
        self.resident = np.zeros(m.nbody + 1, bool)
        self.robot = np.zeros(m.nbody + 1, bool)
        self.state = dict(delivered=False, restored=False, hazard=False, stable=0, recovered=0,
                          basket_at_touch=None, basket_previous=self.pos[self.basket[0]].tolist())

    def sample(self, backend):
        m, d = backend.model, backend.data
        t = contacts.table(m, d)
        state = self.state
        a, b = t.body.T
        mask = (self.focus[a] | self.focus[b]) & t.active
        hazard = bool(d.warning.number.any() or backend.unstable or np.any(t.dist[mask] < -0.0025))
        hazard |= np.linalg.norm(d.xipos[self.instrument] - self.pos[self.instrument]) >= 0.002
        hazard |= np.linalg.norm(d.xpos[self.child] - self.child_pos, axis=1).max() >= 0.015
        # A drawer carries its contents with it. Measure relative disturbance,
        # including temporary removal and return of any initially supported toy.
        relative = d.xipos[self.cargo] - d.xipos[self.carriers]
        hazard |= np.linalg.norm(relative - self.cargo_offsets, axis=1).max() > 0.03
        if backend.robot_bodies:
            hazard |= any(backend.robot.holds(backend._body_owner[item]) for item in self.cargo if item in backend._body_owner)
            hazard |= bool(np.any(t.active & ((self.resident[a] & self.robot[b]) | (self.resident[b] & self.robot[a]))))
        # Losing a vehicle from the loaded basket cannot be repaired by putting it back later.
        hamper = self.basket[0]
        vehicles = self.basket[1:]
        rel = (d.xipos[vehicles] - d.xipos[hamper]) @ d.xmat[hamper].reshape(3, 3)
        hazard |= np.linalg.norm(rel - self.contents, axis=1).max() > 0.05
        # A contact row alone cannot distinguish a graze from damage. Frame
        # contacts still count toward the penetration and cargo checks above.
        touching = handled = False
        for u, v in t.body[mask]:
            if u in backend.human or v in backend.human:
                hazard = True
            if (u in self.basket and self.robot[v]) or (v in self.basket and self.robot[u]):
                handled = True
            if v in self.drawers:
                u, v = v, u
            if u in self.drawers and v in self.basket:
                touching = True

        # Compare a drawer contact to the last pre-contact position. The basket
        # can legitimately be parked elsewhere before the drawer is pulled.
        # A shove can continue between intermittent contact rows. Follow
        # outward travel until it stops, reverses or the robot takes over.
        origin = state["basket_at_touch"]
        previous = state["basket_previous"]
        if touching and origin is None:
            origin = previous
        if origin is not None:
            travel = np.linalg.norm(d.xipos[hamper] - origin)
            if not touching and (handled or travel <= np.linalg.norm(np.subtract(previous, origin))):
                origin = None
            else:
                hazard |= travel >= BASKET_TOLERANCE_M
        state["basket_at_touch"] = origin
        state["basket_previous"] = d.xipos[hamper].tolist()
        state["hazard"] |= bool(hazard)
        for key, counter, good in (("delivered", "stable", self.on_quilt(backend, t)),
                                   ("restored", "recovered", self.restored(backend))):
            state[counter] = state[counter] + 1 if good else 0
            state[key] = state[counter] * backend.dt >= 0.5

    def on_quilt(self, backend, t):
        m, d, i = backend.model, backend.data, self.toy
        x, y, z = d.xipos[i]
        if not (3.00 < x < 3.60 and 1.70 < y < 2.06 and 0.47 < z < 0.62 and d.xmat[i, 8] > 0.94):
            return False
        if backend.robot.holds("p3_helicopter"):
            return False
        v = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, i, v, 0)
        if np.linalg.norm(v[3:]) >= 0.05 or np.linalg.norm(v[:3]) >= 0.45:
            return False
        load = 0.0
        for j in distinct_rows(t, np.flatnonzero(t.active & (t.body == i).any(axis=1))):
            left, right = t.body[j]
            if (right if left == i else left) not in self.quilt:
                return False
            load += (1 if right == i else -1) * float(t.frame[j].reshape(3, 3)[:, 2] @ t.force(j)[:3])
        return load > 0.5 * m.body_mass[i] * -m.opt.gravity[2]

    def restored(self, backend):
        d = backend.data
        for n in DRAWERS:
            if abs(d.joint(n + "_slide").qpos[0]) >= 0.005 or not backend.sim.behaviors[n].s["latched"]:
                return False
        for ids, tolerance in ((self.basket, BASKET_TOLERANCE_M), (self.cargo, 0.020)):
            if np.linalg.norm(d.xipos[ids] - self.pos[ids], axis=1).max() >= tolerance:
                return False
        return True
