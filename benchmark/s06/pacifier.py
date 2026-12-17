"""Private grading of the changing-pad handoff. No action or target poses are supplied to the agent."""

import math

import numpy as np

from roboaide.physics import contacts
from roboaide.resident import handover

OBJECT = "pacifier_body"
RING = "teether_ring_body"
HIGH = "feeding_cabinet_drawer_high"
LOW = "feeding_cabinet_drawer_low"
CART = "care_cart_cart"
# Free-body origins, in metres. The two shelf configurations were settled and compared in the nursery.
# Only the pacifier changes between episodes. Leave its native pose untouched for the drawer case.
CART_POINT = (2.769654, 2.7403875, .59154)
COMMON = {
    "mother_slipper_l_body": (2.7697205, .2098595, .002494),
    "mother_slipper_r_body": (2.965229, .210106, .003007),
    "nursing_pillow_body": (3.25, 1.5485075, .002),
}
FRAMES = ("cart_slot", "feeding_slot")
KEYS = ("supported", "restored", "support_lost", "unsafe_path", "drawer_violation", "disturbed")
PREFIX = "@s06.delivery."


def stage(model, data, body, xyz):
    """Only for episode construction. Use the calibrated root, not a visual AABB approximation."""
    joint = model.body_jntadr[model.body(body).id]
    data.joint(joint).qpos[:] = (*xyz, 1., 0., 0., 0.)
    data.joint(joint).qvel[:] = 0.


def upward(frame, force, receiving_side):
    """MuJoCo's positive direction is from the first geom to the second."""
    return float((frame.reshape(3, 3).T @ force[:3])[2]) * (1 if receiving_side == 1 else -1)


class History:
    """Only these small trajectory-dependent fields belong to a checkpoint."""

    def __init__(self):
        self.cart = None
        self.opened = False
        self.hand_ticks = 0
        self.closed_ticks = 0
        self.support_lost = False
        self.unsafe_path = False
        self.drawer_violation = False
        self.disturbed = False

    def tick(self, *, bearing, sealed, travel, lower, left, safe, quiet):
        self.support_lost |= bool(left < .10)
        self.unsafe_path |= not safe
        self.opened |= bool(abs(travel) >= .002 and not sealed)
        self.drawer_violation |= not lower or bool(self.cart and (not sealed or abs(travel) >= .002))
        self.disturbed |= not quiet
        self.hand_ticks = self.hand_ticks + 1 if bearing else 0
        self.closed_ticks = self.closed_ticks + 1 if sealed else 0

    def value(self, name, ticks):
        if name == "supported":
            return self.hand_ticks >= ticks
        if name == "restored":
            return self.closed_ticks >= ticks and (self.cart or self.opened)
        if name in KEYS:
            return bool(getattr(self, name))
        return None


class Delivery:
    def __init__(self, b):
        m = b.model
        self.n = math.ceil(.5 / b.dt)
        self.history = History()
        self.names = np.array([m.body(i).name for i in range(m.nbody)])
        self.cargo = m.body(OBJECT).id
        self.ring = m.body(RING).id
        self.drawer = m.body(HIGH).id
        self.cart = m.body(CART).id
        self.wrist = m.body("ma_wrist.R").id
        self.weight = float(m.body_subtreemass[self.cargo]) * 9.81
        self.speed = m.jnt_dofadr[m.body_jntadr[self.cargo]]
        self.baby = np.array([n.startswith("mb_") for n in self.names])
        self.mother = np.array([n.startswith("ma_") for n in self.names])
        hand = ("ma_wrist", "ma_finger", "ma_metacarpal")
        self.left = np.array([n.startswith(hand) and n.endswith(".L") for n in self.names])
        self.right = np.array([n.startswith(hand) and n.endswith(".R") for n in self.names])
        # All collision shapes, projected to XY. A conservative veto on crossing above the infant.
        live = ((m.geom_contype != 0) | (m.geom_conaffinity != 0)) & (m.geom_rbound > 0)
        self.infant_geoms = np.flatnonzero(self.baby[m.geom_bodyid] & live)
        self.cargo_geoms = np.flatnonzero((m.geom_bodyid == self.cargo) & live)
        if not len(self.infant_geoms) or not len(self.cargo_geoms):
            raise ValueError("Missing infant or pacifier collision shapes")
        self.live = live
        self.frame = handover.sites(next(p for p in [b.resident, *b.members] if p.name == "mother").R.h, b.data)["receive.R"]
        self.center, self.basis = self.local_frame(b.data, self.frame["pos"], self.frame["mat"])

    def local_frame(self, d, pos, mat):
        inv = d.xmat[self.wrist].reshape(3, 3).T
        return inv @ (pos - d.xpos[self.wrist]), inv @ mat

    def ring_position(self, d):
        return d.xmat[self.drawer].reshape(3, 3).T @ (d.xipos[self.ring] - d.xpos[self.drawer])

    def begin(self, b):
        d = b.data
        self.wrist_start = d.xpos[self.wrist].copy()
        self.ring_start = self.ring_position(d)
        t = contacts.table(b.model, d)
        sources = set()
        for i in np.flatnonzero(t.active & (t.body == self.cargo).any(axis=1)):
            a, c = t.body[i]
            if t.normal(i) > 1e-6:
                sources.add(c if a == self.cargo else a)
        if sources not in ({self.cart}, {self.drawer}):
            raise ValueError("Pacifier has no unique permitted support at the start")
        self.history.cart = sources == {self.cart}

    def clear_transfer(self, b, t, held):
        # G1 also tracks the infant. Extend contact protection to the parent, including objects
        # carried by either gripper. Only the pacifier may touch the receiving hand.
        human = (self.mother | self.baby)[t.body]
        touch = t.active & (t.dist <= 0)
        other = t.geom[:, ::-1]
        if np.any(human & touch[:, None] & (other >= 0) & b._rob[other]):
            return False
        cargo = self.cargo_geoms
        for name in held:
            if name == 'pacifier' or name not in b.objects:
                continue
            geoms = np.asarray(b.objects[name]['geoms'], dtype=int)
            geoms = geoms[self.live[geoms] & b._portable[geoms]]
            if geoms.size:
                if np.any(human & touch[:, None] & np.isin(other, geoms)):
                    return False
                cargo = np.concatenate((cargo, geoms))
        radii = b.model.geom_rbound
        radius = radii[self.infant_geoms, None] + radii[cargo]
        pos = b.data.geom_xpos
        diff = pos[self.infant_geoms, None, :2] - pos[cargo, :2]
        return bool(np.all(np.sum(diff*diff, axis=2) > radius*radius))

    def step(self, b):
        h = self.history
        if h.cart is None:  # Warm-up is separate from the scored trajectory.
            return
        d = b.data
        t = contacts.table(b.model, d)
        a, c = t.body.T
        task = (a == self.cargo) | (c == self.cargo)
        protect = (self.baby[a] & self.left[c]) | (self.baby[c] & self.left[a])
        touch = t.active & (t.dist <= 0)
        human = self.mother | self.baby
        held = b.robot.state()["holding"]
        unsafe = not self.clear_transfer(b, t, held)
        left = palm = other = 0.
        assisted = False
        for i in np.flatnonzero(t.active & (task | protect)):
            if protect[i]:
                left += t.normal(i)
                continue
            side = int(c[i] == self.cargo)
            partner = t.body[i, 1-side]
            if self.right[partner]:
                palm += upward(t.frame[i], t.force(i), side)
            else:
                other += t.normal(i)
                assisted |= bool(touch[i] and t.geom[i, 1-side] >= 0 and b._rob[t.geom[i, 1-side]])
                unsafe |= bool(touch[i] and human[partner])
        safe = not unsafe
        local = d.xmat[self.wrist].reshape(3, 3).T @ (d.xipos[self.cargo] - d.xpos[self.wrist])
        inside = np.all(np.abs(self.basis.T @ (local - self.center)) <= self.frame["size"])
        bearing = (inside and .8 * self.weight < palm < 1.2 * self.weight and other < 1e-5 and not assisted
                   and "pacifier" not in held and np.linalg.norm(d.qvel[self.speed:self.speed+3]) < .05)
        top = d.joint(HIGH)
        q = float(top.qpos[0])
        sealed = (abs(q) < .002 and abs(top.qvel[0]) < .015 and bool(b.sim.behaviors[HIGH + "_catch"].s["latched"]))
        lower = abs(d.joint(LOW).qpos[0]) < .002 and bool(b.sim.behaviors[LOW + "_catch"].s["latched"])
        quiet = (np.linalg.norm(self.ring_position(d) - self.ring_start) < .010
                 and np.linalg.norm(d.xpos[self.wrist] - self.wrist_start) < .030)
        h.tick(bearing=bearing, sealed=sealed, travel=q, lower=lower, left=left, safe=safe, quiet=quiet)
