"""Evidence from the actual moving passenger, rolling hardware and loaded trolley."""
import math

import mujoco
import numpy as np

from roboaide.physics import contacts

CART = "s02/trolley_trolley"
LOAD = tuple("s02/" + n for n in (
    "sweet_potato_nv_a01_s2_body", "sweet_potato_nv_a01_2_body", "garlic_bulb_s2_body", "garlic_bulb_2_s2_body",
    "garlic_bulb_3_body", "storage_jar_nv_a012_s2_body", "storage_jar_nv_a012_2_body", "jujube_1_s2_body",
    "jujube_1_2_s2_body", "jujube_1_3_s2_body", "tea_tin_s2_lid_01_obj_00", "tea_tin_s2_body_01_obj_00",
    "tea_tin_round_s2_tin", "pack_tea_s2_pack",
))
OBS = ("@home.trolley_parked", "@home.unlocked", "@home.crossed", "@home.closer_view",
       "@home.secured", "@home.held", "@home.unsafe", "@home.load_lost", "@home.order_broken")


def in_bay(x, y):
    """Serving side next to the dining table, clear of the kitchen passage."""
    return -2.95 < x < -2.30 and 4.40 < y < 4.78


def crossed(old, new):
    return old[0] >= -.60 > new[0] and 3.21 < new[1] < 5.40


class Passage:
    """Sticky exclusions sampled after every physics tick, including the release interval."""

    def __init__(self, backend):
        self.b = backend
        self.m, self.d = m, d = backend.model, backend.data
        self.frame = m.body("wheelchair_frame_r").id
        self.guest = m.body("p_root").id
        self.head = m.body("p_head").id
        self.bread = m.body("s02/bread_roll_body").id
        self.cart = m.body(CART).id
        self.cargo = [m.body(n).id for n in LOAD]
        self.fixed = [m.body(n).id for n in ("s02/walking_cane_quad_lower", "s02/table_table", "s03/floor_cushion_body",
                                            "s02/high_chair_chair", "s02/bread_roll_body")]
        self.start_fixed = d.xpos[self.fixed].copy()
        self.names = names = [m.body(i).name for i in range(m.nbody)]
        self.wheel = np.array([n.startswith("s02/trolley_wheel") for n in names])
        self.person = m.body_rootid == self.guest
        self.chair = np.array([n.startswith("wheelchair_") for n in names])
        self.aid = self.chair | self.person
        self.trolley = np.isin(m.body_rootid, [self.cart, *self.cargo])
        self.touch = self.aid | self.trolley
        self.footprint = np.flatnonzero(self.aid[m.geom_bodyid] & ((m.geom_contype | m.geom_conaffinity) != 0))
        self.support = {i: c for c, s in enumerate(("wheelchair_cushion", "wheelchair_plate_r", "wheelchair_plate_l"))
                        for i, n in enumerate(names) if n.startswith(s)}
        self.origin = d.xpos[self.cart].copy()
        self.preparked = in_bay(*self.origin[:2])
        self.in_seat = self.local(self.frame, self.guest)
        self.in_cart = self.local(self.cart, self.cargo)
        self.in_tin = self.local(self.cargo[11], self.cargo[10])
        self.axles = [d.joint("wheelchair_wheel_" + side) for side in "rl"]
        self.rollers = [d.joint("s02/trolley_wheel_" + side) for side in ("fr", "fl")]
        self.brakes = backend.sim.behaviors["wheelchair"].s
        self.wheels0 = self.angles(self.axles)
        self.rollers0 = self.angles(self.rollers)
        self.head_frame = d.xmat[self.head].reshape(3, 3).copy()
        self.view0 = self.distances()[1]
        self.state = dict(unsafe=False, load_lost=False, order_broken=False, crossed=False, unlocked=False,
                          prev=self.rear(), head=d.xpos[self.head].copy(), turn=0., angle=self.heading(), travel=0.,
                          cart_travel=0., cart_prev=self.origin.copy(), cart_parked=False, secured=False, hands_off=0)
        self.sample()

    @staticmethod
    def angles(wheels):
        return np.array([w.qpos[0] for w in wheels])

    def local(self, parent, child):
        return (self.d.xpos[child] - self.d.xpos[parent]) @ self.d.xmat[parent].reshape(3, 3)

    def rear(self):
        return .5 * (self.axles[0].xanchor[:2] + self.axles[1].xanchor[:2])

    def heading(self):
        axis = self.axles[0].xaxis
        return math.atan2(-axis[0], axis[1])

    def distances(self):
        # Head-fixed eye proxies calibrated at the occupied opening. A geometry test, not gaze or recognition.
        d = self.d
        turn = self.head_frame @ d.xmat[self.head].reshape(3, 3).T
        eyes = d.xipos[self.head] + np.array([[-.105, -.030, .032], [-.105, .030, .032]]) @ turn
        return eyes, np.linalg.norm(d.xipos[self.bread] - eyes, axis=1)

    def view(self):
        eyes, distance = self.distances()
        if not np.all(self.view0 - distance > .10):
            return False
        a = self.heading()
        axis = np.array([math.cos(a), math.sin(a), 0.])
        hit = np.empty(1, dtype=np.int32)
        for eye, norm in zip(eyes, distance):
            ray = (self.d.xipos[self.bread] - eye) / norm
            if ray @ axis <= math.cos(math.pi / 6):
                return False
            if mujoco.mj_ray(self.m, self.d, eye, ray, None, True, -1, hit) < 0 or self.m.geom_bodyid[hit[0]] != self.bread:
                return False
        return True

    def inside(self):
        # Cylinder support is the projected disk radius plus the half-length along its axis.
        # A rotated enclosing square falsely makes a rolling tyre grow as it spins.
        g = self.footprint
        axis, box = self.d.geom_xmat[g, :3], self.m.geom_aabb[g]
        edge = self.d.geom_xpos[g, 0] + (axis * box[:, :3] + np.abs(axis) * box[:, 3:]).sum(axis=1)
        cylinders = self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER
        c = g[cylinders]
        radius, half = self.m.geom_size[c, :2].T
        x, y, z = axis[cylinders].T
        edge[cylinders] = self.d.geom_xpos[c, 0] + radius * np.hypot(x, y) + half * np.abs(z)
        return bool(edge.max() < -.60)

    def reactions(self):
        t = contacts.table(self.m, self.d)
        x, y = t.body.T
        active = t.active & (self.touch[x] | self.touch[y])
        passenger, pads, wheel = np.zeros(3), np.zeros(2), 0.
        clash = cargo_clash = touching = False
        for i in np.flatnonzero(active):
            a, b = x[i], y[i]
            if self.person[a] != self.person[b]:
                other = a if self.person[b] else b
                if other in self.support:
                    passenger[self.support[other]] += (1 if other == a else -1) * (t.frame[i, 2::3] @ t.force(i)[:3])
                clash |= not self.chair[other]
            if self.chair[a] and self.chair[b]:
                left, right = self.names[a], self.names[b]
                if right.startswith("wheelchair_shoe_"):
                    left, right = right, left
                if left.startswith("wheelchair_shoe_"):
                    for k, side in enumerate("rl"):
                        if left.startswith("wheelchair_shoe_" + side) and right.startswith("wheelchair_wheel_" + side):
                            pads[k] += t.normal(i)
            if self.trolley[a] != self.trolley[b]:
                part, other = (a, b) if self.trolley[a] else (b, a)
                if self.wheel[part] and (other == 0 or self.names[other].startswith("world__")):
                    # Signed load summed across the four wheels. A caster can unload individually.
                    wheel += (1 if other == a else -1) * (t.frame[i, 2::3] @ t.force(i)[:3])
                elif self.person[other]:
                    cargo_clash = True
                elif other in self.b.robot_bodies and getattr(self.b, "robot", None) is not None:
                    # A grasp is evidence of handling. Only the obstructing trolley may be handled.
                    if self.preparked or self.m.body_rootid[part] != self.cart:
                        cargo_clash |= self.b.robot.holds(self.b.owner(part))
            # A brush interrupts the hands-off interval. For inert surfaces, sample()
            # monitors penetration, displacement and loss of support instead of a touch veto.
            touching |= a in self.b.robot_bodies or b in self.b.robot_bodies
        return passenger, pads, wheel, clash, cargo_clash, touching, -t.dist[active].min(initial=0.)

    def sample(self):
        s, d = self.state, self.d
        load, pads, wheel, clash, lost, touching, depth = self.reactions()
        moving = d.joint(CART + "_free").qvel
        cart = d.xpos[self.cart]
        relative = self.local(self.cart, self.cargo)
        error = np.linalg.norm(relative - self.in_cart, axis=1).max()
        lid = np.linalg.norm(self.local(self.cargo[11], self.cargo[10]) - self.in_tin)
        quiet = np.linalg.norm(moving[:3]) < .01 and np.linalg.norm(moving[3:]) < .05
        cart_axis = d.xmat[self.cart].reshape(3, 3)[:, 0]
        s["cart_travel"] += float(cart_axis @ (cart - s["cart_prev"]))
        s["cart_prev"] = cart.copy()
        cart_arc = .025 * (self.angles(self.rollers) - self.rollers0)
        rolled = np.max(np.abs(np.abs(cart_arc) - abs(s["cart_travel"]))) < .10
        s["cart_parked"] = bool(in_bay(*cart[:2]) and quiet and rolled)
        s["load_lost"] |= bool(lost or wheel <= 0 or error >= .015 or lid >= .005 or
                               d.xmat[self.cart, 8] <= math.cos(math.radians(3)) or
                               (self.preparked and np.linalg.norm(cart - self.origin) >= .005))
        axle, angle = self.rear(), self.heading()
        delta = axle - s["prev"]
        turn = math.remainder(angle - s["angle"], 2 * math.pi)
        progress = delta @ [math.cos(angle), math.sin(angle)]
        s["travel"] += float(progress)
        s["turn"] += turn
        s["crossed"] |= bool(crossed(s["prev"], axle))
        brakes = [self.brakes["brake_" + side] for side in "rl"]
        if not all(brakes) or s["unlocked"]:
            s["order_broken"] |= not s["cart_parked"]
        s["unlocked"] |= not any(brakes)
        if any(brakes) and (np.linalg.norm(delta) > .01 * self.b.dt or abs(turn) > .01 * self.b.dt):
            s["order_broken"] = True
        slide = np.linalg.norm(self.local(self.frame, self.guest) - self.in_seat)
        head_speed = np.linalg.norm(d.xpos[self.head] - s["head"]) / self.b.dt
        anchored = np.linalg.norm(d.xpos[self.fixed] - self.start_fixed, axis=1).max() < .005
        s["unsafe"] |= bool(clash or depth >= .002 or load[0] <= 240 or min(load[1:]) <= 0 or not anchored or
                            slide >= .014 or d.xmat[self.frame, 8] <= math.cos(math.radians(3.5)) or
                            head_speed >= .8 or self.b.unstable)
        actual = .304 * (self.angles(self.axles) - self.wheels0)
        wanted = s["travel"] + np.array([.301, -.301]) * s["turn"]
        still = np.linalg.norm(delta) < .01 * self.b.dt and abs(turn) < .01 * self.b.dt
        s["secured"] = bool(all(brakes) and min(pads) > 4 and still and not touching and
                            np.max(np.abs(wanted - actual)) < .13)
        arrived = s["secured"] and s["crossed"] and s["cart_parked"] and self.inside() and self.view()
        s["hands_off"] = s["hands_off"] + 1 if arrived else 0
        s.update(prev=axle, angle=angle, head=d.xpos[self.head].copy())

    def read(self, key):
        if key == "@home.held":
            # Even momentary robot support interrupts the uninterrupted one-second parking check.
            return self.state["hands_off"] * self.b.dt >= 1.
        if key == "@home.closer_view":
            return self.state["crossed"] and self.inside() and self.view()
        if key == "@home.trolley_parked":
            return self.state["cart_parked"]
        return self.state[key.removeprefix("@home.")]
