"""Contact-backed transfers between an original support and a supported right hand."""

import numpy as np

from benchmark.services.measure import load, mask
from roboaide.physics import contacts
from roboaide.robots.interface import hand_geoms

from .checks import Monitor, hand
from .geometry import Bearing, bodies

ROLLS = ("f_wc_niche_0_body", "f_wc_niche_1_body")
IN_USE = "wc_roll_roll"


class Transfer:
    def __init__(self, b, name, shelf):
        self.name = name
        self.key = name.removesuffix("_body")
        self.shelf = Bearing(b, name, bodies(b.model, shelf))
        self.object = self.shelf.cargo
        self.hand = hand(b, "R")
        self.palm = self.hand & bodies(b.model, "p_metacarpal")
        self.robot = mask(b.model, *b.robot_bodies)
        geoms = hand_geoms(b.model, 'robot/', b.info['robot'])['hand']
        self.gripper = mask(b.model, *{int(b.model.geom_bodyid[g]) for g in geoms})
        if not self.gripper.any() or (self.gripper & ~self.robot).any():
            raise ValueError('Expected colliding robot hands')
        self.person = mask(b.model, *b.human)
        self.external = ~(self.object | self.hand)
        self.other = ~(self.object | self.hand | self.robot | self.shelf.support)
        self.weight = self.shelf.weight
        if not self.palm.any() or self.weight <= 0:
            raise ValueError("Missing right palm or cargo")

    def measure(self, b):
        t = contacts.table(b.model, b.data)
        p = load(b, self.object, self.hand) / self.weight
        # Both kinematic grasp bookkeeping and real contact count. Positive
        # vertical support, not opposing finger pressure, witnesses takeover.
        # A wrist, elbow, chest or foot pushing up on the object is not a handover.
        robot = b.robot.holds(self.key) or load(b, self.object, self.gripper) > 0.15 * self.weight
        touching = t.normal_between(self.object, self.robot) > 0.001 or b.robot.holds(self.key)
        shelf = load(b, self.object, self.shelf.support) > 0.15 * self.weight
        palm = t.normal_between(self.object, self.palm) > 0.001
        foreign = t.normal_between(self.object, self.other) > 0.01
        wrong = t.normal_between(self.object, self.person & ~self.hand) > 0.01
        propped = t.normal_between(self.object, self.robot & ~self.gripper) > .01
        return p, robot, touching, shelf, palm, foreign or wrong or propped

    def received(self, b, state):
        p, robot, touching, shelf, palm, wrong = self.measure(b)
        if robot:
            state["grasp"] = True
        if palm and state.get("grasp"):
            state["presented"] = True
        bad = wrong or (p > 0.15 and not state.get("grasp"))
        if not shelf and not robot and p < 0.15:
            bad = True
        # Once actually engaged, do not permit a toss or a later recovery.
        if state.get("presented") and not touching and (not palm or p < 0.15):
            bad = True
        residual = contacts.table(b.model, b.data).normal_between(self.object, self.external)
        ok = (
            state.get("presented")
            and palm
            and 0.7 <= p <= 1.3
            and not touching
            and residual < 0.05 * self.weight
            and abs(load(b, self.object, self.external)) < 0.05 * self.weight
            and np.linalg.norm(b.data.body(self.name).cvel[3:]) < 0.02
        )
        return bool(bad), bool(ok), float(p * self.weight)

    def taken(self, b, state):
        p, robot, touching, shelf, palm, wrong = self.measure(b)
        if not state.get("grasp") and p > 0.15 and palm and robot:
            state["grasp"] = True
        bad = wrong or (not state.get("grasp") and p < 0.15)
        if not robot and not shelf and p < 0.15:
            bad = True
        return bool(bad), bool(state.get("grasp") and not touching and self.shelf.supported(b))


class Offer(Monitor):
    shelf = "room_shell"
    items = ROLLS

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.pieces = [Transfer(b, n, self.shelf) for n in self.items]
        self.state["origins"] = {n: b.data.body(n).xipos.tolist() for n in self.items}
        self.state["wrist"] = b.data.body("p_wrist.R").xpos.tolist()
        self.state["transfer"] = {n: {} for n in self.items}
        self.state["selected"] = None

    def check(self, b):
        self.veto(np.linalg.norm(b.data.body("p_wrist.R").xpos - self.state["wrist"]) > 0.02)
        done = False
        for piece in self.pieces:
            n = piece.name
            bad, ok, p = piece.received(b, self.state["transfer"][n])
            self.veto(bad)
            moved = np.linalg.norm(b.data.body(n).xipos - self.state["origins"][n]) > 0.018
            if moved or self.state["transfer"][n].get("grasp"):
                if not self.state["selected"]:
                    self.state["selected"] = n
                self.veto(self.state["selected"] != n)
            if ok:
                self.readings["palm_N"] = p
                done = True
        return done and bool(self.state["selected"])


class Take(Monitor):
    def __init__(self, b, setup, item, where):
        super().__init__(b, setup)
        self.piece = Transfer(b, item, where)
        self.state["wrist"] = b.data.body("p_wrist.R").xpos.tolist()
        initial = load(b, self.piece.object, self.piece.hand)
        self.readings["opening_palm_N"] = initial
        palm = load(b, self.piece.object, self.piece.palm)
        self.readings['metacarpal_N'] = palm
        self.veto(palm <= .001)
        self.veto(not 0.7 <= initial / self.piece.weight <= 1.3)

    def returned(self, b, low, high):
        self.veto(np.linalg.norm(b.data.body("p_wrist.R").xpos - self.state["wrist"]) > 0.02)
        bad, placed = self.piece.taken(b, self.state)
        self.veto(bad)
        c = b.data.body(self.piece.name).xipos
        return bool(placed and np.all(c >= low) and np.all(c <= high))
