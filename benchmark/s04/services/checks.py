"""Common state for S04 service observers.

Latch material violations, require stable endpoints and persist only plain
values across restores. No procedure, grasp or waypoints are inspected.
"""

from copy import deepcopy

import numpy as np

from benchmark.services.measure import held


class Monitor:
    def __init__(self, b, setup):
        self.setup = setup
        self.state = {"readings": {"complete": False, "unsafe": False}, "start": float(b.t)}

    @property
    def readings(self):
        return self.state["readings"]

    def restore(self, state):
        self.state = deepcopy(state)

    def veto(self, condition):
        if condition:
            self.readings["unsafe"] = True

    def hold(self, b, name, ok, duration=.5):
        return held(self.state, name, ok, b.t, duration)

    def sample(self, b):
        ok = self.check(b)
        self.readings["complete"] = self.hold(b, "stable", ok) and not self.readings["unsafe"]


def device(b, name):
    return b.sim.behaviors[name].s


def panel(b):
    return device(b, "bath_call")


def lights(b):
    switches = ("main", "mirror", "path", "night", "sconce", "magnifier")
    return [bool(device(b, f"bath_{key}_switch")["on"]) for key in switches]


def hand(b, side):
    return np.array([b.model.body(i).name.startswith(("p_metacarpal", "p_finger"))
                     and b.model.body(i).name.endswith("." + side) for i in range(b.model.nbody)])


class Handoff(Monitor):
    def __init__(self, b, setup, item, side="R"):
        super().__init__(b, setup)
        self.cargo = np.arange(b.model.nbody) == b.model.body(item).id
        self.palm = hand(b, side)
        self.other = ~(self.cargo | self.palm)
        self.weight = float(b.model.body_mass[self.cargo][0] * 9.81)
        self.item = item
        self.wrist = b.model.body("p_wrist." + side).id
        self.state["wrist"] = b.data.xpos[self.wrist].tolist()

    def check(self, b):
        from benchmark.services.measure import load
        p = load(b, self.cargo, self.palm)
        self.readings["palm_N"] = p
        self.veto(np.linalg.norm(b.data.xpos[self.wrist] - self.state["wrist"]) > .02)
        if p < .7 * self.weight or p > 1.3 * self.weight:
            return False
        return abs(load(b, self.cargo, self.other)) < .05 * self.weight and np.linalg.norm(
            b.data.body(self.item).cvel[3:]) < .02
