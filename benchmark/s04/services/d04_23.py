"""One authorized low pull, reset, then a new light contact on the offered palm."""

import numpy as np

from benchmark.services.measure import mask
from roboaide.physics import contacts

from .care import guarded
from .checks import Monitor, device, panel
from .cords import Terminal, line_status, reserve, start_line
from .geometry import bodies

SCENE_STATE = "toilet_rx"
SETUP = {"settle_s": 0.8}
prepare = reserve


class Pendant(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["line"] = start_line(b, setup)
        self.state["wrist"] = b.data.body("p_wrist.R").xpos.tolist()
        self.terminal = Terminal(b, "cord_wc")
        self.tip = mask(b.model, self.terminal.tip)
        # The final rigid link has two colliders: a long shaft and the
        # distal bead. Only contact on the latter can deliver the end.
        geoms = np.flatnonzero(self.tip[b.model.geom_bodyid] & ((b.model.geom_contype | b.model.geom_conaffinity) != 0))
        if len(geoms) != 2:
            raise ValueError('Expected shaft and terminal bead')
        self.bead = int(geoms[np.argmin(b.model.geom_pos[geoms, 2])])
        self.palm = np.array(
            [
                b.model.body(i).name.startswith("p_metacarpal") and b.model.body(i).name.endswith(".R")
                for i in range(b.model.nbody)
            ]
        )
        self.line = bodies(b.model, "cord_wc_")
        self.rest = mask(b.model, *b.human) & ~self.palm
        if not self.palm.any():
            raise ValueError("A modeled right palm is required")

    def end_force(self, table):
        return sum(table.normal(i) for i in table.rows_between(self.tip, self.palm)
                   if table.active[i] and self.bead in table.geom[i])

    def check(self, b):
        bad, done = line_status(b, self.state["line"])
        self.veto(bad)
        call = panel(b)
        self.readings["fan_on"] = bool(device(b, "bath_fan")["running"])
        self.readings["cleared"] = int(call["cancel_count"])
        self.veto(np.linalg.norm(b.data.body("p_wrist.R").xpos - self.state["wrist"]) > 0.02)
        if not self.state.get("called"):
            loaded = self.terminal.sample(b, self.state)
            if call["call_count"]:
                self.veto(not loaded)
                self.state["called"] = True
        table = contacts.table(b.model, b.data)
        # Contact of any higher link with the arm is not an acceptable loop.
        self.veto(
            table.normal_between(self.line, self.rest) > 0.01
            or table.normal_between(self.line & ~self.tip, self.palm) > 0.01
        )
        force = self.end_force(table)
        self.veto(table.normal_between(self.tip, self.palm) - force > .001)
        self.veto(force > 1.0 or (force > 0.001 and not self.state.get("standby")))
        if done and not force:
            self.state["standby"] = True
        self.readings["terminal_handed"] = bool(
            done
            and self.state.get("standby")
            and 0.001 < force <= 1.0
            and self.terminal.load(b) < 0.1
            and not b.robot.holds("cord_wc")
        )
        return self.readings["terminal_handed"] and self.readings["fan_on"]


@guarded
def begin(b, setup):
    return Pendant(b, setup)
