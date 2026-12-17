"""Positive support at an actual pad, glider cup or unheated equipment recess."""
import numpy as np

from benchmark.services import measure

from .handling import Handling, prepare

__all__ = ["Station", "prepare"]


class Station(Handling):
    def initialize(self, b):
        super().initialize(b)
        self.spares = {}
        if "cart_diaper_2_body" in self.groups:
            self.spares = {b.model.body(f"cart_diaper_{k}_body").id: b.data.body(f"cart_diaper_{k}_body").xpos.copy()
                           for k in (0, 1)}

    def landing(self, b, name):
        if not super().landing(b, name):
            return False
        if name == "cart_cream_jar_body":
            return measure.upright(b, name) > .94
        if name == "bottle_spare_a_body":
            pos = measure.local(b, "bottle_warmer_housing", b.data.body(name).xpos)
            return np.linalg.norm(pos[:2]) < .03 and .025 < pos[2] < .055
        return True

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        if self.spares:
            bad |= any(np.linalg.norm(b.data.xpos[i]-start) > .04 for i, start in self.spares.items())
        return ok, bad
