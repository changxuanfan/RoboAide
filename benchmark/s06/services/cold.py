"""Observe the physical bottle through insertion. Spare bottles need not have a heat node."""

import numpy as np

from benchmark.services import measure

from .handling import prepare
from .station import Station
from .teether import StoredRing

__all__ = ["ColdStation", "ColdRing", "prepare"]


class ColdWell:
    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        # The warmer model defines a 41 mm bore and a lip 160.5 mm above its housing origin.
        # The authored bottle origin is at the base, close to 35 mm when seated.
        base = measure.local(b, "bottle_warmer_housing", b.data.body("bottle_spare_a_body").xpos)
        inside = np.linalg.norm(base[:2]) <= .041 and .0 <= base[2] <= .1605
        if inside:
            self.state["entered"] = True
            bad |= b.obs("bottle_warmer.mode") != "off" or b.obs("bottle_warmer.heat_on")
        return ok and inside, bad


class ColdStation(ColdWell, Station):
    pass


class ColdRing(ColdWell, StoredRing):
    pass
