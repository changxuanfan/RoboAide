"""Footprint and unsupported rest of the unoccupied shower stool."""

import numpy as np

from benchmark.services.measure import mask, upright

from .geometry import Bearing, bounds, collider_bounds

STOOL = "shower_stool_stool"


class Tile:
    def __init__(self, b):
        self.bearing = Bearing(b, STOOL, mask(b.model, 0))
        self.shape = collider_bounds(b, STOOL)

    def parked(self, b):
        c = b.data.body(STOOL)
        x, y, _ = c.xipos
        if not (
            0.46 < x < 1.18
            and 1.25 < y < 2.05
            and upright(b, STOOL) > 0.97
            and np.linalg.norm(c.cvel[:3]) < 0.15
            and not b.robot.holds("shower_stool")
        ):
            return False
        # Full collider hull, not just centre, clear of the long drain
        # (x=.07 +/- .035) and east door. Require actual floor bearing.
        lo, hi = bounds(b, self.shape)
        return bool(lo[0] > 0.105 and hi[0] < 1.55 and self.bearing.supported(b))
