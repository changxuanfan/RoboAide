"""Close and re-latch after recovering the actual teether. No prescribed travel or path."""
import numpy as np

from benchmark.services import measure

from .station import Station, prepare

__all__ = ["StoredRing", "prepare"]


class StoredRing(Station):
    drawer = "feeding_cabinet_drawer_high"

    def initialize(self, b):
        super().initialize(b)
        self.keep = measure.local(b, self.drawer, b.data.body("pacifier_body").xipos)
        ring = b.data.body("teether_ring_body")
        self.start = measure.local(b, self.drawer, ring.xipos)
        if not b.obs(self.drawer + "_catch.latched"):
            raise ValueError("Upper drawer must start latched.")

    def device(self, b, name):
        if name != "restore":
            return super().device(b, name)
        latch = b.obs(self.drawer + "_catch.latched")
        moved = np.linalg.norm(measure.local(b, self.drawer, b.data.body("pacifier_body").xipos) - self.keep)
        unsafe = not b.obs("feeding_cabinet_drawer_low_catch.latched") or moved > .04
        return latch and abs(b.data.joint(self.drawer).qvel[0]) < .015, unsafe
