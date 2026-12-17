"""Separate the two batches of clean bowls."""
import mujoco

from ._d02_table import Table
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(17)


class Dishwasher(History):
    """Reject crossing a closed front even if the rack is subsequently restored."""

    def __init__(self, n, backend, setup):
        model = backend.model
        self.panels = tuple(model.geom(f"dishwasher_door_prim{i}").id for i in range(2))
        bars = []
        for name in ("dishwasher_rack_up", "dishwasher_rack_low"):
            rack = model.body(name).id
            first = int(model.body_geomadr[rack])
            bars.extend(i for i in range(first, first + int(model.body_geomnum[rack]))
                        if model.geom_contype[i] or model.geom_conaffinity[i])
        self.bars = tuple(bars)
        super().__init__(17, backend, setup)

    def check(self, b):
        ok, unsafe = super().check(b)
        # These sibling pairs have no native contact response on this release.
        # A 2 mm geometric tolerance admits ordinary sub-mm compliant contacts.
        crossed = any(mujoco.mj_geomDistance(b.model, b.data, panel, bar, .003, None) < -.002
                      for panel in self.panels for bar in self.bars)
        return ok, unsafe or crossed


class Request(Table, Dishwasher):
    pass


def begin(backend, setup):
    return Request(17, backend, setup)
