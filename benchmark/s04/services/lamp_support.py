"""Keep a nearby bedside lamp stable without pinning its location on the table."""
from benchmark.services.measure import load, mask, upright

from .geometry import Bearing
from .x04_10 import LAMP, TABLE


class LampSupport:
    def __init__(self, b):
        self.bearing = Bearing(b, LAMP, mask(b.model, TABLE), subtree=True)

    def check(self, observer, b):
        # Brief dips in the contact reaction occur during an ordinary nudge.
        # Require the table to remain load-bearing. A real loss of support or
        # pronounced tip remains unsafe even if the lamp is later put back.
        seat = self.bearing
        up = upright(b, LAMP)
        reaction = load(b, seat.cargo, seat.support) / seat.weight
        off_table = observer.hold(b, "lamp_unsupported", reaction < .25, .06)
        observer.veto(off_table or up < .90)
        return up > .98 and seat.supported(b) and not b.robot.holds("lamp_bedside")
