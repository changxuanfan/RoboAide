"""Support-aware counter delivery for the two water requests."""
from .kitchen import History
from .meals import POT, SINK


class MeasuredPot(History):
    def check(self, b):
        devices = b.sim.behaviors
        d = b.data
        pot = devices["rc_pot"].s
        # Same board-to-drying-rack area used for the other counter services.
        # The pot radius is under 96 mm. Keep its centre clear of the edges.
        x, y = self.x(b, POT)[:2]
        placed = (.13 < x < .53 and 1.65 < y < 2.57 and d.body(POT).xmat[8] >= .96
                  and self.supported(b, POT, ["west_carcass"]))
        if self.n == 3:
            shut = all(abs(d.joint(SINK + side).qpos[0]) < .02
                       and devices[SINK + side + "_catch"].s["latched"] for side in "lr")
            return (placed and .26 <= pot["volume_l"] <= .34 and not devices["tap"].s["flowing"]
                    and shut), b.sim.fields["liquid"].s["spilled_l"] > .002
        pump = devices["airpot_pump"].s
        return (placed and pump["locked"] and pump["sealed"] and pump["press_count"] == 1
                and pump["caught_l"] > .068 and .068 <= pot["volume_l"] <= .072
                and pot["temp_c"] < 30), pump["missed_l"] > .001 or b.sim.fields["liquid"].s["spilled_l"] > .001
