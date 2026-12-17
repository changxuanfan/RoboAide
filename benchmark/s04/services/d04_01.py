"""Determine whether the marked water level holds without supply."""

from benchmark.services.measure import joint

from .care import guarded
from .checks import Monitor, device

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}


class Basin(Monitor):
    def check(self, b):
        water = device(b, "vanity_basin")
        soap = device(b, "pump_counter")
        self.veto(soap["dispensed_l"] > 0 or bool(b.sim.fields["liquid"].floor_patches()))
        test = (water["sealed"] and water["at_mark"] and not water["tap_open"] and water["flow_lps"] == 0)
        self.veto(abs(joint(b, "wash_soap_twist")) > .06 or joint(b, "wash_soap_press") > .001)
        # A renewed inflow or a top-up while measuring invalidates that
        # interval. Measure the actual charge too, not just the mark switch.
        if not test:
            self.state.pop("charge", None)
        elif abs(water["volume_l"] - self.state.setdefault("charge", water["volume_l"])) > .001:
            self.state.pop("at_mark", None)
            self.state["charge"] = water["volume_l"]
        self.veto(self.state.get("retained") and (water["tap_open"] or water["flow_lps"] > 0))
        if self.hold(b, "at_mark", test, 5.):
            self.state["retained"] = True
        self.readings["volume_l"] = float(water["volume_l"])
        self.readings["retained"] = bool(self.state.get("retained"))
        return (self.readings["retained"] and water["volume_l"] < .01 and not water["sealed"]
                and not water["tap_open"] and water["flow_lps"] == 0 and not soap["locked"])


@guarded
def begin(backend, setup):
    return Basin(backend, setup)
