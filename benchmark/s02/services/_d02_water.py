"""Reconcile liquid transfers at each service sample, before a dose can be replaced."""

from ._d02_controls import Released, state


class Water(Released):
    controls = {
        3: ("rc_pot_", "tap_", "north_sink_door_"),
        7: ("rc_pot_", "airpot_pump_", "stopper_airpot_"),
        8: ("rc_pot_", "rice_cooker_", "tap_"),
    }

    def baseline(self, b):
        liquid = b.sim.fields["liquid"]
        self.state.update(inlet=liquid.s["c"]["rc_pot"]["in_l"], tap=state(b, "tap")["dispensed_l"])
        return {"empty": liquid.volume("rc_pot") < 1e-8}

    def sample(self, b):
        # Keep history mutation outside check(): the release test may repeat a check.
        super().sample(b)
        self.state.update(
            inlet=b.sim.fields["liquid"].s["c"]["rc_pot"]["in_l"], tap=state(b, "tap")["dispensed_l"]
        )

    def check(self, b):
        ok, bad = super().check(b)
        liquid = b.sim.fields["liquid"]
        pot = liquid.s["c"]["rc_pot"]
        bad |= not self.state["opening"]["empty"] or any(
            k != "water" and v > 1e-8 for k, v in pot["mix"].items()
        )
        if self.n == 3:
            tap = state(b, "tap")
            inflow = pot["in_l"] - self.state["inlet"]
            tap_flow = tap["dispensed_l"] - self.state["tap"] if tap["into"] == "rc_pot" else 0.0
            bad |= abs(inflow - tap_flow) > 1e-8
        elif self.n == 7:
            press = state(b, "airpot_pump")
            bad |= (
                abs(pot["in_l"] - press["caught_l"]) > 1e-8
                or press["press_count"] > 1
                or len(press["log"]) > 1
                or press["temp_c"] >= 30
                or (press["caught_l"] > 0 and press["into"] not in ("", "rc_pot"))
            )
            ok &= (
                len(press["log"]) == 1
                and 0.068 <= press["last_dose_l"] <= 0.072
                and press["stroke_frac"] < 0.1
                and not press["flowing"]
            )
        return bool(ok), bool(bad)
