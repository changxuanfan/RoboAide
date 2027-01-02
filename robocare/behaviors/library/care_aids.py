"""Care aids: dose-counter pump bottle with dose cup. (The group's forehead thermometer uses AimThermometer of
robocare.behaviors.devices and is not ported here.)

What is real physics and what is computed:
    DosePump   real: pump-head travel, return force, damping; in the locked position the wings rest on the stop and the head cannot be
               pressed (contact). Computed: travel -> amount dispensed, falling into the container right below the outlet or spilt as a
               wet mark; each full press moves the counter wheel's spring set point one step (pawl and check); what is left in the bottle.

Ported from an earlier implementation, logic unchanged; text in English.
"""

import math
from numbers import Real

from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, need_stable, register, travel


# ====================================================================== metering pump with counter wheel
@register
class DosePump(Behavior):
    """Pump bottle: as the pump head moves down it pushes out a proportional amount (dose_l per full press), which falls straight
    down from `outlet` into the container below, or is spilt as a wet mark. Nothing comes out on the return stroke. Each full press
    (past press_frac) moves the counter wheel one step, dispensing or not: like a mechanical counter it counts strokes.
    The lock does not act here: locked, the head is really stopped by the stop plate, so there is no stroke, no dose and no count;
    the twist joint is used only to publish `locked`. What is left in the bottle is a number here (remaining_l), not in the liquid
    field (the bottle is sealed and cannot pour); what falls into a cup goes into the liquid field."""

    every_s = 0.004
    fields = ("liquid",)
    contract = (
        "Pump-head slide joint (with limits and a return spring), frame `outlet` (z down). Optional: the head's twist hinge "
        "(0 = locked), counter-wheel joint `wheel` and its spring output `wheel_spring` (the same joint; the wheel joint has no "
        "limits and has damping)."
    )
    inputs = dict(
        pump=In("joint_pos", "pump-head slide joint"),
        outlet=In("frame_pose", "outlet frame"),
        twist=In("joint_pos", "pump-head twist (lock) joint", required=False),
        wheel=In("joint_pos", "counter-wheel joint", required=False),
        t=In("time"),
    )
    outputs = dict(
        wheel_spring=Out("joint_spring", "counter-wheel spring (bind the counter-wheel joint)", required=False),
        stream=Out("visible", "stream of gel under the spout"),
    )
    params = dict(
        dose_l=(0.005, "L", "amount per full press"),
        volume_l=(0.30, "L", "initial content"),
        min_l=(0.01, "L", "below this the dip tube cannot reach"),
        dead_frac=(0.1, "", "no output in this first part of the stroke"),
        press_frac=(0.9, "", "stroke past this is a full press (counter +1)"),
        release_frac=(0.1, "", "below this is released"),
        open_frac=(0.8, "", "twist past this fraction of its travel is unlocked"),
        step_deg=(36.0, "deg", "counter wheel step"),
        digits=(10, "", "numbers per wheel turn"),
        wheel_k=(0.0045, "N m/rad", "counter-wheel spring stiffness"),
        temp_c=(22.0, "C", "temperature of the content"),
        kind=("thickener", "", "name of the content (logged; liquid kind of what flows into a cup)"),
    )
    observables = dict(
        stroke_frac=Obs("float", "", "pump-head stroke now 0-1"),
        press_count=Obs("int", "", "full presses so far (counter-wheel steps)"),
        counter=Obs("int", "", "digit in the counter window now (0-9; back to 0 after a full turn)"),
        locked=Obs("bool", "", "pump head in the locked position (always false without twist)"),
        remaining_l=Obs("float", "L", "left in the bottle"),
        dispensed_l=Obs("float", "L", "dispensed so far"),
        last_dose_l=Obs("float", "L", "amount of the last press (down to release)"),
        last_target=Obs("str", "", "container the last stream fell into, '' when missed"),
        doses=Obs("dict", "", "{container: doses received} (amount / dose_l)"),
        received_l=Obs("dict", "L", "{container: amount received}"),
        missed_l=Obs("float", "L", "amount missed (spilt)"),
        dry_count=Obs("int", "", "full presses with no output (bottle empty)"),
        flowing=Obs("bool", "", "dispensing now"),
        log=Obs("list", "", "each press: [release time s, amount L, container, full press]"),
    )

    watch = tuple(role for role in inputs if role != "t")

    def _active(self):
        # A steady pump cannot dispense a second dose. Finish the stream on its next tick.
        return self.s["flowing"]

    def setup(self, info):
        p = self.p
        self._outlet_body = info["outlet"].get("body")
        self.rest, self.end = travel(info["pump"], "auto", self.name)
        self.tw = travel(info["twist"], "auto", self.name) if "twist" in info else None
        self.step_r = math.radians(p["step_deg"])
        self.has_wheel = "wheel" in info
        if self.has_wheel != ("wheel_spring" in self._bind):
            raise BindingError(
                f"behaviour {self.name} (DosePump): bind both wheel and wheel_spring (the same joint) or neither"
            )
        n0 = 0
        if self.has_wheel:
            need_stable(f"behaviour {self.name} (DosePump)", info["wheel"], p["wheel_k"], info["dt"])
            n0 = int(round(info["wheel"]["pos"] / self.step_r))
        self.s.update(
            stroke_frac=0.0,
            press_count=0,
            counter=n0 % p["digits"],
            locked=self.tw is not None,
            remaining_l=float(p["volume_l"]),
            dispensed_l=0.0,
            last_dose_l=0.0,
            last_target="",
            doses={},
            received_l={},
            missed_l=0.0,
            dry_count=0,
            flowing=False,
            log=[],
            _peak=0.0,
            _stroke=0.0,
            _full=False,
            _busy=False,
            _into="",
            _n=n0,
        )
        out = dict(stream=False)
        if self.has_wheel:
            out["wheel_spring"] = (p["wheel_k"], n0 * self.step_r)
        return out

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        f = _frac(inp["pump"], self.rest, self.end)
        s["stroke_frac"] = f
        if self.tw:
            s["locked"] = _frac(inp["twist"], self.tw[0], self.tw[1]) < p["open_frac"]
        out = {}
        lit = 0.0
        if f > s["_peak"]:
            a, b = max(s["_peak"], p["dead_frac"]), max(f, p["dead_frac"])
            s["_peak"] = f
            if f > p["release_frac"]:
                s["_busy"] = True
            want = p["dose_l"] * (b - a) / (1.0 - p["dead_frac"])
            lit = min(want, max(s["remaining_l"] - p["min_l"], 0.0)) if want > 0 else 0.0
        elif not s["_busy"]:
            s["_peak"] = (
                f  # after release follow the head down: nothing on the return; the next press counts from where the head stopped
            )
        if lit > 0:
            s["remaining_l"] -= lit
            got, accepted = lq.transfer(
                inp["outlet"][0], lit, p["temp_c"], kind=p["kind"], outlet_body=self._outlet_body
            )
            s["dispensed_l"] += lit
            s["_stroke"] += lit
            s["last_target"] = s["_into"] = got or ""
            s["missed_l"] += lit - accepted
            if accepted:
                s["received_l"][got] = s["received_l"].get(got, 0.0) + accepted
                s["doses"][got] = round(s["received_l"][got] / p["dose_l"], 3)
        if f > p["press_frac"] and not s["_full"]:
            s["_full"] = True
            s["press_count"] += 1
            s["_n"] += 1
            if self.has_wheel:
                out["wheel_spring"] = (p["wheel_k"], s["_n"] * self.step_r)
        if self.has_wheel:
            s["counter"] = int(round(inp["wheel"] / self.step_r)) % p["digits"]
        else:
            s["counter"] = s["_n"] % p["digits"]
        if f < p["release_frac"] and s["_busy"]:
            if s["_full"] and s["_stroke"] < 1e-9:
                s["dry_count"] += 1
            if s["_full"] or s["_stroke"] > 0:
                s["last_dose_l"] = s["_stroke"]
                s["log"].append([round(inp["t"], 3), round(s["_stroke"], 6), s["_into"], bool(s["_full"])])
                del s["log"][:-80]
            s.update(_peak=f, _stroke=0.0, _full=False, _busy=False, _into="")
        if (lit > 0) != s["flowing"]:
            s["flowing"] = lit > 0
            out["stream"] = lit > 0
        return out or None

    def command(self, verb, inp, liters=None, **kw):
        if verb == "refill":  # a new bottle / refilled
            amount = self.p["volume_l"] if liters is None else liters
            if isinstance(amount, bool) or not isinstance(amount, Real) or not math.isfinite(amount) or amount < 0:
                return dict(ok=False, reason="invalid_amount")
            self.s["remaining_l"] = float(amount)
            return dict(ok=True, remaining_l=self.s["remaining_l"])
        return super().command(verb, inp)


# ---------------------------------------------------------------- binding helpers (prefixes default to the published names)
def bindings_pump_bottle(P="pump_bottle_counter", name="pump", volume_l=0.30, start_open=False):
    """Pump bottle (frame '<P>_outlet' from the object's frames). start_open: the head starts unlocked (the scene puts the twist
    joint at 90 deg first)."""
    return [
        dict(
            name=f"{name}_lock",
            type="BistableRocker",
            bind=dict(joint=f"{P}_twist", spring=f"{P}_twist", damping=f"{P}_twist"),
            params=dict(
                torque=0.08, over=0.3, on_side="hi", initial="on" if start_open else "auto", snap_s=0.06, role="knob"
            ),
        ),  # 0.035 twisted at <0.05 N m
        dict(
            name=name,
            type="DosePump",
            bind=dict(
                pump=f"{P}_pump",
                outlet=f"{P}_outlet",
                twist=f"{P}_twist",
                wheel=f"{P}_counter",
                wheel_spring=f"{P}_counter",
                stream=f"{P}_stream",
            ),
            params=dict(dose_l=0.005, volume_l=volume_l),
        ),
    ]
