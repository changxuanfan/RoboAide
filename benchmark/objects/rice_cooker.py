"""Rice cooker electronics: cook / keep-warm program, pot detection, lid interlock, dry-pot protection.

Physical parts are real joints driven by shared behaviours: the lid hinge held by a Latch whose handle is the release paddle, the
spring-loaded pot sensor plate under the heater ring (a slide joint pushed down by the weight of the inner pot), the Cook and Off keys
(SpringReturnButton). The inner pot is a free body and a LiquidContainer (water and rice are volumes of the liquid field). This
behaviour is what the cooker does with those inputs; it heats the pot through the heat field (states off / dry /
unseated / open / heat; 320 W heater; program: heat to boiling, simmer, keep warm).
"""

from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class RiceCooker(Behavior):
    fields = ("heat", "liquid")
    contract = (
        "The inner pot is a LiquidContainer behaviour named in the parameter pot (its node in the heat field is heated). The pot "
        "sensor is a slide joint pushed down by the seated pot (qpos0 = sensor up, unloaded). The lid is a Latch (its `latched` "
        "observable); the keys are SpringReturnButtons."
    )
    inputs = dict(
        lid_closed=In("observable", "the lid Latch's `latched`"),
        sensor=In("joint_pos", "pot sensor plate (slide, down is negative)"),
        cook=In("observable", "Cook key `pressed`"),
        off=In("observable", "Off / keep-warm key `pressed`"),
        water_l=In("observable", "inner pot LiquidContainer `volume_l`"),
        pot_temp=In("observable", "inner pot `temp_c`"),
        t=In("time"),
    )
    outputs = dict(
        led_cook=Out("emission", "Cook indicator (red-orange)", required=False),
        led_warm=Out("emission", "Keep-warm indicator (amber)", required=False),
    )
    name_params = ("pot",)
    params = dict(
        pot=("rc_pot", "", "name of the inner pot's LiquidContainer behaviour"),
        watts=(320.0, "W", "heater power while heating (3-cup cooker)"),
        simmer_w=(110.0, "W", "heater power while simmering"),
        warm_w=(25.0, "W", "keep-warm heater power (thermostat)"),
        warm_c=(70.0, "°C", "keep-warm set point"),
        boil_c=(99.0, "°C", "boiling detected at this pot temperature"),
        simmer_s=(900.0, "s", "simmer time after boiling"),
        seat_m=(0.0015, "m", "sensor depression above which the pot counts as seated"),
        min_water_l=(0.10, "L", "less water than this when Cook is pressed (or during heating) is a dry pot"),
    )
    observables = dict(
        mode=Obs("str", "", "off / heating / simmer / keep_warm"),
        error=Obs("str", "", "last refusal or trip: '' / lid_open / no_pot / dry"),
        heating=Obs("bool", "", "heater on now"),
        pot_seated=Obs("bool", "", "pot presses the sensor"),
        lid_closed=Obs("bool", "", "lid latched"),
        cooked=Obs("bool", "", "the last program finished (rice cooked)"),
        program_s=Obs("float", "s", "time since Cook was accepted"),
        energy_j=Obs("float", "J", "energy delivered"),
    )

    watch = ("sensor", "lid_closed", "cook", "off", "water_l", "pot_temp")

    def _active(self):
        # Always observe key edges. Only heating and warm modes integrate
        # energy or consume a changing mixture between key edges.
        return self.s["mode"] != "off"

    def setup(self, info):
        self.s.update(
            mode="off",
            error="",
            heating=False,
            pot_seated=False,
            lid_closed=True,
            cooked=False,
            program_s=0.0,
            energy_j=0.0,
            _cook=False,
            _off=False,
            _simmer=0.0,
            _w=0.0,
        )

    def _power(self, w):
        if w != self.s["_w"]:
            self.f["heat"].set_power(self.p["pot"], w, self.name)
            self.s["_w"] = w
        self.s["heating"] = w > 0

    def step(self, inp, dt):
        s, p = self.s, self.p
        seated = inp["sensor"] < -p["seat_m"]
        closed = bool(inp["lid_closed"])
        mix, _ = self.f["liquid"].contents(p["pot"])
        water_kinds = ("water", "filtered_water", "rinse_water")
        water = sum(mix.get(k, 0.0) for k in water_kinds)
        T = float(inp["pot_temp"])
        s.update(pot_seated=seated, lid_closed=closed)
        cook, off = bool(inp["cook"]), bool(inp["off"])
        if cook and not s["_cook"]:  # press edge
            if s["mode"] in ("off", "keep_warm"):
                if not closed:
                    s["error"] = "lid_open"
                elif not seated:
                    s["error"] = "no_pot"
                elif water < p["min_water_l"]:
                    s["error"] = "dry"
                else:
                    s.update(mode="heating", error="", cooked=False, program_s=0.0, _simmer=0.0)
        if off and not s["_off"]:
            if s["mode"] == "off" and closed and seated:
                s.update(mode="keep_warm", error="")  # Off / Keep-warm key: from off it starts keep-warm
            else:
                s["mode"] = "off"
        s["_cook"], s["_off"] = cook, off
        w = 0.0
        if s["mode"] in ("heating", "simmer"):
            s["program_s"] += dt
            if not seated:
                s.update(mode="off", error="no_pot")  # pot lifted out: program cancelled
            elif water < p["min_water_l"] * 0.5 and s["mode"] == "heating":
                s.update(mode="off", error="dry")  # boiled dry while heating: thermal cut-out
            elif not closed:
                s["error"] = "lid_open"  # lid opened: heater paused, program resumes when it is shut
            else:
                s["error"] = ""
                if s["mode"] == "heating":
                    w = p["watts"]
                    if T >= p["boil_c"]:
                        s["mode"] = "simmer"
                if s["mode"] == "simmer":
                    w = p["simmer_w"] if T < 100.0 else 0.0
                    s["_simmer"] += dt
                    if s["_simmer"] >= p["simmer_s"]:
                        lq = self.f["liquid"]
                        mix, attrs = lq.contents(p["pot"])
                        if mix.get("rice", 0.0) > 0:
                            remaining = {k: v for k, v in mix.items() if k != "rice" and k not in water_kinds}
                            remaining["cooked_rice"] = remaining.get("cooked_rice", 0.0) + mix["rice"] + water
                            lq.set_contents(p["pot"], remaining, attrs)
                        s.update(mode="keep_warm", cooked=mix.get("rice", 0.0) > 0)
                        w = 0.0
        elif s["mode"] == "keep_warm":
            if not seated:
                s["mode"] = "off"
            else:
                w = p["warm_w"] if T < p["warm_c"] else 0.0
        self._power(w)
        s["energy_j"] += w * dt
        return dict(
            led_cook=[1.0, 1.0, 0.35, 0.1] if s["mode"] in ("heating", "simmer") else 0.0,
            led_warm=[1.0, 1.0, 0.7, 0.2] if s["mode"] == "keep_warm" else 0.0,
        )


def rice_cooker_rows(p="rice_cooker", pot="rc_pot"):
    """Rice cooker (the bench's binding on the placed cooker): release paddle, Cook and Off keys (spring-return), the lid
    Latch released by the paddle, the inner pot as a LiquidContainer (water and rice volumes, heated through the heat field), and the
    RiceCooker programme (pot sensor, lid interlock, dry-pot cut-out, heat / simmer / keep warm)."""
    B = []  # the paddle / Cook / Off key rows are in rice_cooker_cream's object.json
    B.append(
        dict(
            name=p,
            type="RiceCooker",
            bind=dict(
                lid_closed=f"{p}_lid_latch.latched",
                sensor=f"{p}_sensor",
                cook=f"{p}_cook_btn.pressed",
                off=f"{p}_off_btn.pressed",
                water_l=f"{pot}.volume_l",
                pot_temp=f"{pot}.temp_c",
                led_cook=f"{p}_led_cook",
                led_warm=f"{p}_led_off",
            ),
            params=dict(pot=pot),
        )
    )
    return B
