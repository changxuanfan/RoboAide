"""Controls for physical devices."""

from ..core import (
    Behavior,
    BindingError,
    In,
    Obs,
    Out,
    _frac,
    need_stable,
    register,
    stable_gain,
    travel,
)
from ..events import ordered_presses
from ..fields import SignalField, hhmm
from .constants import TWO_PI


def _signal_pending(beh, inp):
    # The standard field delivers only the previous tick's messages. A custom
    # field or custom receive method may deliver commands independently.
    signal = beh.f["signal"]
    return (
        type(signal) is not SignalField
        or "receive" in vars(signal)
        or "_commands" in vars(beh)
        or signal.pending(beh.p["channel"])
    )


class _Receiver(Behavior):
    """Shared part of appliances that receive remote control signals: a code is received when the remote is within range, in room
    and home mode alike; aiming is not checked (fields.SignalField)."""

    def _commands(self, inp):
        if "receiver" in inp and inp["receiver"] is None:
            return []
        pos = inp["receiver"][0] if "receiver" in inp else None
        return self.f["signal"].receive(self.p["channel"], pos, self.p["range"])


@register
class AirConditioner(_Receiver):
    """Air conditioner: the remote switches power, mode, set point and swing. When on, thermostat logic (with hysteresis) sends cold or
    heat into the room air node; the louvre is pulled to its target angle by a spring; the panel shows the set point."""

    fields = ("signal", "heat")
    contract = "The louvre needs a hinge joint with limits (closed position is the limit nearest qpos0); a frame receiver is recommended (without it, range is not checked)."
    inputs = dict(
        receiver=In("frame_pose", "receiver window frame", required=False),
        louvre=In("joint_pos", "louvre joint", required=False),
    )
    outputs = dict(
        louvre_spring=Out("joint_spring", "louvre joint (a spring pulls it to the target angle)", required=False),
        display=Out("text", "text shown on the panel"),
        led=Out("emission", "running indicator"),
    )
    params = dict(
        channel=("ac", "", "remote signal channel"),
        setpoint=(26.0, "°C", "initial set point"),
        t_min=(16.0, "°C", ""),
        t_max=(30.0, "°C", ""),
        modes=(["cool", "heat", "fan"], "", "modes cycled by the mode key"),
        thermal_w=(2600.0, "W", "cooling/heating capacity"),
        node=("room_air", "", "heat node acted on"),
        deadband=(1.0, "°C", "thermostat hysteresis"),
        open_frac=(0.7, "", "louvre opening when switched on (fraction of travel)"),
        swing=([0.4, 1.0], "", "travel fraction range of the swing"),
        louvre_rate=(0.25, "1/s", "fraction of travel the louvre moves per second"),
        louvre_stiffness=(2.0, "N·m/rad", "stiffness of the spring pulling the louvre"),
        range=(8.0, "m", "remote range"),
    )
    observables = dict(
        on=Obs("bool", "", "whether it is on"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        mode=Obs("str", "", "mode cool/heat/fan"),
        setpoint_c=Obs("float", "°C", "set point"),
        swing=Obs("bool", "", "whether it is swinging"),
        louvre_frac=Obs("float", "", "target louvre opening (fraction of travel)"),
        display_text=Obs("str", "", "text shown on the panel"),
        room_temp_c=Obs("float", "°C", "room temperature it senses"),
        thermal_w=Obs("float", "W", "heat delivered now (negative when cooling)"),
        command_count=Obs("int", "times", "number of commands received and executed"),
    )

    _read_if = {"receiver": ((), _signal_pending)}

    def setup(self, info):
        p = self.p
        self.lv = travel(info["louvre"], "auto", self.name) if "louvre" in info else None
        if (self.lv is None) != ("louvre_spring" not in self._bind):
            raise BindingError(
                f"behaviour {self.name} (AirConditioner): bind both louvre and louvre_spring (same joint) or neither"
            )
        self.s.update(
            on=False,
            powered=False,
            mode=p["modes"][0],
            setpoint_c=float(p["setpoint"]),
            swing=False,
            louvre_frac=0.0,
            display_text="",
            room_temp_c=self.f["heat"].temp(p["node"]),
            thermal_w=0.0,
            command_count=0,
            _run=False,
            _dir=1.0,
            _acc=0.0,
        )
        if self.lv:
            need_stable(f"behaviour {self.name} (AirConditioner)", info["louvre"], p["louvre_stiffness"], info["dt"])
            return dict(louvre_spring=(p["louvre_stiffness"], self.lv[0]))

    def step(self, inp, dt):
        s, p = self.s, self.p
        cmds = self._commands(inp)
        s["_acc"] += dt
        if not cmds and s["_acc"] < 0.05:  # without commands compute only every 50 ms
            return None
        dt, s["_acc"] = s["_acc"], 0.0
        heat = self.f["heat"]
        for c in cmds:
            if c == "power":
                s["on"] = not s["on"]
            elif not s["on"]:
                continue
            elif c == "mode":
                s["mode"] = p["modes"][(p["modes"].index(s["mode"]) + 1) % len(p["modes"])]
            elif c == "temp_up":
                s["setpoint_c"] = min(s["setpoint_c"] + 1, p["t_max"])
            elif c == "temp_down":
                s["setpoint_c"] = max(s["setpoint_c"] - 1, p["t_min"])
            elif c == "swing":
                s["swing"] = not s["swing"]
            else:
                continue
            s["command_count"] += 1
        T = heat.temp(p["node"])
        err = (T - s["setpoint_c"]) * {"cool": 1.0, "heat": -1.0}.get(
            s["mode"], 0.0
        )  # positive means the compressor must run
        run = s["on"] and s["mode"] != "fan" and (err > p["deadband"] / 2 or (s["_run"] and err > -p["deadband"] / 2))
        w = (-p["thermal_w"] if s["mode"] == "cool" else p["thermal_w"]) if run else 0.0
        heat.set_power(p["node"], w, self.name)
        out = {}
        if self.lv:
            f = s["louvre_frac"]
            if not s["on"]:
                f = max(f - p["louvre_rate"] * dt, 0.0)
            elif s["swing"]:
                f += s["_dir"] * p["louvre_rate"] * dt
                if f >= p["swing"][1] or f <= p["swing"][0]:
                    s["_dir"] = -1.0 if f >= p["swing"][1] else 1.0
                    f = min(max(f, p["swing"][0]), p["swing"][1])
            else:
                f += min(max(p["open_frac"] - f, -p["louvre_rate"] * dt), p["louvre_rate"] * dt)
            if f != s["louvre_frac"]:
                s["louvre_frac"] = f
                out["louvre_spring"] = (p["louvre_stiffness"], self.lv[0] + f * (self.lv[1] - self.lv[0]))
        txt = (
            f"{ {'cool': 'Cool', 'heat': 'Heat', 'fan': 'Fan'}.get(s['mode'], s['mode']) } {s['setpoint_c']:.0f}°C"
            if s["on"]
            else ""
        )
        s.update(powered=True, _run=run, thermal_w=w, room_temp_c=T, display_text=txt)
        out.update(display=txt, led=[1.0, 0.2, 1.0, 0.3] if s["on"] else 0.0)
        return out


@register
class CallSystem(Behavior):
    """Call system: any call key pressed starts a "call in progress" and lights the bedside and corridor indicators; the cancel key
    resets it. Every event is logged with its time. A new call (not a repeat press) also emits a sound event (sound_kind, the call
    tone) whose source is the key's name in the call binding; the cancel emits cancel_sound_kind when that is not empty.
    One CallSystem can take the keys of every room: bindings_call_system builds it from the call panels, pendants and pull cords
    found in the model (the home-wide call system)."""

    # A press can begin and end between 10 ms samples. Subscribe at the
    # physical button rate and skip the line only while idle.
    every_s = 0.0
    watch = ("call", "cancel")
    fields = ("sound",)
    inputs = dict(
        call=In("observable", "pressed of the call keys (list, or {source: key})", many=True),
        cancel=In("observable", "pressed of the cancel key", required=False, many=True),
        t=In("time"),
    )
    outputs = dict(
        indicators=Out("emission", "indicator names (bedside panel, corridor door light...)", required=False, many=True)
    )
    params = dict(
        color=([1.0, 0.15, 0.1], "", "indicator colour r,g,b"),
        sound_kind=("call", "", "kind of the sound event of a new call; empty for none"),
        cancel_sound_kind=("", "", "kind of the sound event of a cancel; empty for none"),
        loudness_db=(70.0, "dB(A)", "loudness of the call tone at 1 m"),
    )
    observables = dict(
        active=Obs("bool", "", "whether a call is pending"),
        call_count=Obs("int", "times", "total calls (pressing again during a call does not count)"),
        press_count=Obs("int", "times", "total presses of the call keys"),
        cancel_count=Obs("int", "times", "total cancellations"),
        last_call_time=Obs("float", "s", "time of the latest call, -1 if none"),
        waiting_s=Obs("float", "s", "how long the current call has waited"),
        last_source=Obs("str", "", "key the latest call came from"),
        log=Obs("list", "", "event log: [time s, 'call'/'repeat'/'cancel', source]"),
    )

    def setup(self, info):
        self.s.update(
            active=False,
            call_count=0,
            press_count=0,
            cancel_count=0,
            last_call_time=-1.0,
            waiting_s=0.0,
            last_source="",
            log=[],
            _prev={},
        )
        return self._lights(False)

    def _active(self):
        return self.s["active"]  # waiting_s tracks time until cancellation

    def reserve_test_line(self, sources, reset):
        """Opt in only for isolated practice simulations, before the scene settles.

        The receiver prevents test operators from resetting an ambiguous input.
        State is part of the device checkpoint, never an extra observation.
        """
        if len(set(sources)) != 2 or not reset or "_test_line" in self.s:
            raise ValueError("Expected one reservation for two distinct test sources")
        self.s["_test_line"] = dict(
            sources=list(sources),
            reset=reset,
            used=[],
            latest=None,
            interrupted=bool(self.s["active"] or self.s["log"]),
            blocked=0,
        )

    def _lights(self, on):
        if "indicators" not in self._bind:
            return None
        v = [1.0 if on else 0.0] + list(self.p["color"])
        b = self._bind["indicators"]
        return dict(indicators={k: v for k in b} if isinstance(b, dict) else [v] * len(b))

    @staticmethod
    def _edges(prev, tag, x):
        items = x.items() if isinstance(x, dict) else enumerate(x)
        out = []
        for k, v in items:
            key = f"{tag}{k}"
            if v and not prev.get(key, False):
                out.append(str(k))
            prev[key] = bool(v)
        return out

    def step(self, inp, dt):
        s, t = self.s, inp["t"]
        out = None
        test = s.get("_test_line")
        for src in self._edges(s["_prev"], "c", inp["call"]):
            if test is not None:
                if s["active"] or src not in test["sources"] or src in test["used"]:
                    test["interrupted"] = True
                else:
                    test["used"].append(src)
                test["latest"] = t
            s["press_count"] += 1
            s["last_source"] = src
            if s["active"]:
                s["log"].append([t, "repeat", src])
            else:
                s.update(active=True, call_count=s["call_count"] + 1, last_call_time=t, waiting_s=0.0)
                s["log"].append([t, "call", src])
                out = self._lights(True)
                if self.p["sound_kind"]:
                    self.f["sound"].emit(src, self.p["sound_kind"], time=t, loudness_db=self.p["loudness_db"])
        for src in self._edges(s["_prev"], "x", inp.get("cancel", ())):
            if test is not None and (
                test["interrupted"]
                or src != test["reset"]
                or not s["active"]
                or test["latest"] is None
                or t <= test["latest"]
            ):
                test["interrupted"] = True
                test["blocked"] += 1
                continue
            if s["active"]:
                s.update(active=False, cancel_count=s["cancel_count"] + 1, waiting_s=0.0)
                s["log"].append([t, "cancel", src])
                out = self._lights(False)
                if self.p["cancel_sound_kind"]:
                    self.f["sound"].emit(src, self.p["cancel_sound_kind"], time=t, loudness_db=self.p["loudness_db"])
        if s["active"]:
            s["waiting_s"] = t - s["last_call_time"]
        return out


@register
class Clock(Behavior):
    """Clock: reads the shared clock and outputs hour and minute hand angles (degrees, clockwise from 12) and the time text. offset_min
    makes a clock run a few minutes fast or slow."""

    every_s = 0.1
    fields = ("clock",)
    outputs = dict(
        hour_hand=Out("value", "hour hand"),
        minute_hand=Out("value", "minute hand"),
        text=Out("text", "digital display"),
    )
    params = dict(offset_min=(0.0, "min", "how many minutes ahead of the shared clock"))
    observables = dict(
        time_text=Obs("str", "HH:MM", "time shown by this clock"),
        hour=Obs("int", "h", "hour"),
        minute=Obs("int", "min", "minute"),
        seconds_of_day=Obs("float", "s", "seconds of the day shown by this clock"),
    )

    def setup(self, info):
        self.s.update(time_text="", hour=0, minute=0, seconds_of_day=0.0)
        return self.step({}, 0.0)

    def step(self, inp, dt):
        sod = (self.f["clock"].seconds() + 60.0 * self.p["offset_min"]) % 86400.0
        self.s.update(time_text=hhmm(sod), hour=int(sod // 3600), minute=int(sod % 3600 // 60), seconds_of_day=sod)
        return dict(
            hour_hand=round(sod % 43200 / 120.0 * 2) / 2,
            minute_hand=round(sod % 3600 / 10.0 * 2) / 2,
            text=self.s["time_text"],
        )


@register
class Display(Behavior):
    """Display (hygrometer, thermometer, blood pressure monitor, glucometer): renders the current reading as text.
    Continuous mode (measure_s = 0): refreshes every period_s. Triggered mode (measure_s > 0): when the trigger count changes a
    measurement starts, shows "---", and after measure_s freezes on the value of that moment.
    The number comes from source (a public state quantity of another behaviour or field); unbound, the parameter value is used, which
    the command set(value=...) changes (the resident's temperature and blood pressure are set by the resident side)."""

    every_s = 0.05
    ordered_inputs = ("power_button", "trigger")
    inputs = dict(
        source=In("observable", "quantity to show (a number or a list of numbers)", required=False),
        trigger=In("observable", "press_count of the button that starts a measurement", required=False),
        power_button=In("observable", "press_count of the power key (each press toggles on/off)", required=False),
        t=In("time"),
    )
    outputs = dict(screen=Out("text", "screen name"))
    params = dict(
        fmt=("{:.1f}", "", "format string; filled by position when source is a list"),
        scale=(1.0, "", "shown value = raw value × scale + offset"),
        offset=(0.0, "", ""),
        period_s=(1.0, "s", "refresh interval in continuous mode"),
        measure_s=(0.0, "s", "measuring time in triggered mode, 0 means continuous mode"),
        value=(0.0, "", "quantity shown when source is unbound"),
        start_on=(True, "", "whether on at the start"),
        busy_text=("---", "", "text shown while measuring"),
    )
    observables = dict(
        text=Obs("str", "", "text shown on the screen now, empty when off"),
        value=Obs("float", "", "number on the screen (the first one for a list)"),
        on=Obs("bool", "", "whether the screen is on"),
        measuring=Obs("bool", "", "whether a measurement is in progress"),
        reading_count=Obs("int", "times", "number of completed measurements"),
        last_reading_time=Obs("float", "s", "time the latest reading completed, -1 if none"),
    )

    watch = ("trigger", "power_button", "source")

    def _active(self):
        # A measurement can also be started by a command. Publish its
        # busy text at the very next scheduled tick and keep its timer live.
        return self.s["measuring"] or (self.s["on"] and self.p["measure_s"] <= 0 and self._inp["t"] >= self.s["_due"])

    def setup(self, info):
        p = self.p
        self.s.update(
            text="",
            value=0.0,
            on=bool(p["start_on"]),
            measuring=False,
            reading_count=0,
            last_reading_time=-1.0,
            _v=p["value"],
            _seen={},
            _due=0.0,
            _done=-1.0,
        )

    def _show(self, raw):
        p, s = self.p, self.s
        vals = [x * p["scale"] + p["offset"] for x in (raw if isinstance(raw, (list, tuple)) else [raw])]
        s["value"] = float(vals[0])
        s["text"] = p["fmt"].format(*vals)

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        if "power_button" in inp or "trigger" in inp:
            counts = {key: inp[key] for key in self.ordered_inputs if key in inp}
            if "_seen" not in s:  # checkpoints predating the ordered inputs
                s["_seen"] = {"power_button": s.pop("_pb", 0) or 0, "trigger": s.pop("_trig", 0) or 0}
            for key in ordered_presses(s, counts, s["_seen"]):
                if key == "power_button":
                    s.update(on=not s["on"], text="", measuring=False, _due=0.0)
                elif s["on"] and p["measure_s"] > 0 and not s["measuring"]:
                    s.update(measuring=True, _done=t + p["measure_s"], text=p["busy_text"])
        if not s["on"]:
            s["text"] = ""
            return dict(screen="")
        raw = inp["source"] if "source" in inp else s["_v"]
        if p["measure_s"] > 0:
            if s["measuring"] and t >= s["_done"]:
                self._show(raw)
                s.update(measuring=False, reading_count=s["reading_count"] + 1, last_reading_time=t)
        elif t >= s["_due"]:
            self._show(raw)
            s["_due"] = t + p["period_s"]
        return dict(screen=s["text"])

    def command(self, verb, inp, value=None, **kw):
        if verb == "set":
            self.s["_v"] = value
            return dict(ok=True)
        if verb == "measure":  # start a measurement directly without a button (for devices without a button joint)
            if self.p["measure_s"] <= 0 or self.s["measuring"] or not self.s["on"]:
                return dict(ok=False)
            self.s.update(measuring=True, _done=inp.get("t", 0.0) + self.p["measure_s"], text=self.p["busy_text"])
            return dict(ok=True)
        return super().command(verb, inp)


@register
class FollowValue(Behavior):
    """Make a joint follow a public value: value in [lo, hi] maps linearly to the two ends of the joint's travel, and a spring pulls the
    joint there (water-level window float, indicator flag)."""

    every_s = 0.01
    contract = (
        "A slide or hinge joint with limits (lo maps to the end nearer qpos0); the joint itself needs enough damping."
    )
    inputs = dict(value=In("observable", "value to follow (a number)"), joint=In("joint_pos", "driven joint"))
    outputs = dict(spring=Out("joint_spring", "bound to the same joint"))
    params = dict(
        lo=(0.0, "", "lower end of value"),
        hi=(1.0, "", "upper end of value"),
        stiffness=(200.0, "N/m or N·m/rad", "spring stiffness"),
    )
    observables = dict(
        frac=Obs("float", "", "fraction of value within [lo, hi]"),
        target=Obs("float", "m or rad", "position the joint is pulled to"),
        pos=Obs("float", "m or rad", "actual joint position"),
    )

    watch = ("value", "joint")

    def setup(self, info):
        self.a, self.b = travel(info["joint"], "auto", self.name)
        need_stable(f"behaviour {self.name} (FollowValue)", info["joint"], self.p["stiffness"], info["dt"])
        self.s.update(frac=0.0, target=self.a, pos=info["joint"]["pos"])
        return dict(spring=(self.p["stiffness"], self.a))

    def step(self, inp, dt):
        s, p = self.s, self.p
        fr = _frac(float(inp["value"]), p["lo"], p["hi"])
        tgt = self.a + fr * (self.b - self.a)
        s["frac"], s["pos"] = fr, inp["joint"]
        if abs(tgt - s["target"]) > 1e-5:
            s["target"] = tgt
            return dict(spring=(p["stiffness"], tgt))


def _xor(vals):
    r = False
    for v in vals:
        r ^= bool(v)
    return r


def _vals(x):
    return list(x.values()) if isinstance(x, dict) else list(x)


@register
class Lamp(Behavior):
    """Lamp: lit when switched on. When lit it adds illuminance to the light field and outputs its emission.
    Several bound switches combine by XOR (two-way switching); button binds a button's press_count, each press cycling off -> each
    brightness level -> off. With both bound, both must hold.
    dim (optional) binds a continuous dimmer reading, e.g. DetentIndex.angle_deg of a dimmer knob with dim_max=270: the brightness
    is multiplied by dim_min + (1 - dim_min) * clip(dim / dim_max, 0, 1). Unbound, nothing changes (bit-identical)."""

    every_s = 0.01
    fields = ("light",)
    inputs = dict(
        switch=In("observable", "on of the rocker switch(es) (one or more)", required=False, many=True),
        button=In("observable", "press_count of the button", required=False),
        dim=In("observable", "dimmer reading (number); scaled by dim_max to 0..1", required=False),
    )
    outputs = dict(light=Out("emission", "name of the bulb/shade emitter"))
    params = dict(
        zones=({}, "lux", "{zone: illuminance added to this zone at full brightness}"),
        levels=([1.0], "", "brightness of each level (0–1)"),
        color=([1.0, 0.9, 0.75], "", "light colour r,g,b"),
        initial_on=(False, "", "initial state when only button is bound"),
        dim_max=(1.0, "", "dimmer reading at full brightness (270 for a knob angle in degrees)"),
        dim_min=(0.1, "", "brightness at the dimmer's minimum (real dimmers do not go to zero)"),
    )
    observables = dict(
        on=Obs("bool", "", "whether the switch is in the on state"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        lit=Obs("bool", "", "whether it is lit"),
        brightness=Obs("float", "", "current brightness 0–1"),
    )

    watch = ("switch", "button", "dim")

    def setup(self, info):
        p = self.p
        self.f["light"].add_lamp(self.name, p["zones"])
        if "switch" not in self._bind and "button" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Lamp): bind at least one of switch and button")
        self.s.update(on=False, powered=False, lit=False, brightness=0.0, _lvl=1 if p["initial_on"] else 0, _n=0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        on, b = True, 1.0
        if "button" in inp:
            n = inp["button"]
            if s["_n"] is not None and n != s["_n"]:
                s["_lvl"] = (s["_lvl"] + (n - s["_n"])) % (len(p["levels"]) + 1)
            s["_n"] = n
            on = s["_lvl"] > 0
            b = p["levels"][s["_lvl"] - 1] if on else 0.0
        if "switch" in inp:
            on = on and _xor(_vals(inp["switch"]))
        if "dim" in inp and inp["dim"] is not None:
            f = min(max(float(inp["dim"]) / float(p["dim_max"]), 0.0), 1.0)
            b = b * (float(p["dim_min"]) + (1.0 - float(p["dim_min"])) * f)
        lit = on
        b = b if lit else 0.0
        if b != s["brightness"] or on != s["on"] or not s["powered"]:
            s.update(on=on, powered=True, lit=lit, brightness=b)
            self.f["light"].set_level(self.name, b)
            return dict(light=[b] + list(p["color"]))


@register
class OnOffAppliance(Behavior):
    """Appliance with one on/off control (a fan, a radio, a white-noise machine, a cooker hood, an exhaust fan).
    - Controls: several bound rocker switches combine by XOR, like Lamp. A bound button's press_count toggles it on each press. With
      both bound, both must hold.
    - While running (it is on: appliances are always powered) its watts observable reports the power it uses.
    - Optional spinning part, either a velocity actuator (spin: its ctrl is set to rpm in rad/s while running, 0 when stopped), or a
      plain hinge (spin_force: a torque drives it towards rpm, at most torque_max; needs spin_vel). When it stops, the part
      coasts on its own joint damping.
    - Optional emission (light: an indicator or display, [level, r, g, b]).
    - On each change between running and stopped it emits a sound event (sound_on / sound_off; an empty kind emits nothing) at the
      frame bound to at, or with no position.
    - levels: speed steps (fractions of rpm and watts). A button press cycles off -> each level -> off (a cooker hood's fan key
      with levels [0.6, 1.0]); a switch alone runs the first level. One level (the default) is a plain toggle.
    - sound_running (not empty): while running, a sound event of that kind every sound_period_s (a radio, a white-noise machine, a
      fan's hum): first at the start, or one period after the start sound if there is one. Its loudness goes from running_db_min to running_db with the volume input over 0..volume_max
      (a volume knob's DetentIndex.angle_deg); unbound, running_db."""

    every_s = 0.01
    feedback = ("spin_force",)
    fields = ("sound",)
    contract = (
        "Needs a control: the on of rocker switch(es) or the press_count of a button. A spinning part needs a hinge joint; "
        "with a velocity actuator on it bind spin, otherwise spin_force and spin_vel to the hinge."
    )
    inputs = dict(
        switch=In("observable", "on of the rocker switch(es) (one or more)", required=False, many=True),
        button=In("observable", "press_count of the button; each press toggles", required=False),
        spin_vel=In("joint_vel", "hinge of the spinning part (measures rpm; required with spin_force)", required=False),
        at=In("frame_pose", "where its sounds come from", required=False),
        volume=In("observable", "volume reading (number), scaled by volume_max to 0..1", required=False),
        t=In("time"),
    )
    outputs = dict(
        spin=Out("actuator_target", "velocity actuator of the spinning part (target rad/s)", required=False),
        spin_force=Out("joint_force", "hinge of the spinning part with no actuator: drive torque", required=False),
        light=Out("emission", "indicator / display emitter, lit while running", required=False),
    )
    params = dict(
        watts=(20.0, "W", "power drawn while running"),
        rpm=(0.0, "rpm", "speed of the spinning part while running"),
        torque_max=(0.05, "N·m", "largest drive torque (spin_force only)"),
        gain=(0.002, "N·m·s/rad", "drive torque per rad/s of speed error (spin_force only)"),
        initial_on=(False, "", "initial state when only button is bound"),
        color=([1.0, 1.0, 1.0], "", "indicator colour r,g,b"),
        sound_on=("power_on", "", "kind of the sound event when it starts running; empty for none"),
        sound_off=("power_off", "", "kind of the sound event when it stops running; empty for none"),
        loudness_db=(50.0, "dB(A)", "loudness of those sound events at 1 m"),
        levels=([1.0], "", "speed / power steps as fractions (button cycles off -> each -> off)"),
        sound_running=("", "", "kind of the repeated sound event while running; empty for none"),
        sound_period_s=(5.0, "s", "interval of the running sound events"),
        running_db=(55.0, "dB(A)", "running sound at full volume, at 1 m"),
        running_db_min=(30.0, "dB(A)", "running sound at the lowest volume"),
        volume_max=(1.0, "", "volume reading at full volume (270 for a knob angle in degrees)"),
    )
    observables = dict(
        on=Obs("bool", "", "whether the control is in the on state"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        running=Obs("bool", "", "on"),
        rpm=Obs("float", "rpm", "speed of the spinning part (measured with spin_vel, else the target)"),
        watts=Obs("float", "W", "power drawn now"),
        level=Obs("int", "", "current step, 0 when off (1..len(levels))"),
        loudness_db=Obs("float", "dB(A)", "running sound now (0 when silent)"),
    )

    watch = ("switch", "button", "spin_vel", "at", "volume")

    def _active(self):
        # A torque port is a feedback loop, even when its velocity is steady.
        # A running sound consumes the clock. Other outputs are edge-triggered.
        if "spin_force" in self._bind:
            return True
        return bool(self.s["running"] and self.p["sound_running"] and self._inp["t"] >= self.s["_next"] - 1e-9)

    def setup(self, info):
        p, b = self.p, self._bind
        if "switch" not in b and "button" not in b:
            raise BindingError(f"behaviour {self.name} (OnOffAppliance): bind at least one of switch and button")
        if "spin_force" in b and "spin_vel" not in b:
            raise BindingError(
                f"behaviour {self.name} (OnOffAppliance): spin_force needs spin_vel bound to the same hinge"
            )
        if "spin" in b and "spin_force" in b:
            raise BindingError(
                f"behaviour {self.name} (OnOffAppliance): bind spin (actuator) or spin_force (plain hinge), not both"
            )
        self.s.update(
            on=False,
            powered=False,
            running=False,
            rpm=0.0,
            watts=0.0,
            level=0,
            loudness_db=0.0,
            _lvl=1 if p["initial_on"] else 0,
            _n=0,
            _w=0.0,
            _next=-1.0,
        )
        out = {}
        if "spin" in b:
            out["spin"] = 0.0
        if "spin_force" in b:
            out["spin_force"] = 0.0
        if "light" in b:
            out["light"] = [0.0] + list(p["color"])
        return out

    def step(self, inp, dt):
        s, p, b = self.s, self.p, self._bind
        on, lvl = True, 1
        if "button" in inp:
            n = inp["button"]
            if s["_n"] is not None and n != s["_n"]:
                s["_lvl"] = (s["_lvl"] + (n - s["_n"])) % (len(p["levels"]) + 1)
            s["_n"] = n
            lvl = s["_lvl"]
            on = lvl > 0
        if "switch" in inp:
            on = on and _xor(_vals(inp["switch"]))
        run = bool(on)
        frac = float(p["levels"][lvl - 1]) if run else 0.0
        w_target = float(p["rpm"]) * frac * TWO_PI / 60.0
        out = {}
        if "spin_vel" in inp:
            w = float(inp["spin_vel"])
            s["_w"] = w
            s["rpm"] = abs(w) * 60.0 / TWO_PI
        else:
            s["rpm"] = float(p["rpm"]) * frac
        if "spin_force" in b:
            g = stable_gain(
                p["gain"], inp.get("spin_force.m_eff"), dt
            )  # within what the spinning part's inertia allows at this rate
            out["spin_force"] = max(-p["torque_max"], min(p["torque_max"], g * (w_target - s["_w"]))) if run else 0.0
        pos = inp["at"][0] if "at" in inp else None
        level = lvl if run else 0
        if run != s["running"] or on != s["on"] or not s["powered"] or level != s["level"]:
            if run != s["running"]:
                kind = p["sound_on"] if run else p["sound_off"]
                if kind:
                    self.f["sound"].emit(self.name, kind, position=pos, loudness_db=p["loudness_db"])
                s["_next"] = (
                    (inp["t"] + (float(p["sound_period_s"]) if kind else 0.0)) if run else -1.0
                )  # after a start sound, the first running one a period later
            if "spin" in b:
                out["spin"] = w_target
            if "light" in b and run != s["running"]:
                out["light"] = [1.0 if run else 0.0] + list(p["color"])
            s.update(on=bool(on), powered=True, running=run, level=level, watts=float(p["watts"]) * frac)
        if p["sound_running"] and run:
            v = 1.0
            if "volume" in inp and inp["volume"] is not None:
                v = min(max(float(inp["volume"]) / float(p["volume_max"]), 0.0), 1.0)
            s["loudness_db"] = float(p["running_db_min"]) + (float(p["running_db"]) - float(p["running_db_min"])) * v
            if inp["t"] >= s["_next"] - 1e-9:
                self.f["sound"].emit(self.name, p["sound_running"], position=pos, loudness_db=s["loudness_db"])
                s["_next"] = inp["t"] + float(p["sound_period_s"])
        else:
            s["loudness_db"] = 0.0
        return out or None


@register
class RemoteControl(Behavior):
    """Remote control: each physical key is a button behaviour; a press sends a signal from the remote's front end. Keys
    in repeat auto-repeat while held (volume)."""

    every_s = 0.01
    fields = ("signal",)
    contract = (
        "Each key of the remote needs its own button joint (each with a SpringReturnButton); the front end should have a frame "
        "emitter, where the signal starts. Remote aiming is not checked; without emitter, range is not checked either."
    )
    inputs = dict(
        buttons=In("observable", "{command name: pressed of the button}", many=True),
        press_counts=In("observable", "optional edge counters for the keys", many=True, required=False),
        emitter=In("frame_pose", "emitter frame at the front end (its position is used)", required=False),
        t=In("time"),
    )
    params = dict(
        channel=("tv", "", "signal channel, the same as the receiving appliance's"),
        repeat=(["vol_up", "vol_down", "temp_up", "temp_down"], "", "commands that auto-repeat while held"),
        repeat_s=(0.3, "s", "repeat interval"),
    )
    observables = dict(
        last_command=Obs("str", "", "latest command sent"),
        command_count=Obs("int", "times", "total commands sent"),
        log=Obs("list", "", "send log: [time s, command]"),
    )

    watch = ("buttons", "press_counts")
    ordered_inputs = ("press_counts",)

    def _derive_inputs(self, world, bind):
        # A whole tap may fit between two transmissions. Only augment a stock
        # spring's pressed port. Custom signals retain their level semantics.
        from .mechanical import SpringReturnButton

        if "press_counts" in bind or not isinstance(bind["buttons"], dict):
            return bind
        counts = {}
        for key, path in bind["buttons"].items():
            name, _, field = path.rpartition(".")
            if field == "pressed" and type(world.behaviors.get(name)) is SpringReturnButton:
                counts[key] = name + ".press_count"
        return dict(bind, press_counts=counts) if counts else bind

    def _needs_emitter(self, inp):
        sent = self.s.get("_sent", {})
        return any(inp["buttons"].values()) or any(
            n > sent.get(cmd, 0) for cmd, n in inp.get("press_counts", {}).items()
        )

    _read_if = {"emitter": (("buttons",), _needs_emitter)}

    def _active(self):
        # Held repeat keys still advance their timer and recheck range.
        return any(self.s["_prev"].values())

    def setup(self, info):
        if not isinstance(self._bind["buttons"], dict):
            raise BindingError(
                f"behaviour {self.name} (RemoteControl): buttons must be a dict {{command name: 'button_behaviour.pressed'}}"
            )
        self.s.update(last_command="", command_count=0, log=[], _prev={}, _held={})

    def step(self, inp, dt):
        s, p = self.s, self.p
        counts = inp.get("press_counts", {})
        # A legacy snapshot with history predates edge counters. Baseline
        # that history once so old presses cannot be sent a second time.
        if "_sent" not in s:
            s["_sent"] = dict(counts) if s["_prev"] else {}
        commands = ordered_presses(s, counts, s["_sent"])
        for cmd, v in inp["buttons"].items():
            if cmd in commands:
                s["_held"][cmd] = 0.0
            elif v and not s["_prev"].get(cmd, False):
                commands.append(cmd)
                s["_held"][cmd] = 0.0
            elif v and cmd in p["repeat"]:
                s["_held"][cmd] = s["_held"].get(cmd, 0.0) + dt
                if s["_held"][cmd] >= p["repeat_s"]:
                    commands.append(cmd)
                    s["_held"][cmd] = 0.0
            s["_prev"][cmd] = bool(v)
        for cmd in commands:
            self.f["signal"].emit(p["channel"], cmd, inp["emitter"][0] if "emitter" in inp else None, self.name)
            s.update(last_command=cmd, command_count=s["command_count"] + 1)
            s["log"].append([inp["t"], cmd])


class _ReceiverTV(_Receiver):
    """Television: remote signals within range change power, channel and volume. The channel number maps to a picture key, recorded in
    the visual timeline for the renderer to swap the texture."""

    fields = ("signal",)
    contract = "The TV should have a frame receiver (infrared window); without it, range is not checked. Remote aiming is not checked."
    inputs = dict(receiver=In("frame_pose", "receiver window frame", required=False))
    outputs = dict(
        screen=Out("image", "screen name; the value is a picture key, 'off' is a black screen"),
        led=Out("emission", "standby indicator"),
        osd=Out("text", "text overlaid on the screen (channel, volume)"),
    )
    params = dict(
        channel=("tv", "", "remote signal channel"),
        channels=(["ch1", "ch2", "ch3"], "", "picture key of each channel"),
        start_on=(False, "", "whether on at the start"),
        start_channel=(1, "", "initial channel number (from 1)"),
        volume=(12, "", "initial volume"),
        max_volume=(30, "", "largest volume"),
        range=(8.0, "m", "remote range"),
    )
    observables = dict(
        on=Obs("bool", "", "whether it is on"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        channel=Obs("int", "", "channel number (from 1)"),
        image=Obs("str", "", "picture key shown on the screen now, off when off"),
        volume=Obs("int", "", "volume"),
        muted=Obs("bool", "", "whether muted"),
        command_count=Obs("int", "times", "number of commands received and executed"),
        last_command=Obs("str", "", "latest command executed"),
    )

    def setup(self, info):
        p = self.p
        self.s.update(
            on=bool(p["start_on"]),
            powered=False,
            channel=int(p["start_channel"]),
            image="off",
            volume=int(p["volume"]),
            muted=False,
            command_count=0,
            last_command="",
            _dirty=True,
        )

    def _select(self, c, n):
        s, p = self.s, self.p
        if c == "power":
            s["on"] = not s["on"]
        elif not s["on"]:
            return False
        elif c == "ch_up":
            s["channel"] = s["channel"] % n + 1
        elif c == "ch_down":
            s["channel"] = (s["channel"] - 2) % n + 1
        elif c == "vol_up":
            s["volume"] = min(s["volume"] + 1, p["max_volume"])
        elif c == "vol_down":
            s["volume"] = max(s["volume"] - 1, 0)
        elif c == "mute":
            s["muted"] = not s["muted"]
        elif c.isdigit() and 1 <= int(c) <= n:
            s["channel"] = int(c)
        else:
            return False
        return True

    def step(self, inp, dt):
        s, p = self.s, self.p
        cmds = self._commands(inp)
        if not cmds and s["powered"] and not s["_dirty"]:
            return None
        n = len(p["channels"])
        for c in cmds:
            if self._select(c, n):
                s.update(command_count=s["command_count"] + 1, last_command=c)
        s.update(powered=True, image=p["channels"][s["channel"] - 1] if s["on"] else "off", _dirty=False)
        return dict(
            screen=s["image"],
            led=[1.0, 1.0, 0.1, 0.1] if not s["on"] else 0.0,
            osd=f"CH {s['channel']}  VOL {'MUTE' if s['muted'] else s['volume']}" if s["on"] else "",
        )


@register
class Television(_ReceiverTV):
    """A receiver with a channel guide for the installed programmes and one TV input."""

    observables = dict(
        _ReceiverTV.observables,
        guide=Obs("str", "", "active list: channels, input, or empty"),
        cursor=Obs("int", "", "highlighted channel number"),
        notice=Obs("str", "", "last navigation notice"),
    )

    _read_if = {"receiver": ((), _signal_pending)}

    def setup(self, info):
        super().setup(info)
        self.s.update(guide="", cursor=self.s["channel"], notice="")

    def set_initial_power(self, on):
        """Publish the display and standby LED on the first update, without a button event."""
        self.s.update(on=on, _dirty=True)

    watch = ()

    def _active(self):
        return (
            self.s["_dirty"]
            or not self.s["powered"]
            or self._inp.get("receiver") is not None
            or _signal_pending(self, None)
        )

    def _select(self, c, n):
        s = self.s
        s["notice"] = ""
        if c == "power" or c in ("ch_up", "ch_down") or c.isdigit() and 1 <= int(c) <= n:
            s["guide"] = ""
            return super()._select(c, n)
        if not s["on"]:
            return False
        if c.isdigit():
            s.update(guide="", notice=f"CH {c} unavailable")
        elif c in ("home", "menu", "input"):
            view = "input" if c == "input" else "channels"
            s.update(guide="" if c == "menu" and s["guide"] == view else view, cursor=s["channel"])
        elif c in ("up", "down", "left", "right"):
            if s["guide"] == "input":
                s["notice"] = "Input: TV only"
            else:
                start = s["cursor"] if s["guide"] else s["channel"]
                delta = 1 if c in ("right", "down") else -1
                s.update(guide="channels", cursor=1 + (start - 1 + delta) % n)
        elif c == "back":
            s.update(guide="", cursor=s["channel"])
        elif c == "ok":
            if s["guide"] == "channels":
                s["channel"] = s["cursor"]
            s["guide"] = ""
        else:
            return super()._select(c, n)
        return True

    def step(self, inp, dt):
        out = super().step(inp, dt)
        s = self.s
        if out and s["on"]:
            if s["notice"]:
                out["osd"] = s["notice"]
            elif s["guide"] == "input":
                out["osd"] = "Input: TV"
            elif s["guide"] == "channels":
                i = s["cursor"]
                out["osd"] = f"> CH {i} / {len(self.p['channels'])}"
            else:
                s["cursor"] = s["channel"]
        return out
