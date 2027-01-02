"""Built-in microwave oven: timer, start / stop, door interlock, heating of what is inside the cavity, metal fault.

Physical parts are real joints driven by shared behaviours: the door hinge held by a Latch whose handle is the door-release button,
spring-return buttons (SpringReturnButton), the timer dial (a hinge read as seconds). This behaviour is the electronics: what the
oven does with those inputs (open interlock, metal fault, heating).
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register

from .spatial import contents


@register
class MicrowaveOven(Behavior):
    contract = (
        "A cavity frame at the centre of the cavity (axes of the oven), a timer dial joint with limits, and observables of a "
        "Latch (door) and two SpringReturnButtons (start, stop)."
    )
    inputs = dict(
        door_open=In("observable", "the door Latch's `open`"),
        start=In("observable", "start button `pressed`"),
        stop=In("observable", "stop button `pressed`"),
        dial=In("joint_pos", "timer dial joint"),
        cavity=In("frame_pose", "centre of the cavity"),
        items=In("body_pose", "bodies that can be put inside", required=False, many=True),
        t=In("time"),
    )
    outputs = dict(
        lamp=Out("emission", "cavity lamp (on while running or with the door open)", required=False),
        display=Out("text", "timer, paused time or fault", required=False),
        turntable=Out("joint_force", "turntable drive torque while running", required=False),
    )
    name_params = ("metal",)
    params = dict(
        power_w=(800.0, "W", "microwave power into food"),
        dial_s_per_rad=(345.0, "s/rad", "timer dial: 149 deg = 15 min"),
        half=([0.17, 0.15, 0.11], "m", "half size of the cavity (x, y, z in the cavity frame)"),
        metal=([], "", "item body names that are metal (steel bowl, foil, metal lid)"),
        heat_cap=({}, "J/K", "heat capacity of each food item body (mass x specific heat)"),
        turntable_torque=(0.02, "N·m", "turntable drive while running"),
    )
    observables = dict(
        mode=Obs("str", "", "off / set / running / paused / done / open_interlock / metal_fault"),
        seconds_remaining=Obs("float", "s", "time left on the timer"),
        set_s=Obs("float", "s", "time set on the dial"),
        running=Obs("bool", "", "magnetron on"),
        metal_inside=Obs("bool", "", "a metal item is in the cavity"),
        metal_fault=Obs("bool", "", "it was started or ran with metal inside (sparking); latched until the door opens"),
        inside=Obs("list", "", "item bodies in the cavity"),
        temps_c=Obs("dict", "°C", "temperature of each food item"),
        energy_j=Obs("float", "J", "energy delivered so far"),
    )

    watch = ("door_open", "start", "stop", "dial", "cavity", "items")

    def _active(self):
        # A running motor must write torque on every step. An interlock or a
        # fault can also change mode on the turn after a button edge.
        return self.s["running"] or self.s["_stop"] or self.s["mode"] in ("metal_fault", "open_interlock")

    def setup(self, info):
        lo = info["dial"]["range"][0]
        self._lo = lo
        # HOME prefixes item body names, leaving dictionary keys untouched.
        capacity = self.p["heat_cap"]
        for item in self._bind.get("items", ()):
            local = item.rsplit("/", 1)[-1]
            if local in capacity and item != local:
                capacity.setdefault(item, capacity.pop(local))
        self.s.update(
            mode="off",
            seconds_remaining=0.0,
            set_s=0.0,
            running=False,
            metal_inside=False,
            metal_fault=False,
            inside=[],
            temps_c={k: 20.0 for k in self.p["heat_cap"]},
            energy_j=0.0,
            _start=False,
            _stop=False,
        )

    def _inside(self, inp):
        return contents(self, inp["cavity"], inp.get("items"))

    def step(self, inp, dt):
        s, p = self.s, self.p
        inside = self._inside(inp)
        s["inside"] = inside
        s["metal_inside"] = any(n in p["metal"] for n in inside)
        dial_s = max(0.0, (inp["dial"] - self._lo) * p["dial_s_per_rad"])
        if dial_s < 5.0:  # dead band: a dial creeping a hair is not a set time (5 s = 0.8 deg)
            dial_s = 0.0
        start, stop = bool(inp["start"]), bool(inp["stop"])
        door_open = bool(inp["door_open"])
        if not door_open and s["mode"] in ("open_interlock", "metal_fault") and not s["metal_fault"]:
            # A rejected start must not erase the paused countdown or restart it.
            s["mode"] = "paused" if s["seconds_remaining"] > 0 else "off"
        if s["mode"] in ("off", "set", "done") and not s["running"]:
            s["set_s"] = dial_s
            if s["mode"] != "done":
                s["mode"] = "set" if dial_s > 0 else "off"
        if start and not s["_start"] and not s["metal_fault"]:  # press edge
            if door_open:
                s["mode"] = "open_interlock"
            elif s["mode"] == "paused" and s["seconds_remaining"] > 0:
                s["mode"], s["running"] = "running", True
            elif dial_s > 0:
                s["mode"], s["running"], s["seconds_remaining"] = "running", True, dial_s
        if stop and not s["_stop"] and not s["metal_fault"]:
            if s["running"]:
                s["mode"], s["running"] = "paused", False
            else:
                s["mode"], s["seconds_remaining"] = "off", 0.0
        s["_start"], s["_stop"] = start, stop
        if door_open:
            s["metal_fault"] = False if not s["running"] else s["metal_fault"]
            if s["running"]:
                s["mode"], s["running"] = "paused", False  # interlock: opening the door stops it
        if s["running"]:
            if s["metal_inside"]:
                s["mode"], s["running"], s["metal_fault"] = "metal_fault", False, True
            else:
                food = [n for n in inside if n in p["heat_cap"]]
                e = p["power_w"] * dt
                s["energy_j"] += e
                for n in food:
                    s["temps_c"][n] = min(100.0, s["temps_c"][n] + e / len(food) / p["heat_cap"][n])
                s["seconds_remaining"] -= dt
                if s["seconds_remaining"] <= 0:
                    s["mode"], s["running"], s["seconds_remaining"] = "done", False, 0.0
        sec = int(math.ceil(s["seconds_remaining"] if s["seconds_remaining"] > 0 else s["set_s"]))
        text = {"done": "END", "metal_fault": "ERR", "open_interlock": "OPEN", "off": "00:00"}.get(
            s["mode"], f"{sec // 60:02d}:{sec % 60:02d}"
        )
        return dict(
            lamp=float(s["running"] or door_open),
            display=text,
            turntable=p["turntable_torque"] if s["running"] else 0.0,
        )
