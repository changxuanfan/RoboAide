"""S02 appliance electronics: the built-in oven, the integrated dishwasher, the induction hob of the peninsula and the door contacts
of the display cabinet's light.

Each reads real joints and frames of its asset (knobs, doors, keys, pans standing on the glass) through the shared behaviour layer;
the readable states are the observables. Parameters are typical of real appliances (targets), tuned on the room's appliance bench.
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, In, Obs, Out, geometry_key, register

from .spatial import contents

AMBIENT_C = 22.0


@register
class BuiltinOven(Behavior):
    """60 cm oven: the function knob picks the mode in 60-degree steps (0 off, 1 lamp, 2 fan, 3 top and bottom heat, 4 grill), the
    temperature knob sets 50-250 C over 0-270 degrees. The cavity heats toward the set point (first order) while a heating mode is on
    and the door is shut; an open door vents the cavity; food items inside warm toward the cavity temperature."""

    contract = "Hinge joints knob_function, knob_temperature (degrees from 0) and door; a frame `cavity` at the centre of the cavity."
    inputs = dict(
        func=In("joint_pos", "function knob"),
        temp=In("joint_pos", "temperature knob"),
        door=In("joint_pos", "door hinge"),
        cavity=In("frame_pose", "centre of the cavity"),
        items=In("body_pose", "bodies that can go inside", required=False, many=True),
    )
    outputs = dict(lamp=Out("emission", "cavity lamp", required=False), display=Out("text", "display", required=False))
    params = dict(
        heat_tau_s=(
            60.0,
            "s",
            "time constant of the last few degrees towards the set point (the ramp is heat_rate_kps)",
        ),
        heat_rate_kps=(0.3, "K/s", "preheat ramp of the elements (about 9 min from room to 180 C)"),
        cool_tau_s=(1500.0, "s", "time constant of cooling, door shut"),
        vent_tau_s=(90.0, "s", "time constant of cooling with the door open"),
        food_tau_s=(900.0, "s", "time constant of a food item warming toward the cavity temperature"),
        half=([0.23, 0.25, 0.17], "m", "half size of the cavity (x, y, z in the cavity frame)"),
        door_open_rad=(0.05, "rad", "door angle counted as open"),
    )
    observables = dict(
        mode=Obs("str", "", "off / lamp / fan / conventional / grill"),
        set_c=Obs("float", "°C", "set temperature"),
        cavity_c=Obs("float", "°C", "cavity temperature"),
        heating=Obs("bool", "", "elements on"),
        ready=Obs("bool", "", "within 5 °C of the set point (preheat done)"),
        door_open=Obs("bool", "", "door open"),
        inside=Obs("list", "", "items in the cavity"),
        temps_c=Obs("dict", "°C", "temperature of each item inside"),
    )
    MODES = ("off", "lamp", "fan", "conventional", "grill")

    watch = ("func", "temp", "door", "cavity", "items")

    def _active(self):
        # Food continues to cool after the heater is switched off.
        s = self.s
        return (
            s["mode"] != "off"
            or s["cavity_c"] != AMBIENT_C
            or any(s["temps_c"].get(n) != AMBIENT_C for n in s["inside"])
        )

    def setup(self, info):
        self.s.update(
            mode="off",
            set_c=50.0,
            cavity_c=AMBIENT_C,
            heating=False,
            ready=False,
            door_open=False,
            inside=[],
            temps_c={},
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        k = int(round(math.degrees(max(0.0, inp["func"])) / 60.0))
        s["mode"] = self.MODES[min(k, len(self.MODES) - 1)]
        s["set_c"] = round(50.0 + 200.0 * min(max(math.degrees(inp["temp"]) / 270.0, 0.0), 1.0), 1)
        s["door_open"] = bool(inp["door"] > p["door_open_rad"])
        heat = s["mode"] in ("fan", "conventional", "grill") and s["set_c"] > s["cavity_c"] - 1.0
        s["heating"] = bool(heat and not s["door_open"])
        T = s["cavity_c"]
        if s["heating"]:
            T += min(p["heat_rate_kps"] * dt, (s["set_c"] + 5.0 - T) * dt / p["heat_tau_s"])
        else:
            T += (AMBIENT_C - T) * dt / (p["vent_tau_s"] if s["door_open"] else p["cool_tau_s"])
        s["cavity_c"] = T
        s["ready"] = bool(s["mode"] in ("fan", "conventional", "grill") and abs(T - s["set_c"]) <= 5.0)
        inside = contents(self, inp["cavity"], inp.get("items"))
        for n in inside:
            t0 = s["temps_c"].get(n, AMBIENT_C)
            s["temps_c"][n] = t0 + (T - t0) * dt / p["food_tau_s"]
        s["inside"] = inside
        on = s["mode"] != "off"
        text = {"off": "", "lamp": "LAMP"}.get(s["mode"], f"{s['set_c']:.0f} C")
        return dict(lamp=float(on or s["door_open"]), display=text)


@register
class Dishwasher(Behavior):
    """Integrated dishwasher: the power key switches it on (programme LED), the start key starts the programme with the door shut;
    opening the door pauses it (it resumes when shut and start is pressed again). When the programme time has run, the items that
    were inside the tub at the start are clean and dry ("done" until the door is opened)."""

    contract = "Door hinge `door`; observables of SpringReturnButtons on the power and start keys; a frame `tub`."
    inputs = dict(
        door=In("joint_pos", "door hinge"),
        power=In("observable", "power key `pressed`"),
        start=In("observable", "start key `pressed`"),
        tub=In("frame_pose", "centre of the tub"),
        items=In("body_pose", "dishes that can be loaded", required=False, many=True),
    )
    outputs = dict(led=Out("emission", "programme LED", required=False))
    params = dict(
        program_s=(3600.0, "s", "programme length (eco programmes are longer; a quick wash is about 30 min)"),
        half=([0.27, 0.27, 0.34], "m", "half size of the tub"),
        door_open_rad=(0.04, "rad", "door angle counted as open"),
    )
    observables = dict(
        state=Obs("str", "", "off / ready / running / paused / done"),
        remaining_s=Obs("float", "s", "programme time left"),
        door_open=Obs("bool", "", "door open"),
        loaded=Obs("list", "", "items in the tub now"),
        clean=Obs("list", "", "items washed by the last finished programme"),
    )

    watch = ("door", "power", "start", "tub", "items")

    def _active(self):
        return self.s["state"] == "running"

    def setup(self, info):
        self.s.update(
            state="off", remaining_s=0.0, door_open=False, loaded=[], clean=[], _p=False, _st=False, _batch=[]
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["loaded"] = contents(self, inp["tub"], inp.get("items"))
        s["door_open"] = bool(inp["door"] > p["door_open_rad"])
        pw, st = bool(inp["power"]), bool(inp["start"])
        if pw and not s["_p"]:
            s["state"] = (
                "off" if s["state"] in ("ready", "done", "paused") else ("ready" if s["state"] == "off" else s["state"])
            )
            if s["state"] == "off":
                s["remaining_s"] = 0.0
        if st and not s["_st"] and s["state"] in ("ready", "paused") and not s["door_open"]:
            if s["state"] == "ready":
                s["remaining_s"], s["_batch"] = p["program_s"], list(s["loaded"])
            s["state"] = "running"
        s["_p"], s["_st"] = pw, st
        if s["state"] == "running":
            if s["door_open"]:
                s["state"] = "paused"
            else:
                s["remaining_s"] = max(0.0, s["remaining_s"] - dt)
                if s["remaining_s"] <= 0.0:
                    s["state"], s["clean"] = "done", [n for n in s["_batch"] if n in s["loaded"]]
        if s["state"] == "done" and s["door_open"]:
            s["state"] = "ready"
        return dict(led=[float(s["state"] != "off"), 1.0, 0.46, 0.05])


@register
class InductionHob(Behavior):
    """Four-zone induction hob with pan detection and residual heat. Zone levels 0-9 are set by the touch controls (command `set`,
    zone=k, level=n; `off` switches all zones off). A zone heats only when a pan of a magnetic material stands centred on it (within
    pan_offset_m, its base within 25 mm of the glass and nearly parallel); without a pan the zone shows the "no pan" sign and switches itself off after
    no_pan_s. The glass under a zone warms with the power and cools slowly; "H" (residual heat) shows while it is above 50 °C."""

    contract = "Frames hob_zone_0..3 on the glass (the peninsula's); bodies of the pans that may stand on it."
    inputs = dict(
        zones=In("frame_pose", "zone centres (4)", many=True),
        pans=In("body_pose", "pan bodies", required=False, many=True),
    )
    outputs = dict()
    name_params = ("magnetic",)
    params = dict(
        magnetic=([], "", "pan body names whose base is magnetic (steel, cast iron)"),
        pan_offset_m=(0.06, "m", "how far off centre a pan may stand"),
        base_xy=([], "m", "local xy centre of each pan base, in binding order; default at body origin"),
        no_pan_s=(60.0, "s", "a zone without a pan switches off after this"),
        glass_tau_s=(240.0, "s", "glass warming time constant"),
        cool_tau_s=(600.0, "s", "glass cooling time constant"),
        max_glass_c=(240.0, "°C", "glass temperature at level 9 (under a pan)"),
    )
    observables = dict(
        levels=Obs("list", "", "set level of each zone 0-9"),
        active=Obs("list", "", "zone heating now (level > 0 and a pan detected)"),
        pan=Obs("list", "", "pan body on each zone, empty when none"),
        no_pan=Obs("list", "", "zone shows the no-pan sign"),
        glass_c=Obs("list", "°C", "glass temperature under each zone"),
        residual=Obs("list", "", "residual-heat H shown"),
    )

    fields = ("heat",)
    watch = ("zones", "pans")

    def _active(self):
        s = self.s
        # Keep one final turn after off to clear pan warnings and indicators.
        return (
            any(s["levels"]) or any(s["active"]) or any(s["no_pan"]) or any(temp != AMBIENT_C for temp in s["glass_c"])
        )

    def setup(self, info):
        # Lumped steel vessel, 500 J/(kg K). Losses include convection and
        # radiation approximated by a linear link to room air.
        heat = self.f.get("heat")
        for body in self._bind.get("pans") or ():
            if heat is not None and body not in heat.s["T"]:
                mass = float(heat.world.model.body(body).mass[0])
                heat.add_node(body, AMBIENT_C, 500.0 * mass, ambient_g=5.0)
        # The local origin of a long-handled pan is not its cooking surface centre.
        offsets = self.p["base_xy"] or [(0.0, 0.0)] * len(self._bind.get("pans") or [])
        self._bases = tuple(np.asarray(xy, float) for xy in offsets)
        self.s.update(
            levels=[0] * 4,
            active=[False] * 4,
            pan=[""] * 4,
            no_pan=[False] * 4,
            glass_c=[AMBIENT_C] * 4,
            residual=[False] * 4,
            _np=[0.0] * 4,
        )

    def command(self, verb, inp, zone=None, level=None, **kw):
        if verb == "set":
            if (
                isinstance(zone, bool)
                or not isinstance(zone, (int, np.integer))
                or not 0 <= zone < len(self.s["levels"])
            ):
                return dict(ok=False, reason="invalid_zone")
            if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or not 0 <= level <= 9:
                return dict(ok=False, reason="invalid_level")
            self.s["levels"][zone] = int(level)
            self.s["_np"][zone] = 0.0
        elif verb == "off":
            self.s["levels"] = [0] * 4
        else:
            return super().command(verb, inp, **kw)
        return dict(ok=True)

    def _detect(self, inp):
        p = self.p
        names = self._bind.get("pans") or []
        poses = inp.get("pans") or []
        zones = inp["zones"][:4]
        key = (
            tuple(names),
            p["pan_offset_m"],
            tuple(map(geometry_key, self._bases)),
            tuple((geometry_key(x), geometry_key(r)) for x, r in poses),
            tuple((geometry_key(x), geometry_key(r)) for x, r in zones),
        )
        last = getattr(self, "_detection", None)
        if last is not None and last[0] == key:
            return last[1]
        found = []
        bases = [
            (n, pos + rot[:, :2] @ xy, rot[:, 2]) for n, (pos, rot), xy in zip(names, poses, self._bases, strict=True)
        ]
        for zp, zone_rot in zones:
            pan = ""
            for n, centre, up in bases:
                d = zone_rot.T @ (centre - zp)
                # Over a 125 mm base radius, a normal cosine of 0.98 allows about 25 mm of tilt.
                if (
                    -0.01 <= d[2] <= 0.025
                    and math.hypot(d[0], d[1]) <= p["pan_offset_m"]
                    and up @ zone_rot[:, 2] >= 0.98
                ):
                    pan = n
                    break
            found.append(pan)
        self._detection = key, tuple(found)
        return self._detection[1]

    def step(self, inp, dt):
        s, p = self.s, self.p
        for k, pan in enumerate(self._detect(inp)):
            s["pan"][k] = pan
            lvl = s["levels"][k]
            ok = bool(lvl > 0 and pan and pan in p["magnetic"])
            s["active"][k] = ok
            s["no_pan"][k] = bool(lvl > 0 and not ok)
            if s["no_pan"][k]:
                s["_np"][k] += dt
                if s["_np"][k] >= p["no_pan_s"]:
                    s["levels"][k], s["no_pan"][k], s["_np"][k] = 0, False, 0.0
            else:
                s["_np"][k] = 0.0
            T = s["glass_c"][k]
            if ok:
                T += (AMBIENT_C + (p["max_glass_c"] - AMBIENT_C) * lvl / 9.0 - T) * dt / p["glass_tau_s"]
            else:
                T += (AMBIENT_C - T) * dt / p["cool_tau_s"]
            s["glass_c"][k] = T
            s["residual"][k] = bool(T > 50.0 and not ok)
        return {}


@register
class DoorContacts(Behavior):
    """Door contacts of a cabinet light (S02): the display cabinet's LED strip is on while any of its doors is open.
    Lamp combines several bound switches by XOR (two-way switching), which is wrong for two doors wired in parallel (both open would be
    off), so this behaviour reads the door hinges and gives one `on` for Lamp's switch input."""

    watch = ("doors",)
    contract = "Door joints are hinges whose closed position is the limit nearest qpos0."
    inputs = dict(doors=In("joint_pos", "door hinges", many=True))
    params = dict(open_deg=(3.0, "°", "a door further open than this closes its contact"))
    observables = dict(
        on=Obs("bool", "", "any door open beyond open_deg"), open=Obs("list", "", "each door open beyond open_deg")
    )

    def setup(self, info):
        def closed_of(j):
            lo, hi = j["range"]
            return (lo, 1.0) if abs(j["qpos0"] - lo) <= abs(j["qpos0"] - hi) else (hi, -1.0)

        self.ref = [closed_of(j) for j in info["doors"]]
        self.s.update(on=False, open=[False] * len(self.ref))

    def step(self, inp, dt):
        op = [math.degrees((q - c) * sg) > self.p["open_deg"] for q, (c, sg) in zip(inp["doors"], self.ref)]
        self.s.update(on=any(op), open=op)


def oven_rows(p, cavity, items=()):
    """Built-in oven: BuiltinOven electronics on the two knobs and the door."""
    B = [
        dict(
            name=p,
            type="BuiltinOven",
            bind=dict(
                func=f"{p}_knob_function",
                temp=f"{p}_knob_temperature",
                door=f"{p}_door",
                cavity=cavity,
                lamp=f"{p}_cavity_lamp",
                display=f"{p}_display",
            ),
        ),
        dict(
            name=f"{p}_knob_hold",
            type="JointFriction",
            bind=dict(frictionloss=[f"{p}_knob_function", f"{p}_knob_temperature"]),
            params=dict(value=0.1),
        ),
    ]  # knobs hold 0.05-0.3 N m (without it they turned at <= 0.025 N m)
    if items:
        B[0]["bind"]["items"] = list(items)
    return B
