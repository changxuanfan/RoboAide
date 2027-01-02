"""Bottle warmer with four dial settings and an indicator ring.

A compact electric warmer, 0.126 x 0.144 x 0.161 m (design target, from common water-bath warmers): a chamber open at the top (inner
radius 41 mm, thin walls), a rotary dial on the front with four detents (off / warm / keep / defrost), and an indicator ring at the
top that is dark (off), amber (heating) or green (ready). The dial is a hinge `<p>_dial` held at its detents by `StopDetent`. A
`Heater` with a heating surface on the chamber floor heats whatever container stands on it (the heat field: a bottle's
`LiquidContainer` node). `S06BottleWarmer` is the controller: it reads the dial and the temperature of what stands in the chamber,
switches the heater (thermostat with 0.5 K hysteresis) and drives the ring.

Set points (design values): warm 37 °C (ready at >= 36.5), keep 37 °C (same thermostat, for holding), defrost 20 °C. Heat into the bottle
110 W (a design estimate: a 150 ml bottle from 5 °C reaches 37 °C in about four minutes, as typical warmers state 3-6 min).
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register

from .common import published

R_IN, FLOOR_Z, TOP_Z = 0.041, 0.035, 0.1605  # chamber inner radius, floor and rim height (asset frame)
MODES = ["off", "warm", "keep", "defrost"]
STOPS_DEG = [0.0, 60.0, 120.0, 180.0]


ASSET = "bottle_warmer"


def parts(p="warmer", pos=(0, 0, 0), yaw=0.0, fixed=False):
    """(world fragment, mesh assets, contact) of the published warmer; it stands free on its foot (0.55 kg), the dial faces -y."""
    return published(ASSET, p, pos, yaw, fixed)


def xml(p="warmer", pos=(0, 0, 0), yaw=0.0):
    return parts(p, pos, yaw)[0]


def bindings(p="warmer"):
    specs = [
        dict(
            name=f"{p}_dial",
            type="StopDetent",
            bind=dict(joint=f"{p}_dial", spring=f"{p}_dial", frictionloss=f"{p}_dial"),
            params=dict(stops=[math.radians(a) for a in STOPS_DEG], labels=MODES, torque=0.06),
        ),
        dict(name=p, type="S06BottleWarmer", bind=dict(mode=f"{p}_dial.index", chamber=f"{p}_floor", ring=f"{p}_ring")),
        dict(
            name=f"{p}_heater",
            type="Heater",
            bind=dict(switch=f"{p}.heat_on", surface=f"{p}_floor"),
            params=dict(watts=110.0, radius=R_IN, height=0.05),
        ),
    ]
    frames = {f"{p}_floor": dict(body=f"{p}_housing", pos=(0, 0, FLOOR_Z))}
    return specs, frames


@register
class S06BottleWarmer(Behavior):
    """Bottle-warmer controller: dial mode -> thermostat on the temperature of what stands in the chamber; ready ring.
    The heat itself is the bound Heater's (switch = this behaviour's heat_on); it is always powered."""

    every_s = 0.05
    fields = ("heat",)
    contract = "A frame chamber at the centre of the chamber floor (z up); a mode observable (index of a StopDetent: 0 off, 1 warm, 2 keep, 3 defrost)."
    inputs = dict(
        mode=In("observable", "dial stop index"),
        chamber=In("frame_pose", "chamber floor centre"),
        t=In("time"),
        dry=In("body_pose", "empty bottle_spare shells with their origins at the base", many=True, required=False),
    )
    outputs = dict(ring=Out("emission", "indicator ring: 0 off, [intensity, r, g, b] amber heating / green ready"))
    params = dict(
        setpoints=([0.0, 37.0, 37.0, 20.0], "°C", "set point per mode"),
        ready_band=(0.5, "K", "ready when within this below the set point"),
        hyst=(0.5, "K", "thermostat hysteresis"),
        radius=(R_IN, "m", "chamber radius (what stands inside counts)"),
        height=(0.05, "m", "bottom of a container within this above the floor"),
    )
    observables = dict(
        mode=Obs("str", "", "off / warm / keep / defrost"),
        powered=Obs("bool", "", "always true: appliances are always powered"),
        heat_on=Obs("bool", "", "heating element on"),
        occupied=Obs("bool", "", "a container stands in the chamber"),
        content_temp_c=Obs("float", "°C", "temperature of the load, including an empty shell (none: room air)"),
        ready=Obs("bool", "", "ring green: mode warm or keep, occupied and within the ready band"),
        ring=Obs("str", "", "off / amber / green"),
        on_empty_s=Obs("float", "s", "time switched on with an empty chamber"),
    )

    def setup(self, info):
        self.s.update(
            mode="off",
            powered=True,
            heat_on=False,
            occupied=False,
            content_temp_c=22.0,
            ready=False,
            ring="off",
            on_empty_s=0.0,
        )
        # bottle_spare has a closed rigid plastic_hard shell, mass 90 g.
        # Lumped estimates 1.5 kJ/kg/K, 0.35 W/K to room air. No liquid
        # is invented. Ring and content_temp_c refer to the load itself.
        heat = self.f["heat"]
        self.dry = []
        for body in info.get("dry", ()):
            key = body["name"]
            self.dry.append(key)
            heat.add_node(key, heat.temp("room_air"), 0.090 * 1500.0, ambient_g=0.35)
            heat.set_pos(key, body["pos"])
        return dict(ring=0.0)

    def _inside(self, pos):
        heat, p = self.f["heat"], self.p
        out = []
        for n, q in heat.s["pos"].items():
            if (q[0] - pos[0]) ** 2 + (q[1] - pos[1]) ** 2 < p["radius"] ** 2 and -0.02 <= q[2] - pos[2] <= p["height"]:
                out.append(n)
        return out

    def step(self, inp, dt):
        s, p = self.s, self.p
        idx = int(inp["mode"])
        mode = MODES[idx] if 0 <= idx < len(MODES) else "off"
        pos = inp["chamber"][0]
        for key, (base, _) in zip(self.dry, inp.get("dry", ())):
            self.f["heat"].set_pos(key, base)
        nodes = self._inside(pos)
        temp = max((self.f["heat"].temp(n) for n in nodes), default=self.f["heat"].temp("room_air"))
        sp = p["setpoints"][idx] if 0 <= idx < len(p["setpoints"]) else 0.0
        on = s["heat_on"]
        if mode == "off":
            on = False
        elif temp < sp - p["hyst"]:
            on = True
        elif temp >= sp:
            on = False
        ready = bool(mode in ("warm", "keep") and nodes and temp >= sp - p["ready_band"])
        ring = "off" if mode == "off" else ("green" if ready else "amber")
        s["on_empty_s"] = s["on_empty_s"] + dt if (mode != "off" and not nodes) else 0.0
        changed = ring != s["ring"]
        s.update(
            mode=mode,
            powered=True,
            heat_on=bool(on),
            occupied=bool(nodes),
            content_temp_c=float(temp),
            ready=ready,
            ring=ring,
        )
        if changed:
            # [intensity, r, g, b] (robocare.behaviors.core "emission")
            return dict(
                ring=0.0 if ring == "off" else ([1.0, 1.0, 0.55, 0.1] if ring == "amber" else [1.0, 0.25, 1.0, 0.4])
            )
