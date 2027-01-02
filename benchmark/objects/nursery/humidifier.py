"""S06 cool-mist humidifier.

Base (0.20 m across, 0.08 m high, 0.9 kg) with a knob (`<p>_knob`, `StopDetent`: off / low / high) and a mist nozzle on a turntable
post (`<p>_nozzle`, hinge about z, with friction so it stays where it is turned). The 3 L water tank is a separate free body
(`<p>_tank`, a `LiquidContainer` named `<p>_tank`) that sits on the base around the post; it is lifted off to be filled.
`S06Humidifier` reads the knob, whether the tank is seated and its water: misting when on, seated and above the minimum
(always powered); it takes the water at 0.20 L/h (low) or 0.35 L/h (high) (design values for a small nursery humidifier) and warns when
the water is low. The nozzle's direction is reported as a world heading and as the angle to a target (the crib), when given.
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, In, Obs, Out, register

from .common import LIMIT, NC, WHITE, cyl, published, quat_z, ring, v

ASSET = "cool_mist_humidifier"

BASE_R, BASE_H = 0.10, 0.08
TANK_R, TANK_H = 0.092, 0.20
MODES = ["off", "low", "high"]


def parts(p="humidifier", pos=(0, 0, 0), yaw=0.0, fixed=False):
    """Load the unit and its independently movable tank."""
    frag, mesh, contact = published(ASSET, p, pos, yaw, fixed)
    return frag, mesh, contact


def xml(p="humidifier", pos=(0, 0, 0), yaw=0.0):
    """Primitive model for isolated mechanism tests. The furnished room uses parts()."""
    base = cyl(f"{p}_base", (0, 0, BASE_H / 2), BASE_R, BASE_H / 2, WHITE) + cyl(
        f"{p}_post", (0, 0, BASE_H + 0.12), 0.012, 0.12, WHITE
    )
    knob = (
        f'<body name="{p}_knob_body" pos="{v(0, -BASE_R - 0.002, 0.04)}" quat="0.7071068 0.7071068 0 0">'
        f'<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
        f'<joint name="{p}_knob" type="hinge" axis="0 0 -1" range="-3 183" {LIMIT} damping="0.002" armature="2e-6" frictionloss="0.002"/>'
        + cyl(f"{p}_knob_cap", (0, 0, 0.008), 0.016, 0.008, "0.75 0.75 0.75 1")
        + "</body>"
    )
    nozzle = (
        f'<body name="{p}_nozzle_body" pos="{v(0, 0, BASE_H + 0.245)}">'
        f'<inertial pos="0 -0.02 0.01" mass="0.03" diaginertia="1e-5 1e-5 1e-5"/>'
        f'<joint name="{p}_nozzle" type="hinge" axis="0 0 1" damping="0.01" frictionloss="0.02" armature="1e-4"/>'
        + cyl(f"{p}_nozzle_cap", (0, 0, 0.01), 0.03, 0.01, WHITE)
        + f'<geom name="{p}_nozzle_spout" type="capsule" fromto="0 0 0.02 0 -0.035 0.035" size="0.009" rgba="0.9 0.9 0.9 1"/>'
        + f'<geom name="{p}_mist" type="cylinder" fromto="0 -0.04 0.04 0 -0.10 0.10" size="0.02" rgba="0.95 0.97 1 0.0" {NC}/>'
        + "</body>"
    )
    unit = (
        f'<body name="{p}" pos="{v(*pos)}" quat="{quat_z(yaw)}"><freejoint name="{p}_free"/>'
        f'<inertial pos="0 0 0.04" mass="0.9" diaginertia="0.003 0.003 0.0045"/>' + base + knob + nozzle + "</body>"
    )
    tank = (
        f'<body name="{p}_tank" pos="{v(pos[0], pos[1], pos[2] + BASE_H + 0.0005)}" quat="{quat_z(yaw)}"><freejoint name="{p}_tank_free"/>'
        f'<inertial pos="0 0 0.08" mass="0.35" diaginertia="0.002 0.002 0.002"/>'
        + ring(f"{p}_tank_wall", (0, 0), TANK_R - 0.003, 0.003, 0.0, TANK_H, n=16, rgba="0.85 0.92 0.98 1")
        + ring(f"{p}_tank_tube", (0, 0), 0.016, 0.003, 0.0, TANK_H, n=8, rgba="0.85 0.92 0.98 1")
        + ring(f"{p}_tank_bottom", (0, 0), 0.020, TANK_R - 0.020, 0.0, 0.004, n=16, rgba="0.85 0.92 0.98 1")
        + ring(f"{p}_tank_top", (0, 0), 0.020, TANK_R - 0.020, TANK_H - 0.004, TANK_H, n=16, rgba="0.85 0.92 0.98 1")
        + "</body>"
    )
    return unit + tank


def bindings(p="humidifier", target=None, target_body=None):
    specs = [
        dict(
            name=f"{p}_knob",
            type="StopDetent",
            bind=dict(joint=f"{p}_knob", spring=f"{p}_knob", frictionloss=f"{p}_knob"),
            params=dict(stops=[0.0, math.radians(90.0), math.radians(180.0)], labels=MODES, torque=0.06),
        ),
        dict(
            name=f"{p}_tank",
            type="LiquidContainer",
            bind=dict(opening=f"{p}_tank_mouth"),
            params=dict(radius=TANK_R - 0.004, height=TANK_H - 0.01, capacity_l=3.0, volume_l=0.0, q_max=0.10),
        ),
        dict(
            name=p,
            type="S06Humidifier",
            bind=dict(
                mode=f"{p}_knob.index",
                water=f"{p}_tank.volume_l",
                tank=f"{p}_tank",
                seat=f"{p}_seat",
                nozzle=f"{p}_nozzle_body",
                mist=f"{p}_mist",
                **({"target_body": target_body} if target_body else {}),
            ),
            params=dict(container=f"{p}_tank", target=list(target) if target is not None else None),
        ),
    ]
    # published asset: the tank root's origin is the asset origin (it coincides with the unit's origin when seated); its mouth is at
    # BASE_H + 0.5 mm + TANK_H in that frame
    frames = {
        f"{p}_tank_mouth": dict(body=f"{p}_tank", pos=(0, 0, BASE_H + 0.0005 + TANK_H)),
        f"{p}_seat": dict(body=f"{p}_unit", pos=(0, 0, 0)),
    }
    return specs, frames


@register
class S06Humidifier(Behavior):
    """Mode, tank seated, water -> mist; water consumption; nozzle heading and angle to a target."""

    every_s = 0.05
    fields = ("liquid", "heat")
    contract = "A StopDetent index observable (0 off, 1 low, 2 high), the tank's LiquidContainer, tank body, seat frame on the base, nozzle body."
    inputs = dict(
        mode=In("observable", "knob stop index"),
        water=In("observable", "tank volume (L)"),
        tank=In("body_pose", "tank"),
        seat=In("frame_pose", "tank seat on the base"),
        nozzle=In("body_pose", "nozzle"),
        target_body=In("body_pose", "direction target in the same frame as the nozzle", required=False),
        t=In("time"),
    )
    outputs = dict(mist=Out("visible", "mist plume"))
    name_params = ("container",)
    params = dict(
        container=("", "", "name of the tank's LiquidContainer"),
        rate_lph=([0.0, 0.20, 0.35], "L/h", "water use per mode (design values)"),
        min_l=(0.05, "L", "below this the unit stops and warns"),
        seat_tol=(0.008, "m", "tank within this of the seat is seated"),
        tilt_deg=(5.0, "°", "seated tank tilted less than this"),
        target=(None, "m", "world point to report the nozzle angle to (the crib)"),
        room_m3=(40.8, "m³", "room air volume (4.32 x 3.63 x 2.60 m)"),
        base_rh=(40.0, "%", "relative humidity with the unit off (winter, heated)"),
        sat_g_m3=(19.4, "g/m³", "saturation vapour density at 22 °C"),
        tau_h=(0.4, "h", "time constant of moisture loss (ventilation, absorption into textiles and walls)"),
        start_rh=(None, "%", "humidity at the start (default base_rh)"),
    )
    observables = dict(
        mode=Obs("str", "", "off / low / high"),
        tank_seated=Obs("bool", "", "tank on the base"),
        water_l=Obs("float", "L", "water in the tank"),
        low_water=Obs("bool", "", "below min_l (warning light)"),
        misting=Obs("bool", "", "mist coming out"),
        nozzle_heading_deg=Obs("float", "°", "world heading of the nozzle (0 = +x)"),
        nozzle_to_target_deg=Obs("float", "°", "angle between the nozzle and the direction to the target (180 = away)"),
        distance_to_target_m=Obs("float", "m", "horizontal distance from the unit to the target"),
        room_rh_pct=Obs(
            "float",
            "%",
            "relative humidity of the room air (one well-mixed node: the mist adds water, losses relax "
            "it to base_rh with tau_h; at 22 °C high mist settles near 58 %, low near 50 %)",
        ),
        room_air=Obs(
            "list",
            "",
            "[room air temperature °C (heat field node room_air), relative humidity %]: what a "
            "thermo-hygrometer in the room shows",
        ),
    )

    def setup(self, info):
        self.s.update(
            mode="off",
            tank_seated=True,
            water_l=0.0,
            low_water=True,
            misting=False,
            nozzle_heading_deg=0.0,
            nozzle_to_target_deg=180.0,
            distance_to_target_m=0.0,
        )
        self.s["room_rh_pct"] = float(self.p["start_rh"] if self.p["start_rh"] is not None else self.p["base_rh"])
        self.s["room_air"] = [22.0, self.s["room_rh_pct"]]
        return dict(mist=False)

    def step(self, inp, dt):
        s, p = self.s, self.p
        idx = int(inp["mode"])
        mode = MODES[idx] if 0 <= idx < 3 else "off"
        (tp, tR), (sp, _sR), (npos, nR) = inp["tank"], inp["seat"], inp["nozzle"]
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(tR[2, 2])))))
        seated = float(np.linalg.norm(tp - sp)) <= p["seat_tol"] and tilt <= p["tilt_deg"]
        water = float(inp["water"])
        mist = mode != "off" and seated and water >= p["min_l"]
        if mist:
            self.f["liquid"].remove(p["container"], p["rate_lph"][idx] / 3600.0 * dt)
        fwd = -nR[:, 1]  # the spout points along the nozzle's -y
        heading = math.degrees(math.atan2(fwd[1], fwd[0]))
        to_t, dist = 180.0, 0.0
        target = inp["target_body"][0] if "target_body" in inp else p["target"]
        if target is not None:
            dv = np.asarray(target, float)[:2] - npos[:2]
            dist = float(np.linalg.norm(dv))
            if dist > 1e-6:
                c = float(np.dot(fwd[:2], dv) / (np.linalg.norm(fwd[:2]) * dist + 1e-12))
                to_t = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        add = (p["rate_lph"][idx] * 1000.0 / 3600.0 if mist else 0.0) / (
            p["sat_g_m3"] * p["room_m3"] / 100.0
        )  # %/s from the mist
        rh = s["room_rh_pct"] + dt * (add - (s["room_rh_pct"] - p["base_rh"]) / (p["tau_h"] * 3600.0))
        s["room_rh_pct"] = float(min(100.0, max(0.0, rh)))
        s["room_air"] = [float(self.f["heat"].temp("room_air")), s["room_rh_pct"]]
        was = s["misting"]
        s.update(
            mode=mode,
            tank_seated=bool(seated),
            water_l=water,
            low_water=water < p["min_l"],
            misting=bool(mist),
            nozzle_heading_deg=heading,
            nozzle_to_target_deg=to_t,
            distance_to_target_m=dist,
        )
        if mist != was:
            return dict(mist=bool(mist))
