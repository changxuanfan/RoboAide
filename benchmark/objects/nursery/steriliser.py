"""S06 electric steam steriliser.

Base unit (radius 0.105 m) with a water reservoir on its heating plate, a removable rack with six pegs (bottles and parts stand
mouth-down on the pegs), a hinged hood (`<p>_hood`, opens to its stop at OPEN_DEG and rests there; `StopDetent` holds it shut or open), and a start button on the
front (`<p>_button`, `SpringReturnButton`). `S06SteriliserCycle` starts a cycle on a press only when the hood is shut, the reservoir
holds at least `min_l` (always powered); otherwise it records why it refused. Running: the indicator is on for `cycle_s`
(6 min, the design value of common electric steam sterilisers; tasks wait for it with the wait tool), then `done` until the hood is
opened. The reservoir is a `LiquidContainer` (`<p>_reservoir`), filled by pouring (the fill line is 0.09 L, design value).
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register

from .common import LIMIT, NC, WHITE, box, cyl, published_parts, quat_z, ring, v

ASSET = "steriliser"

R_UNIT, BASE_H = 0.105, 0.090
RES_R, RES_DEPTH = 0.080, 0.014
HOOD_R, HOOD_H = 0.100, 0.245
# The hood opens to 85 deg, not the asset's 95: in the room the drying rack stands behind the steriliser on the feeding cabinet,
# and past about 88 deg the hood comes down onto it (1.7 mm into it at 90 deg, 16 mm at 95). At 85 deg it clears the rack by
# 13 mm. Moving the rack does not help: it would have to go 0.14 m further back (where the spare bottles and the bottle warmer
# stand) or 0.18 m sideways (off the cabinet top).
OPEN_DEG = 85.0
PEGS = [(0.045 * math.cos(a), 0.045 * math.sin(a)) for a in (math.radians(30 + 60 * k) for k in range(6))]


_published = published_parts(ASSET, "steriliser", "")


def parts(p="steriliser", pos=(0, 0, 0), yaw=0.0, fixed=False):
    """Load the unit and removable rack, with the hood limited to OPEN_DEG."""
    frag, assets, contact = _published(p, pos, yaw, fixed)
    old = 'range="0.00000 95.00000"'
    head = f'<joint name="{p}_hood" '
    i = frag.index(head)
    j = frag.index(">", i)
    assert frag[i:j].count(old) == 1, frag[i:j]
    frag = frag[:i] + frag[i:j].replace(old, f'range="0 {OPEN_DEG:g}"') + frag[j:]
    return frag, assets, contact


def xml(p="steriliser", pos=(0, 0, 0), yaw=0.0):
    """Primitive model for isolated mechanism tests. The furnished room uses parts()."""
    base = cyl(f"{p}_housing", (0, 0, BASE_H / 2), R_UNIT, BASE_H / 2, WHITE) + ring(
        f"{p}_reservoir_wall", (0, 0), RES_R, 0.004, BASE_H, BASE_H + RES_DEPTH, n=16, rgba=WHITE
    )
    button = (
        f'<body name="{p}_button_body" pos="0 {-R_UNIT - 0.002} 0.050">'
        f'<inertial pos="0 0 0" mass="0.006" diaginertia="1e-7 1e-7 1e-7"/>'
        f'<joint name="{p}_button" type="slide" axis="0 1 0" range="0 0.003" {LIMIT} damping="0.05" armature="0.02"/>'
        + box(f"{p}_button_cap", (0, -0.003, 0), (0.012, 0.004, 0.008), "0.55 0.75 0.62 1")
        + "</body>"
    )
    led = f'<geom name="{p}_led" type="box" pos="0 {-R_UNIT + 0.001} 0.072" size="0.006 0.002 0.003" rgba="0.14 0.22 0.17 1" {NC}/>'
    hz = BASE_H + RES_DEPTH
    hood = (
        f'<body name="{p}_hood_body" pos="0 {R_UNIT} {hz}">'
        f'<inertial pos="0 {-R_UNIT} 0.13" mass="0.35" diaginertia="0.004 0.004 0.002"/>'
        f'<joint name="{p}_hood" type="hinge" axis="-1 0 0" range="0 {OPEN_DEG:g}" {LIMIT} damping="0.15" armature="0.001"/>'
        + ring(f"{p}_hood_wall", (0, -R_UNIT), HOOD_R, 0.004, 0.0, HOOD_H, n=16, rgba="0.92 0.94 0.95 1")
        + cyl(f"{p}_hood_top", (0, -R_UNIT, HOOD_H + 0.004), HOOD_R + 0.004, 0.004, "0.92 0.94 0.95 1")
        + box(f"{p}_hood_handle", (0, -2 * R_UNIT - 0.012, HOOD_H - 0.03), (0.025, 0.008, 0.012), WHITE)
        + "</body>"
    )
    rack = (
        f'<body name="{p}_rack" pos="{v(pos[0], pos[1], pos[2] + BASE_H + 0.0005)}" quat="{quat_z(yaw)}"><freejoint name="{p}_rack_free"/>'
        f'<inertial pos="0 0 0.01" mass="0.18" diaginertia="0.0003 0.0003 0.0005"/>'
        + cyl(f"{p}_rack_plate", (0, 0, 0.002), 0.076, 0.002, WHITE)
        + "".join(cyl(f"{p}_rack_peg{i}", (x, y, 0.039), 0.007, 0.035, WHITE) for i, (x, y) in enumerate(PEGS))
        + cyl(f"{p}_rack_post", (0, 0, 0.06), 0.006, 0.056, WHITE)
        + "</body>"
    )
    body = (
        f'<body name="{p}" pos="{v(*pos)}" quat="{quat_z(yaw)}"><freejoint name="{p}_free"/>'
        f'<inertial pos="0 0 0.04" mass="2.0" diaginertia="0.0075 0.0075 0.011"/>'
        + base
        + led
        + button
        + hood
        + "</body>"
    )
    return body + rack


def bindings(p="steriliser", min_l=0.08, cycle_s=360.0):
    specs = [
        dict(
            name=f"{p}_hood_stay",
            type="StopDetent",
            bind=dict(joint=f"{p}_hood", spring=f"{p}_hood"),
            params=dict(stops=[0.0, math.radians(OPEN_DEG)], labels=["shut", "open"], torque=0.36),
        ),
        dict(
            name=f"{p}_button",
            type="SpringReturnButton",
            bind=dict(joint=f"{p}_button", spring=f"{p}_button", damping=f"{p}_button"),
            params=dict(force=2.4),
        ),
        dict(
            name=f"{p}_reservoir",
            type="LiquidContainer",
            bind=dict(opening=f"{p}_reservoir_mouth", closed=f"{p}.hood_shut"),
            params=dict(radius=RES_R, height=RES_DEPTH, capacity_l=0.25, volume_l=0.0),
        ),
        dict(
            name=p,
            type="S06SteriliserCycle",
            bind=dict(
                press=f"{p}_button.press_count", hood=f"{p}_hood", water=f"{p}_reservoir.volume_l", indicator=f"{p}_led"
            ),
            params=dict(min_l=min_l, cycle_s=cycle_s),
        ),
    ]
    frames = {f"{p}_reservoir_mouth": dict(body=f"{p}_unit", pos=(0, 0, BASE_H + RES_DEPTH))}
    return specs, frames


@register
class S06SteriliserCycle(Behavior):
    """Timed steam cycle started by the physical button; refuses (and says why) with the hood open or too little water."""

    every_s = 0.01
    contract = "Hood hinge (0 = shut), a press counter observable (SpringReturnButton.press_count), a water volume observable (LiquidContainer.volume_l)."
    inputs = dict(
        press=In("observable", "button press counter"),
        hood=In("joint_pos", "hood hinge"),
        water=In("observable", "reservoir volume (L)"),
        t=In("time"),
    )
    outputs = dict(indicator=Out("emission", "front LED: off, amber on refusal, steady green running, white done"))
    params = dict(
        cycle_s=(360.0, "s", "cycle duration (design value)"),
        min_l=(0.08, "L", "least water to start"),
        shut_deg=(2.0, "°", "hood within this of 0 counts as shut"),
    )
    observables = dict(
        hood_shut=Obs("bool", "", "hood shut"),
        water_ok=Obs("bool", "", "reservoir holds at least min_l"),
        running=Obs("bool", "", "cycle running"),
        done=Obs("bool", "", "a cycle finished and the hood has not been opened since"),
        started_count=Obs("int", "times", "accepted starts"),
        refused=Obs("str", "", "why the last press was refused: hood_open, no_water, running or empty"),
        elapsed_s=Obs("float", "s", "running time of this cycle"),
        remaining_s=Obs("float", "s", "time left in this cycle"),
    )

    def setup(self, info):
        self.s.update(
            hood_shut=True,
            water_ok=False,
            running=False,
            done=False,
            started_count=0,
            refused="",
            elapsed_s=0.0,
            remaining_s=0.0,
            _press=0,
            _t0=0.0,
            _amber_until=0.0,
            _lamp="idle",
        )
        return dict(indicator=0.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        shut = abs(math.degrees(inp["hood"])) <= p["shut_deg"]
        water_ok = inp["water"] >= p["min_l"]
        press = int(inp["press"])
        if press > s["_press"]:
            if s["running"]:
                s["refused"] = "running"
            elif not shut:
                s["refused"] = "hood_open"
            elif not water_ok:
                s["refused"] = "no_water"
            else:
                s.update(
                    running=True,
                    done=False,
                    refused="",
                    _t0=inp["t"],
                    elapsed_s=0.0,
                    started_count=s["started_count"] + 1,
                )
            if s["refused"] in ("hood_open", "no_water"):
                s["_amber_until"] = inp["t"] + 2.0
            elif not s["refused"]:
                s["_amber_until"] = 0.0
        s["_press"] = press
        if s["running"]:
            if not shut:  # opening the hood aborts the cycle
                s.update(running=False, done=False)
            else:
                s["elapsed_s"] = inp["t"] - s["_t0"]
                if s["elapsed_s"] >= p["cycle_s"]:
                    s.update(running=False, done=True)
        elif not shut:
            s["done"] = False
        s["remaining_s"] = max(p["cycle_s"] - s["elapsed_s"], 0.0) if s["running"] else 0.0
        s.update(hood_shut=bool(shut), water_ok=bool(water_ok))
        lamp = (
            "running" if s["running"] else "done" if s["done"] else "amber" if inp["t"] < s["_amber_until"] else "idle"
        )
        if lamp != s["_lamp"]:
            s["_lamp"] = lamp
            # Both renderers expect brightness first, followed by linear RGB.
            levels = {
                "running": [1.0, 0.12, 0.94, 0.35],
                "done": [0.6, 1.0, 1.0, 0.95],
                "amber": [0.95, 1.0, 0.35, 0.035],
                "idle": 0.0,
            }
            return dict(indicator=levels[lamp])
