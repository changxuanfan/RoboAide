"""S06 wipes warmer, functional prototype (placeholder look).

A plastic box 0.24 x 0.14 x 0.11 m (design target) with a hinged lid (`<p>_lid`, 0 shut, 100 deg open, `StopDetent` holds it shut or
open), a power rocker on the right side (`<p>_power`, `BistableRocker`, +15 deg = on) and a tray that takes refill stacks (separate free
bodies, 60 wipes each, listed in `stacks`). `S06WipesWarmer` reads them: a stack lying in the tray counts; with power on and the lid
shut the wipes warm towards 40 C (time constant 15 min, design value: warmers take about 30 min to reach temperature); with the lid
open they cool towards the room; with no stack and power on it reports a dry (empty) heater.
"""
import math

from roboaide.behaviors.core import Behavior, In, Obs, Out, register
from roboaide.physics import materials as _MT

from .common import LIMIT, NC, WHITE, box, published, quat_z, v

ASSET = "wipes_warmer"

HX, HY, H = 0.12, 0.07, 0.11
WALL, FLOOR = 0.004, 0.015


def parts(p="wipes_warmer", pos=(0, 0, 0), yaw=0.0, fixed=False, stack=False):
    """(world fragment, mesh assets, contact) of the published asset `wipes_warmer` (final look, same joint names as the prototype
    below; root body <p>_box). stack=True adds one refill stack <p>_stack in the tray."""
    frag, mesh, contact = published(ASSET, p, pos, yaw, fixed)
    # the published tray floor is 3 mm below the prototype's FLOOR: the stack starts on it (it used to drop 3.0 mm at every start)
    return frag + (stack_xml(f"{p}_stack", (pos[0], pos[1], pos[2] + FLOOR + 0.0175), yaw) if stack else ""), mesh, contact


def xml(p="wipes_warmer", pos=(0, 0, 0), yaw=0.0, stack=False):
    """Early prototype (placeholder look, root body <p>); kept for reference, the room and tests use parts()."""
    """stack=True puts one refill stack (`<p>_stack`) in the tray."""
    g = [box(f"{p}_base", (0, 0, FLOOR / 2), (HX, HY, FLOOR / 2), WHITE),
         box(f"{p}_wall_f", (0, -HY + WALL / 2, H / 2), (HX, WALL / 2, H / 2), WHITE),
         box(f"{p}_wall_b", (0, HY - WALL / 2, H / 2), (HX, WALL / 2, H / 2), WHITE),
         box(f"{p}_wall_l", (-HX + WALL / 2, 0, H / 2), (WALL / 2, HY, H / 2), WHITE),
         box(f"{p}_wall_r", (HX - WALL / 2, 0, H / 2), (WALL / 2, HY, H / 2), WHITE),
         f'<geom name="{p}_led" type="box" pos="{v(0.06, -HY - 0.001, 0.02)}" size="0.004 0.001 0.003" rgba="0.2 0.2 0.2 1" {NC}/>']
    lid = (f'<body name="{p}_lid_body" pos="{v(0, HY, H)}">'
           f'<inertial pos="0 {-HY} 0.005" mass="0.12" diaginertia="2e-4 6e-4 7e-4"/>'
           f'<joint name="{p}_lid" type="hinge" axis="-1 0 0" range="0 100" {LIMIT} damping="0.01" armature="1e-4"/>'
           + box(f"{p}_lid_plate", (0, -HY, 0.005), (HX, HY, 0.005), WHITE)
           + box(f"{p}_lid_tab", (0, -2 * HY - 0.006, 0.004), (0.02, 0.006, 0.004), WHITE) + "</body>")
    rocker = (f'<body name="{p}_power_body" pos="{v(HX + 0.002, 0.02, 0.06)}">'
              f'<inertial pos="0 0 0" mass="0.004" diaginertia="1e-7 1e-7 1e-7"/>'
              f'<joint name="{p}_power" type="hinge" axis="0 1 0" range="-15 15" {LIMIT} damping="0.0005" armature="1e-5"/>'
              + box(f"{p}_power_cap", (0.003, 0, 0), (0.003, 0.008, 0.012), "0.85 0.85 0.85 1") + "</body>")
    return (f'<body name="{p}" pos="{v(*pos)}" quat="{quat_z(yaw)}"><freejoint name="{p}_free"/>'
            f'<inertial pos="0 0 0.04" mass="0.55" diaginertia="0.0012 0.003 0.0035"/>' + "".join(g) + lid + rocker + "</body>"
            + (stack_xml(f"{p}_stack", (pos[0], pos[1], pos[2] + FLOOR + 0.0205), yaw) if stack else ""))


def stack_xml(name, pos, yaw=0.0):
    """A refill stack of 60 wipes in its band (0.18 x 0.09 x 0.04 m, 0.35 kg)."""
    return (f'<body name="{name}" pos="{v(*pos)}" quat="{quat_z(yaw)}"><freejoint name="{name}_free"/>'          # named: the settle stores it in room_state
            f'<geom type="box" size="0.09 0.045 0.02" mass="0.35" rgba="0.95 0.95 0.97 1" friction="{_MT.friction_str("fabric")}" condim="4"/></body>')   # wet nonwoven wipes: fabric 0.5 (cloth on plastic 0.4-0.6), was a 0.6 literal


def set_state(model, data, p="wipes_warmer", power_on=False):
    """Opening state: the power rocker on its off (lower) or on (upper) limit. It is bistable, so a rocker left mid-travel (qpos0 0,
    or the settle's value: the settle runs without behaviours and the rocker rolls onto its on limit) picks a side at random."""
    import mujoco
    j = model.joint(f"{p}_power")
    data.qpos[j.qposadr[0]] = model.jnt_range[j.id][1 if power_on else 0]
    data.qvel[j.dofadr[0]] = 0.0
    mujoco.mj_forward(model, data)


def bindings(p="wipes_warmer", stacks=()):
    specs = [
        dict(name=f"{p}_lid_stay", type="StopDetent", bind=dict(joint=f"{p}_lid", spring=f"{p}_lid"),
             params=dict(stops=[0.0, math.radians(100.0)], labels=["shut", "open"], torque=0.06)),
        dict(name=f"{p}_power", type="BistableRocker", bind=dict(joint=f"{p}_power", spring=f"{p}_power", damping=f"{p}_power"),
             params=dict(torque=0.02)),
        dict(name=p, type="S06WipesWarmer", bind=dict(lid=f"{p}_lid", power=f"{p}_power", tray=f"{p}_tray", stacks=list(stacks), led=f"{p}_led")),
    ]
    return specs, {f"{p}_tray": dict(body=f"{p}_box", pos=(0, 0, FLOOR))}


@register
class S06WipesWarmer(Behavior):
    """Wipes warmer state: power, lid, stacks in the tray (count), wipes temperature, dry-heater warning, LED."""
    every = 10
    fields = ("power", "heat")
    contract = "Lid hinge (0 shut), power rocker hinge (upper limit = on), a tray frame at the tray floor centre, refill stacks as free bodies."
    inputs = dict(lid=In("joint_pos", "lid hinge"), power=In("joint_pos", "power rocker"), tray=In("frame_pose", "tray floor centre"),
                  stacks=In("body_pose", "refill stacks", many=True, required=False), t=In("time"))
    outputs = dict(led=Out("emission", "power LED"))
    params = dict(sheets_per_stack=(60, "wipes", "wipes in one refill stack"), target_c=(40.0, "°C", "wipes temperature with the lid shut"),
                  tau_s=(900.0, "s", "warming time constant (design value)"), warm_c=(35.0, "°C", "warm enough to use"),
                  tray_half=((0.112, 0.062, 0.10), "m", "tray inner half-size (x, y, height)"), on_deg=(7.0, "°", "rocker beyond this is on"),
                  shut_deg=(3.0, "°", "lid within this counts as shut"), socket=("battery", "", "power node; 'battery' (default): battery powered (no cords or plugs)"))
    observables = dict(power_on=Obs("bool", "", "switched on and powered"), lid_shut=Obs("bool", "", "lid shut"),
                       loaded=Obs("bool", "", "at least one stack in the tray"), count=Obs("int", "wipes", "wipes in the tray"),
                       wipes_temp_c=Obs("float", "°C", "temperature of the wipes"), warm=Obs("bool", "", "loaded, lid shut and at least warm_c"),
                       dry_on_s=Obs("float", "s", "time switched on with an empty tray"))

    def setup(self, info):
        self.f["power"].add(self.name, parent=self.p["socket"])
        self.s.update(power_on=False, lid_shut=True, loaded=False, count=0, wipes_temp_c=22.0, warm=False, dry_on_s=0.0)
        return dict(led=0.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        on = math.degrees(inp["power"]) >= p["on_deg"] and self.f["power"].powered(self.name)
        shut = abs(math.degrees(inp["lid"])) <= p["shut_deg"]
        pos, R = inp["tray"]
        n = 0
        for q, _ in (inp.get("stacks") or []):
            loc = R.T @ (q - pos)
            n += int(abs(loc[0]) <= p["tray_half"][0] and abs(loc[1]) <= p["tray_half"][1] and 0 <= loc[2] <= p["tray_half"][2])
        room = self.f["heat"].temp("room_air")
        teq = (p["target_c"] if shut else room + 0.4 * (p["target_c"] - room)) if on else room
        T = s["wipes_temp_c"] if n else room
        T += (teq - T) * min(1.0, dt / p["tau_s"]) if n else 0.0
        was = s["power_on"]
        s.update(power_on=bool(on), lid_shut=bool(shut), loaded=n > 0, count=n * int(p["sheets_per_stack"]), wipes_temp_c=float(T),
                 warm=bool(n and shut and T >= p["warm_c"]), dry_on_s=s["dry_on_s"] + dt if (on and not n) else 0.0)
        self.f["power"].set_draw(self.name, 7.0 if on else 0.0)
        if on != was:
            return dict(led=[1.0, 1.0, 0.55, 0.15] if on else 0.0)
