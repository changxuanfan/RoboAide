"""Shared helpers for the S06 mechanism prototypes (placeholder looks: plain geoms, no published look yet).

Every prototype writes MJCF in the room's convention: hinge ranges in degrees (the room compiles with MuJoCo's default angle unit),
slide ranges in metres, yaw as a quaternion. A prototype is placed by a `step` row of the layout table and binds its behaviours
through `bindings(prefix)`; the final asset keeps the joint names, so the bindings and tests carry over.
"""
import math

WOOD = "0.78 0.64 0.47 1"
WOOD_DARK = "0.62 0.48 0.33 1"
METAL = "0.30 0.30 0.32 1"
WHITE = "0.93 0.93 0.91 1"
FABRIC = "0.90 0.88 0.82 1"


def v(*xs):
    return " ".join(f"{x:.6g}" for x in xs)


def quat_z(yaw_deg):
    a = math.radians(yaw_deg) / 2
    return v(math.cos(a), 0, 0, math.sin(a))


def box(name, pos, half, rgba=WOOD, extra=""):
    return f'<geom name="{name}" type="box" pos="{v(*pos)}" size="{v(*half)}" rgba="{rgba}" {extra}/>'


def cyl(name, pos, r, half_h, rgba=WHITE, extra=""):
    return f'<geom name="{name}" type="cylinder" pos="{v(*pos)}" size="{v(r, half_h)}" rgba="{rgba}" {extra}/>'


def ring(name, centre, r_in, wall, z0, z1, n=12, rgba=WHITE, extra=""):
    """Thin cylindrical wall of n boxes (containers: walls follow the visual, so containers get thin walls)."""
    out, rm, hh = [], r_in + wall / 2, (z1 - z0) / 2
    seg = 2 * (r_in + wall) * math.tan(math.pi / n) + 0.002
    for i in range(n):
        a = 2 * math.pi * i / n
        q = v(math.cos(a / 2), 0, 0, math.sin(a / 2))
        out.append(f'<geom name="{name}_{i}" type="box" pos="{v(centre[0] + rm * math.cos(a), centre[1] + rm * math.sin(a), z0 + hh)}" '
                   f'quat="{q}" size="{v(wall / 2, seg / 2, hh)}" rgba="{rgba}" {extra}/>')
    return "".join(out)


NC = 'contype="0" conaffinity="0"'

# Joint-limit softness of the room's light-part rule (5 ms 1.5, impedance 0.99-0.9999): without it a limit on a
# 15 g tongue gives way 3 mm under 2.6 N, because limit stiffness follows the joint's effective inertia.
from roboaide.physics import materials  # the class table's limit constants

LIMIT = f'solreflimit="{materials.LIMIT_SOLREF}" solimplimit="{materials.LIMIT_SOLIMP_LIGHT}"'


def published(asset_name, p, pos=(0, 0, 0), yaw=0.0, fixed=False):
    """A device whose final look is a published asset (assets/objects/<asset_name>): (world fragment, mesh assets, contact) for the
    instance prefix p, placed with its asset origin at pos. Body and joint names are p + '_' + the asset's names, so the prototype's
    joint names (p_dial, p_rail, ...) carry over."""
    from roboaide.physics import selfcollide
    from roboaide.physics.asset import Asset
    a = Asset(asset_name)
    frag = a.body_xml(pos=pos, yaw=yaw, fixed=fixed, prefix=p)
    return frag, a.asset_xml, a.contact_xml() + selfcollide.contact_xml(a, p, fixed=fixed, body_xml=frag)


def published_parts(asset_name, prefix, about):
    """A device module's parts() for a device that is just its published asset: parts(p, pos, yaw, fixed) -> published(...).
    about: what the module's parts() documents (its root body, free parts, where pos is)."""
    def parts(p=prefix, pos=(0, 0, 0), yaw=0.0, fixed=False):
        return published(asset_name, p, pos, yaw, fixed)
    parts.__doc__ = f"(world fragment, mesh assets, contact) of the published asset `{asset_name}`: {about}"
    return parts


COLUMNS = True          # set by room.build from the opening option columns (on | off)


def columns_on():
    """Spring-column soft surfaces on (default) or a rigid slab of the same footprint in their place (opening columns=off: for measuring
    the columns' cost; they stay on unless they cost more than about 5 ms all-awake)."""
    return COLUMNS


def slab_geom(name, centre, half, friction=(0.9, 0.02, 0.003)):
    """A rigid box in place of a column surface: centre (x, y, z of its top) and half extents (hx, hy, hz) in the host body's frame."""
    x, y, ztop = centre
    hx, hy, hz = half
    return (f'<geom name="{name}" type="box" pos="{x:.6g} {y:.6g} {ztop - hz:.6g}" size="{hx:.6g} {hy:.6g} {hz:.6g}" '
            f'friction="{friction[0]} {friction[1]} {friction[2]}" priority="1" condim="3" group="3" rgba="0 0 0 0"/>')


# Spring-column coupling (S01's couple 2.0, measured on the crib mattress): a spring and damper
# between each pair of neighbouring columns, stiffness couple x their mean column stiffness, damping couple_tau x that. Without them
# a small load sinks one column alone. roboaide/physics/soft_surface.py has the shared soft-surface writer.
COUPLE, COUPLE_TAU = 2.0, 0.03


def column_tendons(info, couple=COUPLE, couple_tau=COUPLE_TAU):
    """<fixed> tendons coupling the neighbouring columns of a soft_surface.column_surface (its info), for the contact string
    (</contact><tendon>..</tendon><contact>, as S01's soft.py does: the room model has no tendon slot)."""
    out = []
    for a, b in info["neighbors"]:
        ca, cb = info["cols"][a], info["cols"][b]
        kc = couple * 0.5 * (ca["k"] + cb["k"])
        out.append(f'<fixed name="{info["name"]}_t{a}_{b}" stiffness="{kc:.6g}" springlength="0" damping="{couple_tau * kc:.6g}">'
                   f'<joint joint="{ca["joint"]}" coef="1"/><joint joint="{cb["joint"]}" coef="-1"/></fixed>')
    return "</contact><tendon>" + "".join(out) + "</tendon><contact>" if out else ""


# --- room-mode ceiling circuit ------------------------------------------------------------------------------------------------------
from roboaide.behaviors.core import Behavior, Obs, Out, register


@register
class S06FixedLight(Behavior):
    """A light that is simply on at its opening level, for the room-mode downlights: the single-room stand-in enclosure has no wall
    plates, so nothing switches them and nothing would write their look target (<light>_glow: the light object and the kit lens,
    presets.downlight_lens). It writes the target once at the start. In home mode the shell's rockers drive a Lamp per downlight and
    bindings.make drops this one."""
    fields = ()
    contract = "Bind light to the light's look target (<light>_glow)."
    inputs = dict()
    outputs = dict(light=Out("emission", "the light's look target"))
    observables = dict(lit=Obs("bool", "", "on at its opening level"))
    params = dict(level=(1.0, "", "level 0..1 (the opening's preset factor)"), color=([1.0, 1.0, 1.0], "", "light colour r,g,b"))

    def setup(self, info):
        self.s.update(lit=False, _done=False)

    def step(self, inp, dt):
        if self.s["_done"]:
            return None
        self.s.update(_done=True, lit=float(self.p["level"]) > 0.0)
        return dict(light=[float(self.p["level"])] + [float(c) for c in self.p["color"]])
