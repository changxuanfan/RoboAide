"""Functional prototypes of S05's mechanisms: the joints, limits, springs, contacts and behaviour bindings of each device,
with placeholder looks (plain primitives in neutral colours, group 0, marked "placeholder"). They carry the mechanism parameters and
are verified by the room's affordance bench (state settable and readable,
works under load, a negative case). When an object's final look is published its asset keeps these
joint names, ranges and behaviour bindings; only the geometry changes, and the affordance test is run again.

Units: metres, kilograms; hinge ranges and euler angles in degrees (the model compiler's default).
"""

from dataclasses import dataclass, field

from robocare.physics import materials

PLACEHOLDER = dict(
    wood="0.72 0.58 0.42 1",
    light="0.86 0.84 0.80 1",
    dark="0.25 0.26 0.27 1",
    metal="0.62 0.62 0.60 1",
    glass="0.75 0.88 0.92 0.25",
    blue="0.25 0.38 0.62 1",
    sage="0.62 0.70 0.60 1",
    red="0.75 0.30 0.25 1",
    yellow="0.90 0.75 0.30 1",
    water="0.35 0.55 0.75 0.5",
)


# Friction comes from the materials table (a fixed default such as 0.6 is no material's): material= names it, else the
# placeholder colour's usual material; an explicit friction= still wins (the feeder chute and trays).
COLOR_MATERIAL = dict(wood="wood_finished", metal="stainless", glass="glass")


def _friction(material, color, friction):
    return (
        friction
        if friction is not None
        else materials.friction(material or COLOR_MATERIAL.get(color, materials.DEFAULT))
    )


def f(v):
    return (
        " ".join(f"{x:.5g}" for x in v)
        if isinstance(v, (list, tuple))
        else (f"{v:.5g}" if isinstance(v, float) else str(v))
    )


def attrs(**kw):
    return " ".join(f'{k.rstrip("_")}="{f(v)}"' for k, v in kw.items() if v is not None)


def box(name, pos, half, color="light", mass=None, friction=None, condim=None, collide=True, material=None, **kw):
    """A box geom; collide=False makes it look-only (group 2, no contact)."""
    c = PLACEHOLDER.get(color, color)
    extra = {} if collide else dict(contype=0, conaffinity=0, group=2)
    return f"<geom {attrs(name=name, type='box', pos=pos, size=half, rgba=c, mass=mass, friction=_friction(material, color, friction), condim=condim, **extra, **kw)}/>"


def cyl(
    name, pos, radius, half_h, color="light", mass=None, friction=None, condim=None, collide=True, material=None, **kw
):
    c = PLACEHOLDER.get(color, color)
    extra = {} if collide else dict(contype=0, conaffinity=0, group=2)
    return f"<geom {attrs(name=name, type='cylinder', pos=pos, size=(radius, half_h), rgba=c, mass=mass, friction=_friction(material, color, friction), condim=condim, **extra, **kw)}/>"


def sphere(name, pos, r, color="light", mass=None, condim=6, **kw):
    c = PLACEHOLDER.get(color, color)
    return f"<geom {attrs(name=name, type='sphere', pos=pos, size=(r,), rgba=c, mass=mass, condim=condim, **kw)}/>"


def joint(name, type_, axis, range_=None, **kw):
    return (
        f"<joint {attrs(name=name, type=type_, axis=axis, range=range_, limited=('true' if range_ else None), **kw)}/>"
    )


def body(name, pos, inner, euler=None, quat=None, mocap=None):
    return f"<body {attrs(name=name, pos=pos, euler=euler, quat=quat, mocap=mocap)}>{inner}</body>"


def free(name):
    return f'<freejoint name="{name}_free"/>'


@dataclass
class Proto:
    """A device prototype: model text and behaviour wiring."""

    name: str
    world: str = ""
    actuator: str = ""
    equality: str = ""
    contact: str = ""
    bindings: list = field(default_factory=list)
    frames: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)  # joint names, constants the tests and the room adapter read
    assets: str = ""  # <asset> entries (collision meshes) of published objects in the world text

    def __add__(self, o):
        return Proto(
            f"{self.name}+{o.name}",
            self.world + o.world,
            self.actuator + o.actuator,
            self.equality + o.equality,
            self.contact + o.contact,
            self.bindings + o.bindings,
            {**self.frames, **o.frames},
            {**self.fields, **o.fields},
            {**self.info, **o.info},
            self.assets + o.assets,
        )


def frame(body_, pos=(0, 0, 0), quat=(1, 0, 0, 0)):
    return dict(body=body_, pos=list(pos), quat=list(quat))
