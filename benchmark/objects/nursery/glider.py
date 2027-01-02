"""Nursing glider with a spring-supported cushion and a mechanical glide lock.

The seat assembly (seat, arms, back) rides on the slide `<p>_glide` (+-60 mm along the sitter's facing axis, centring spring
600 N/m, damping 60 N s/m: the parallel-link glide of a real glider). The lock lever `<p>_lock` (hinge, 0 free .. 40 deg locked,
`StopDetent` holds either end) switches the weld `<p>_glide_lock` (seat to base at the build pose, i.e. the glide centred) that holds
the glide at its centre (`S06GliderLock`). A weld rather than a joint equality: the behaviour layer's equality inputs and outputs
address welds and connects by their bodies.
The seat cushion is a spring-column surface (as every surface people sit on: columns with contact priority over the person).
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register
from robocare.physics import materials

from .common import column_tendons, published

ASSET = "nursing_glider"
SEAT = dict(
    x=(-0.245, 0.245),
    y=(-0.235, 0.215),
    top=0.45,
    depth=0.08,
    ny=5,
    pitch_x=0.098,
    k_area=1.5e5,
    tau=0.03,
    mass_area=2.0,
    travel=0.06,
    friction=materials.friction("cover_spring_surface"),
)  # named material


def parts(p="glider", pos=(0, 0, 0), yaw=0.0, fixed=False):
    """(world fragment, mesh assets, contact): the published glider (free on its runners) with the seat cushion's columns on <p>_seat."""
    from robocare.physics import soft_surface

    frag, mesh, contact = published(ASSET, p, pos, yaw, fixed)
    c = SEAT
    col = soft_surface.column_surface(
        f"{p}_cushion",
        [
            dict(
                body=f"{p}_seat",
                pos=(0.0, (c["y"][0] + c["y"][1]) / 2, c["top"]),
                quat=(1.0, 0.0, 0.0, 0.0),
                x=c["x"],
                y=((c["y"][0] - c["y"][1]) / 2, (c["y"][1] - c["y"][0]) / 2),
                depth=c["depth"],
            )
        ],
        c["ny"],
        c["pitch_x"],
        c["k_area"],
        tau=c["tau"],
        mass_area=c["mass_area"],
        couple=0.0,
        travel=c["travel"],
        friction=c["friction"],
        priority=1,
        condim=3,
    )
    tag = f'<body name="{p}_seat"'
    i = frag.index(tag)
    k = frag.index(">", i) + 1
    frag = frag[:k] + col["inserts"][f"{p}_seat"] + frag[k:]
    contact += soft_surface.column_excludes(col["info"], [f"{p}_seat", f"{p}_base"])
    contact += column_tendons(col["info"])  # neighbour coupling, couple 2.0 as the crib
    return frag, mesh + col["asset"], contact


def equality(p="glider"):
    return f'<weld name="{p}_glide_lock" body1="{p}_seat" body2="{p}_base" solref="0.02 1" active="false"/>'


def bindings(p="glider"):
    specs = [
        dict(
            name=f"{p}_lock_stay",
            type="StopDetent",
            bind=dict(joint=f"{p}_lock", spring=f"{p}_lock"),
            params=dict(stops=[0.0, math.radians(40.0)], labels=["free", "locked"], torque=0.25),
        ),
        dict(name=p, type="S06GliderLock", bind=dict(lock=f"{p}_lock", glide=f"{p}_glide", eq=f"{p}_glide_lock")),
    ]
    return specs, {}


@register
class S06GliderLock(Behavior):
    """Glide lock lever -> joint equality holding the glide at its centre; reports the glide offset."""

    every_s = 0.01
    contract = (
        "Hinge <p>_lock (0 free, 40 deg locked), slide <p>_glide, weld <p>_glide_lock seat-base (inactive at build)."
    )
    inputs = dict(lock=In("joint_pos", "lock lever"), glide=In("joint_pos", "seat glide"))
    outputs = dict(eq=Out("equality_active", "glide lock weld: on while the lever is down"))
    params = dict(engage_deg=(30.0, "°", "the lever past this locks"))
    observables = dict(
        locked=Obs("bool", "", "glide locked"),
        glide_mm=Obs("float", "mm", "seat offset along its glide"),
        lever_deg=Obs("float", "°", "lock lever angle"),
    )

    def setup(self, info):
        self.s.update(locked=False, glide_mm=0.0, lever_deg=0.0)
        return dict(eq=False)

    def step(self, inp, dt):
        s = self.s
        deg = math.degrees(float(inp["lock"]))
        locked = deg >= self.p["engage_deg"]
        was = s["locked"]
        s.update(locked=bool(locked), glide_mm=1000.0 * float(inp["glide"]), lever_deg=deg)
        if locked != was:
            return dict(eq=bool(locked))


def set_state(model, data, p="glider", locked=False):
    """Opening state: the glide lock lever down (40 deg) with its weld on, or free. A seated person's opening locks it (a carer
    settling into a glider puts the lever down; free, the seat glides under her while the opening settles)."""
    import math

    import mujoco

    j = model.joint(f"{p}_lock")
    data.qpos[j.qposadr[0]] = math.radians(40.0) if locked else 0.0
    data.eq_active[model.equality(f"{p}_glide_lock").id] = 1 if locked else 0
    mujoco.mj_forward(model, data)
