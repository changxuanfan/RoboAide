"""S06 diaper pail.

A pedal pail 0.30 m across and 0.55 m high (design target), standing free on rubber feet (3.2 kg empty). A foot pedal
(`<p>_pedal`, 0..25 deg, return spring) is coupled to the lid (`<p>_lid`, 0..80 deg) by a joint-coupling equality (lid = 3.2 x
pedal, the usual pedal-bin coupling). The lid closes onto a gasket ring by its own weight when the pedal is released; shut it
is sealed (odour seal). Things dropped through the open lid land inside the thin-walled bin; `S06DiaperPail` counts the listed items
inside the bin, reports sealed / open time / full. A thing dropped on the shut lid stays outside.
The removable drawstring liner (task card `empty-diaper-pail`): a light thin-walled bag (free body `<p>_liner`, 40 g, plastic film as a
rigid shell) standing in the bin, with a drawstring (`<p>_liner_tie`, slide 0..0.10 m up from the hem, held where it is pulled by
friction): pulled at least 7 cm it reads cinched. Lifting the liner carries what is in it. The lid weighs 0.32 kg
so the least steady foot force past 60 deg is 20-25 N.
"""

import math

from robocare.behaviors.core import Behavior, In, Obs, Out, register
from robocare.physics.materials import spring_damping

from .common import LIMIT, METAL, WHITE, box, cyl, published_parts, quat_z, ring, v

ASSET = "diaper_pail"

R_OUT, R_IN, H = 0.150, 0.140, 0.52
K = 3.2  # lid angle per pedal angle
LID_MASS = 0.32  # kg (pedal-bin lids about 0.25-0.35 kg); 0.40 needed 26-30 N at the pedal
LINER_R, LINER_WALL, LINER_TOP, LINER_M = 0.130, 0.002, 0.50, 0.04
TIE_TRAVEL, CINCH = 0.10, 0.07


parts = published_parts(
    ASSET,
    "diaper_pail",
    "final look, same joint names as the prototype below; root body <p>_bin, the drawstring liner "
    "its own free root <p>_liner.",
)


def xml(p="diaper_pail", pos=(0, 0, 0), yaw=0.0, liner=True):
    """The pail and (liner=True) its drawstring liner standing in it (a sibling free body)."""
    return _pail(p, pos, yaw) + (liner_xml(p, pos, yaw) if liner else "")


def _pail(p="diaper_pail", pos=(0, 0, 0), yaw=0.0):
    body = (
        cyl(f"{p}_floor", (0, 0, 0.01), R_OUT, 0.01, WHITE, 'friction="0.9 0.005 0.0001"')
        + ring(f"{p}_wall", (0, 0), R_IN, R_OUT - R_IN, 0.02, H, n=18, rgba=WHITE)
        + ring(f"{p}_gasket", (0, 0), R_IN - 0.006, 0.006, H - 0.004, H, n=18, rgba="0.55 0.58 0.6 1")
    )
    lid = (
        f'<body name="{p}_lid_body" pos="{v(0, R_OUT, H + 0.001)}">'
        f'<inertial pos="0 {-R_OUT} 0.006" mass="{LID_MASS}" diaginertia="0.0018 0.0018 0.0036"/>'
        f'<joint name="{p}_lid" type="hinge" axis="-1 0 0" range="0 105" {LIMIT} damping="0.05" armature="1e-3"/>'
        + cyl(f"{p}_lid_disk", (0, -R_OUT, 0.006), R_OUT + 0.004, 0.006, WHITE)
        + "</body>"
    )
    pedal = (
        f'<body name="{p}_pedal_body" pos="{v(0, -R_OUT + 0.03, 0.045)}">'
        f'<inertial pos="0 -0.05 0" mass="0.15" diaginertia="1e-4 1e-4 1e-4"/>'
        f'<joint name="{p}_pedal" type="hinge" axis="1 0 0" range="0 25" {LIMIT} stiffness="0.6" springref="-8" damping="{spring_damping(0.05, 0.6):g}" armature="1e-3"/>'
        + box(f"{p}_pedal_plate", (0, -0.065, 0), (0.06, 0.035, 0.006), METAL, 'friction="0.9 0.005 0.0001"')
        + "</body>"
    )
    return (
        f'<body name="{p}" pos="{v(*pos)}" quat="{quat_z(yaw)}"><freejoint name="{p}_free"/>'
        f'<inertial pos="0 0 0.22" mass="2.65" diaginertia="0.06 0.06 0.03"/>' + body + lid + pedal + "</body>"
    )


def liner_xml(p="diaper_pail", pos=(0, 0, 0), yaw=0.0):
    """The drawstring liner standing in the bin (its own free body; pos = the pail's origin)."""
    tie = (
        f'<body name="{p}_liner_tie_body" pos="{v(0, -(LINER_R - 0.016), LINER_TOP)}">'
        f'<inertial pos="0 0 0" mass="0.005" diaginertia="1e-7 1e-7 1e-7"/>'
        f'<joint name="{p}_liner_tie" type="slide" axis="0 0 1" range="0 {TIE_TRAVEL}" {LIMIT} damping="0.5" frictionloss="0.6" armature="0.02"/>'
        f'<geom name="{p}_liner_tie_loop" type="capsule" fromto="-0.02 -0.004 0.012 0.02 -0.004 0.012" size="0.003" rgba="0.95 0.95 0.95 1"/>'
        f"</body>"
    )
    walls = ring(
        f"{p}_liner_wall",
        (0, 0),
        LINER_R - LINER_WALL,
        LINER_WALL,
        0.024,
        LINER_TOP,
        n=18,
        rgba="0.92 0.93 0.95 0.9",
        extra='mass="0.0015" friction="0.5 0.005 0.0001"',
    )
    return (
        f'<body name="{p}_liner" pos="{v(*pos)}" quat="{quat_z(yaw)}"><freejoint name="{p}_liner_free"/>'
        + cyl(f"{p}_liner_floor", (0, 0, 0.0225), LINER_R - 0.002, 0.0015, "0.92 0.93 0.95 1", 'mass="0.012"')
        + walls
        + tie
        + "</body>"
    )


def equality(p="diaper_pail"):
    return f'<joint name="{p}_link" joint1="{p}_lid" joint2="{p}_pedal" polycoef="0 {K} 0 0 0" solimp="0.99 0.999 0.001 0.5 2"/>'  # pedal_bin's link (stiffer than the earlier 0.01)


def bindings(p="diaper_pail", items=(), liner=True):
    bind = dict(lid=f"{p}_lid", pedal=f"{p}_pedal", bin=f"{p}_bin", items=list(items), link=f"{p}_link")
    frames = {f"{p}_bin": dict(body=f"{p}_bin", pos=(0, 0, 0.02))}
    if liner:
        bind.update(liner=f"{p}_liner_floor", tie=f"{p}_liner_tie")
        frames[f"{p}_liner_floor"] = dict(body=f"{p}_liner", pos=(0, 0, 0.024))
    return [dict(name=p, type="S06DiaperPail", bind=bind)], frames


def diaper_xml(name, pos):
    """A rolled used diaper: 0.12 x 0.10 x 0.05 m, 0.15 kg (design values)."""
    return (
        f'<body name="{name}" pos="{v(*pos)}"><freejoint/>'
        f'<geom type="box" size="0.06 0.05 0.025" mass="0.15" rgba="0.96 0.95 0.9 1" friction="0.6 0.005 0.0001" condim="4"/></body>'
    )


@register
class S06DiaperPail(Behavior):
    """Lid angle and seal, pedal travel, items inside the bin, open time; the one-way pedal linkage; the liner."""

    every_s = 0.008
    contract = (
        "Lid and pedal hinges coupled by an equality; a frame bin at the inside floor centre; items as free bodies."
    )
    inputs = dict(
        lid=In("joint_pos", "lid hinge"),
        pedal=In("joint_pos", "pedal hinge"),
        bin=In("frame_pose", "inside floor centre"),
        items=In("body_pose", "things that may go in", many=True, required=False),
        t=In("time"),
        liner=In("frame_pose", "liner floor centre", required=False),
        tie=In("joint_pos", "liner drawstring", required=False),
    )
    outputs = dict(
        link=Out(
            "equality_active",
            "pedal-lid linkage: on while the lid rests on the pedal rod, off while the lid is ahead of it",
            required=False,
        )
    )
    params = dict(
        radius=(R_IN, "m", "inside radius"),
        height=(H - 0.02, "m", "inside height"),
        seal_deg=(2.0, "°", "lid within this is sealed"),
        capacity=(25, "items", "full at this count (design: about a day and a half of diapers)"),
    )
    observables = dict(
        lid_deg=Obs("float", "°", "lid opening"),
        pedal_deg=Obs("float", "°", "pedal travel"),
        sealed=Obs("bool", "", "lid shut on its gasket"),
        count=Obs("int", "items", "listed items inside"),
        full=Obs("bool", "", "count at capacity"),
        open_s=Obs("float", "s", "how long the lid has been open now"),
        liner_in=Obs("bool", "", "the liner stands in the bin (floor within 3 cm of the bin floor, centred)"),
        liner_count=Obs("int", "items", "listed items inside the liner"),
        liner_cinched=Obs("bool", "", "drawstring pulled at least 7 cm"),
        linked=Obs(
            "bool", "", "lid resting on the pedal rod (false while it is swung open by hand, e.g. for a bag change)"
        ),
    )

    watch = tuple(key for key in inputs if key != "t")

    def _active(self):
        # Both the open timer and the linkage dwell integrate sampled time.
        return not self.s["sealed"] or self.s.get("_stop_s", 0.0) > 0

    def setup(self, info):
        self.s.update(
            lid_deg=0.0,
            pedal_deg=0.0,
            sealed=True,
            count=0,
            full=False,
            open_s=0.0,
            liner_in=False,
            liner_count=0,
            liner_cinched=False,
            linked=True,
        )
        return dict(link=1)

    def step(self, inp, dt):
        s, p = self.s, self.p
        pos, R = inp["bin"]
        n = 0
        for q, _ in inp.get("items") or []:
            loc = R.T @ (q - pos)
            n += int(loc[0] ** 2 + loc[1] ** 2 < p["radius"] ** 2 and 0 <= loc[2] <= p["height"])
        lid = math.degrees(inp["lid"])
        sealed = abs(lid) <= p["seal_deg"]
        s.update(
            lid_deg=lid,
            pedal_deg=math.degrees(inp["pedal"]),
            sealed=bool(sealed),
            count=n,
            full=n >= p["capacity"],
            open_s=0.0 if sealed else s["open_s"] + dt,
        )
        # the pedal works the lid through a rod that only pushes (pedal-bin lid = k x pedal). A hand swinging the lid on
        # (bag change) or a hard stamp drives the pedal onto its 25 deg stop, which a steady foot (30 N: 23.3 deg) does not reach: the
        # lid then leaves the rod and moves freely (up to 105 deg, where it rests over-centre) until it falls back onto the rod
        ped = math.degrees(inp["pedal"])
        on = s["linked"]
        s["_stop_s"] = s.get("_stop_s", 0.0) + dt if ped >= 24.6 else 0.0
        if on and s["_stop_s"] >= 0.3:  # held on the stop (a hand on the lid), not a bump
            on = False
        elif not on and lid <= K * ped + 0.5:
            on = True
        out = None
        if on != s["linked"]:
            s["linked"] = on
            if "link" in self._bind:
                out = dict(link=int(on))
        if inp.get("liner") is not None:
            lq, lR = inp["liner"]
            rel = R.T @ (lq - pos)
            s["liner_in"] = bool(rel[0] ** 2 + rel[1] ** 2 < 0.02**2 and abs(rel[2] - 0.004) < 0.03)
            k = 0
            for q, _ in inp.get("items") or []:
                loc = lR.T @ (q - lq)
                k += int(loc[0] ** 2 + loc[1] ** 2 < (LINER_R - LINER_WALL) ** 2 and 0 <= loc[2] <= LINER_TOP)
            s["liner_count"] = k
            s["liner_cinched"] = bool(inp.get("tie", 0.0) >= CINCH)
        return out
