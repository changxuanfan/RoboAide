"""Aquarium prototypes: the 60 L tank with a hinged lid and a side feed port, the two-bay dry feeder (S05TwoBayFeeder).

Tank frame: origin at the centre of the inner floor, x along the tank, y towards the back, z up. Inner size 0.630 x 0.294 x 0.360 m,
waterline 0.254 m (47.0 L). The liquid field models containers as cylinders: the tank's radius is chosen so that the cylinder has the
tank's floor area (level in metres = volume / floor area, as in the real tank).
"""

import math

from benchmark.objects.children import room_behaviors  # noqa: F401  (registers the S05 behaviour types)
from benchmark.objects.children.mechanisms_spec import Proto, body, box, cyl, frame, free, joint, sphere
from robocare.physics import materials

HX, HY, H = 0.315, 0.147, 0.36
GLASS = 0.006
WATERLINE = 0.254
AREA = (2 * HX) * (2 * HY)
R_EQ = math.sqrt(AREA / math.pi)
PORT_Y, PORT_Z = (-0.007, 0.059), (0.267, 0.327)
PLUNGER_TRAVEL, PRESSED, RETURNED = 0.026, 0.024, 0.0025


def tank(prefix="aquarium", pos=(0, 0, 0.6), volume_l=None):
    """The tank, fixed (installed on its cabinet), with the lid hinged along the back top edge (0 closed, 100 deg open)."""
    P = prefix
    g = [box(f"{P}_floor", (0, 0, -GLASS / 2), (HX + GLASS, HY + GLASS, GLASS / 2), "glass", mass=4.0)]
    for s, n in ((-1, "front"), (1, "back")):
        g.append(
            box(f"{P}_wall_{n}", (0, s * (HY + GLASS / 2), H / 2), (HX + GLASS, GLASS / 2, H / 2), "glass", mass=2.6)
        )
    g.append(box(f"{P}_wall_left", (-(HX + GLASS / 2), 0, H / 2), (GLASS / 2, HY, H / 2), "glass", mass=1.2))
    # +x wall with the feed port (y PORT_Y, z PORT_Z) cut out
    x = HX + GLASS / 2
    y0, y1 = PORT_Y
    z0, z1 = PORT_Z
    g.append(box(f"{P}_wall_right_a", (x, (-HY + y0) / 2, H / 2), (GLASS / 2, (y0 + HY) / 2, H / 2), "glass", mass=0.5))
    g.append(box(f"{P}_wall_right_b", (x, (y1 + HY) / 2, H / 2), (GLASS / 2, (HY - y1) / 2, H / 2), "glass", mass=0.5))
    g.append(
        box(f"{P}_wall_right_c", (x, (y0 + y1) / 2, z0 / 2), (GLASS / 2, (y1 - y0) / 2, z0 / 2), "glass", mass=0.1)
    )
    g.append(
        box(
            f"{P}_wall_right_d",
            (x, (y0 + y1) / 2, (z1 + H) / 2),
            (GLASS / 2, (y1 - y0) / 2, (H - z1) / 2),
            "glass",
            mass=0.05,
        )
    )
    g.append(box(f"{P}_water_look", (0, 0, WATERLINE / 2), (HX, HY, WATERLINE / 2), "water", collide=False))
    g.append(
        box(
            f"{P}_fill_line_mark",
            (-HX + 0.03, -HY - GLASS - 0.0005, WATERLINE),
            (0.025, 0.0005, 0.0012),
            "red",
            collide=False,
        )
    )
    lid = body(
        f"{P}_lid",
        (0, HY + GLASS, H + 0.004),
        joint(f"{P}_lid_hinge", "hinge", (-1, 0, 0), (0, 100), damping=0.4, armature=0.002)
        + box(f"{P}_lid_panel", (0, -(HY + GLASS), 0.004), (HX + GLASS, HY + GLASS, 0.004), "dark", mass=0.6)
        + box(f"{P}_lid_handle", (0, -2 * (HY + GLASS) + 0.012, 0.014), (0.04, 0.008, 0.006), "metal", mass=0.02),
    )
    world = body(f"{P}_tank", pos, "".join(g) + lid)
    vol = AREA * WATERLINE * 1e3 if volume_l is None else volume_l
    b = [
        dict(
            name=f"{P}_lid", type="CaseLid", bind=dict(lid=f"{P}_lid_hinge"), params=dict(closed_deg=2.0, open_deg=30.0)
        ),
        dict(
            name=P,
            type="LiquidContainer",
            bind=dict(opening=f"{P}_opening", lid=f"{P}_lid_hinge", level=f"{P}_water", steam=f"{P}_steam"),
            params=dict(
                capacity_l=AREA * H * 1e3, radius=R_EQ, height=H, volume_l=vol, temp_c=24.0, q_max=0.5, lid_tol=0.05
            ),
        ),
    ]
    fr = {f"{P}_opening": frame(f"{P}_tank", (0, 0, H)), f"{P}_frame": frame(f"{P}_tank", (0, 0, 0))}
    return Proto(
        "tank",
        world=world,
        bindings=b,
        frames=fr,
        info=dict(lid=f"{P}_lid_hinge", waterline=WATERLINE, area=AREA, body=f"{P}_tank", liquid=P, pos=pos),
    )


# Feeder grains: 0.055 g each, a real 3.7 mm pellet. A light object under the rule (LIGHT_CONTACT, as the asset pipeline gives every
# asset under 35 g), with the dry-food material's friction. At the 1 ms step a 0.055 g pellet pressed or pinched by a robot hand
# stays as calm as the 0.2 g grain used at 2 ms (top speed 0.57 m/s, no warnings). Six grains stay (the S05TwoBayFeeder behaviour
# counts three per tray).
GRAIN_MASS = 0.000055
assert materials.is_light(GRAIN_MASS)
GRAIN_CONTACT = dict(solref=materials.LIGHT_CONTACT["solref"], solimp=materials.LIGHT_CONTACT["solimp"])


def feeder(prefix="feeder", tank_prefix="aquarium"):
    """The two-bay feeder on the tank's +x end: spring plunger (55 N/m, 26 mm), two trays on position
    actuators, three grains per tray, a sloped chute through the port. Goes inside the tank body (appended to its world text)."""
    P, T = prefix, tank_prefix
    g = [
        box(f"{P}_rail", (0.344, -0.015, 0.333), (0.029, 0.006, 0.008), "metal"),
        box(f"{P}_rail_b", (0.344, 0.067, 0.333), (0.029, 0.006, 0.008), "metal"),
        box(f"{P}_hopper_cover", (0.364, 0.026, 0.375), (0.024, 0.037, 0.003), "dark"),
        box(f"{P}_hopper_back", (0.358, 0.064, 0.351), (0.020, 0.003, 0.022), "dark"),
    ]
    x0, x1, z0, z1 = 0.292, 0.395, 0.277, 0.335
    slope = math.degrees(math.atan2(z1 - z0, x1 - x0))
    half = math.hypot(x1 - x0, z1 - z0) / 2
    xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
    g.append(
        box(
            f"{P}_chute_floor",
            (xc, 0.026, zc),
            (half, 0.027, 0.0015),
            "yellow",
            euler=(0, -slope, 0),
            friction=(0.16, 0.003, 0.0002),
        )
    )
    for suffix, y in (("near", -0.0025), ("far", 0.0545)):
        g.append(
            box(f"{P}_chute_wall_{suffix}", (xc, y, zc + 0.007), (half, 0.0015, 0.009), "yellow", euler=(0, -slope, 0))
        )
    plunger = body(
        f"{P}_plunger",
        (0.426, -0.018, 0.371),
        joint(
            f"{P}_plunger_joint",
            "slide",
            (-1, 0, 0),
            (0, PLUNGER_TRAVEL),
            stiffness=55,
            damping=1.1,
            armature=0.002,
            solreflimit=materials.LIMIT_SOLREF,
        )
        + cyl(
            f"{P}_button_face",
            (0, 0, 0),
            0.013,
            0.005,
            "yellow",
            mass=0.025,
            euler=(0, 90, 0),
            friction=(0.55, 0.005, 0.0001),
        ),
    )
    gates, acts, grains, names = "", "", "", []
    for i, (s, y) in enumerate((("a", 0.010), ("b", 0.042))):
        jn = f"{P}_gate_{s}_slide"
        gates += body(
            f"{P}_gate_{s}",
            (0.362, y, 0.345),
            joint(jn, "slide", (1, 0, 0), (0, 0.029), damping=1.2, armature=0.003, solreflimit=materials.LIMIT_SOLREF)
            + box(
                f"{P}_gate_{s}_tray",
                (0, 0, 0),
                (0.010, 0.009, 0.0016),
                "yellow",
                mass=0.025,
                friction=(0.16, 0.003, 0.0002),
            ),
        )
        for sign, lab in ((-1, "lo"), (1, "hi")):
            g.append(box(f"{P}_gate_{s}_side_{lab}", (0.362, y + sign * 0.009, 0.356), (0.011, 0.0015, 0.008), "dark"))
            g.append(box(f"{P}_gate_{s}_wall_{lab}", (0.362 + sign * 0.0095, y, 0.356), (0.0015, 0.008, 0.008), "dark"))
        acts += (
            f'<position name="{P}_gate_{s}_hold" joint="{jn}" kp="280" kv="7" ctrllimited="true" ctrlrange="0 0.029" '
            f'forcelimited="true" forcerange="-4 4"/>'
        )
        for j, (dx, dy) in enumerate(((-0.004, -0.0022), (0.001, 0.002), (0.005, -0.002))):
            n = f"{P}_grain_{i}_{j}"
            names.append(n)
            grains += (
                f'<body name="{n}" pos="{0.362 + dx} {y + dy} {0.3495}">'
                + free(n)
                + sphere(
                    f"{n}_g",
                    (0, 0, 0),
                    0.00185,
                    "yellow",
                    mass=GRAIN_MASS,
                    condim=3,
                    friction=materials.friction("food_dry"),
                    **GRAIN_CONTACT,
                )
                + "</body>"
            )
    inner = "".join(g) + plunger + gates
    b = [
        dict(
            name=P,
            type="S05TwoBayFeeder",
            bind=dict(
                button=f"{P}_plunger_joint",
                tank=f"{T}_frame",
                grains=names,
                gates=[f"{P}_gate_a_hold", f"{P}_gate_b_hold"],
            ),
            params=dict(port=[[0.28, 0.33], list(PORT_Y), list(PORT_Z)], waterline=WATERLINE, half=[HX, HY]),
        )
    ]
    return Proto(
        "feeder",
        world=inner,
        actuator=acts,
        bindings=b,
        info=dict(plunger=f"{P}_plunger_joint", grains=names, grains_world=grains),
    )


def tank_with_feeder(pos=(0, 0, 0.6)):
    """Tank and feeder together: the feeder's fixed parts are children of the tank body, its grains free bodies placed in tank
    coordinates shifted by the tank position."""
    t, fd = tank(pos=pos), feeder()
    world = t.world[: -len("</body>")] + fd.world + "</body>"
    import re

    gw = re.sub(
        r'<body name="([^"]+)" pos="([^"]+)">',
        lambda m: (
            f'<body name="{m.group(1)}" pos="'
            + " ".join(f"{float(a) + b:.6f}" for a, b in zip(m.group(2).split(), pos))
            + '">'
        ),
        fd.info["grains_world"],
    )
    p = Proto(
        "aquarium",
        world=world + gw,
        actuator=fd.actuator,
        bindings=t.bindings + fd.bindings,
        frames=t.frames,
        info={**t.info, **{k: v for k, v in fd.info.items() if k != "grains_world"}},
    )
    return p
