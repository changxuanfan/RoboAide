"""Aquarium prototypes: the 60 L tank with a hinged lid and a side feed port, the two-bay dry feeder (S05TwoBayFeeder),
and the water-change kit (dipper, fish bucket, aged-water jug, drinking jug).

Tank frame: origin at the centre of the inner floor, x along the tank, y towards the back, z up. Inner size 0.630 x 0.294 x 0.360 m,
waterline 0.254 m (47.0 L). The liquid field models containers as cylinders: the tank's radius is chosen so that the cylinder has the
tank's floor area (level in metres = volume / floor area, as in the real tank).
"""
import math

from benchmark.s05.devices import room_behaviors  # noqa: F401  (registers the S05 behaviour types)
from benchmark.s05.devices.mechanisms_spec import Proto, body, box, cyl, frame, free, joint, sphere
from roboaide.physics import materials as MT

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
        g.append(box(f"{P}_wall_{n}", (0, s * (HY + GLASS / 2), H / 2), (HX + GLASS, GLASS / 2, H / 2), "glass", mass=2.6))
    g.append(box(f"{P}_wall_left", (-(HX + GLASS / 2), 0, H / 2), (GLASS / 2, HY, H / 2), "glass", mass=1.2))
    # +x wall with the feed port (y PORT_Y, z PORT_Z) cut out
    x = HX + GLASS / 2
    y0, y1 = PORT_Y
    z0, z1 = PORT_Z
    g.append(box(f"{P}_wall_right_a", (x, (-HY + y0) / 2, H / 2), (GLASS / 2, (y0 + HY) / 2, H / 2), "glass", mass=0.5))
    g.append(box(f"{P}_wall_right_b", (x, (y1 + HY) / 2, H / 2), (GLASS / 2, (HY - y1) / 2, H / 2), "glass", mass=0.5))
    g.append(box(f"{P}_wall_right_c", (x, (y0 + y1) / 2, z0 / 2), (GLASS / 2, (y1 - y0) / 2, z0 / 2), "glass", mass=0.1))
    g.append(box(f"{P}_wall_right_d", (x, (y0 + y1) / 2, (z1 + H) / 2), (GLASS / 2, (y1 - y0) / 2, (H - z1) / 2), "glass", mass=0.05))
    g.append(box(f"{P}_water_look", (0, 0, WATERLINE / 2), (HX, HY, WATERLINE / 2), "water", collide=False))
    g.append(box(f"{P}_fill_line_mark", (-HX + 0.03, -HY - GLASS - 0.0005, WATERLINE), (0.025, 0.0005, 0.0012), "red", collide=False))
    lid = body(f"{P}_lid", (0, HY + GLASS, H + 0.004),
               joint(f"{P}_lid_hinge", "hinge", (-1, 0, 0), (0, 100), damping=0.4, armature=0.002)
               + box(f"{P}_lid_panel", (0, -(HY + GLASS), 0.004), (HX + GLASS, HY + GLASS, 0.004), "dark", mass=0.6)
               + box(f"{P}_lid_handle", (0, -2 * (HY + GLASS) + 0.012, 0.014), (0.04, 0.008, 0.006), "metal", mass=0.02))
    world = body(f"{P}_tank", pos, "".join(g) + lid)
    vol = AREA * WATERLINE * 1e3 if volume_l is None else volume_l
    b = [dict(name=f"{P}_lid", type="CaseLid", bind=dict(lid=f"{P}_lid_hinge"), params=dict(closed_deg=2.0, open_deg=30.0)),
         dict(name=P, type="LiquidContainer", bind=dict(opening=f"{P}_opening", lid=f"{P}_lid_hinge", level=f"{P}_water", steam=f"{P}_steam"),
              params=dict(capacity_l=AREA * H * 1e3, radius=R_EQ, height=H, volume_l=vol, temp_c=24.0, q_max=0.5, lid_tol=0.05))]
    fr = {f"{P}_opening": frame(f"{P}_tank", (0, 0, H)), f"{P}_frame": frame(f"{P}_tank", (0, 0, 0))}
    return Proto("tank", world=world, bindings=b, frames=fr,
                 info=dict(lid=f"{P}_lid_hinge", waterline=WATERLINE, area=AREA, body=f"{P}_tank", liquid=P, pos=pos))


# Feeder grains: 0.2 g each, not a real 0.055 g. Reason: materials.LIGHT_MIN_MASS records that 0.05-0.1 g
# bodies blew up at the 2 ms step between a robot hand and a table (mass ratio > 1e4) while 0.2 g pills behave; at 0.2 g a grain is
# a light object under the rule (LIGHT_CONTACT, as the asset pipeline gives every 0.15-35 g asset), with the dry-food material's
# friction. Six grains stay (the S05TwoBayFeeder behaviour counts three per tray). A real 3.7 mm pellet is about 0.03 g: the extra
# mass is a stability choice, recorded here.
GRAIN_MASS = 0.0002
assert MT.is_light(GRAIN_MASS)
GRAIN_CONTACT = dict(solref=MT.LIGHT_CONTACT["solref"], solimp=MT.LIGHT_CONTACT["solimp"], solmix=MT.LIGHT_CONTACT["solmix"])


def feeder(prefix="feeder", tank_prefix="aquarium"):
    """The two-bay feeder on the tank's +x end: spring plunger (55 N/m, 26 mm), two trays on position
    actuators, three grains per tray, a sloped chute through the port. Goes inside the tank body (appended to its world text)."""
    P, T = prefix, tank_prefix
    g = [box(f"{P}_rail", (0.344, -0.015, 0.333), (0.029, 0.006, 0.008), "metal"),
         box(f"{P}_rail_b", (0.344, 0.067, 0.333), (0.029, 0.006, 0.008), "metal"),
         box(f"{P}_hopper_cover", (0.364, 0.026, 0.375), (0.024, 0.037, 0.003), "dark"),
         box(f"{P}_hopper_back", (0.358, 0.064, 0.351), (0.020, 0.003, 0.022), "dark")]
    x0, x1, z0, z1 = 0.292, 0.395, 0.277, 0.335
    slope = math.degrees(math.atan2(z1 - z0, x1 - x0))
    half = math.hypot(x1 - x0, z1 - z0) / 2
    xc, zc = (x0 + x1) / 2, (z0 + z1) / 2
    g.append(box(f"{P}_chute_floor", (xc, 0.026, zc), (half, 0.027, 0.0015), "yellow", euler=(0, -slope, 0), friction=(0.16, 0.003, 0.0002)))
    for suffix, y in (("near", -0.0025), ("far", 0.0545)):
        g.append(box(f"{P}_chute_wall_{suffix}", (xc, y, zc + 0.007), (half, 0.0015, 0.009), "yellow", euler=(0, -slope, 0)))
    plunger = body(f"{P}_plunger", (0.426, -0.018, 0.371),
                   joint(f"{P}_plunger_joint", "slide", (-1, 0, 0), (0, PLUNGER_TRAVEL), stiffness=55, damping=1.1, armature=0.002,
                         solreflimit=MT.LIMIT_SOLREF)
                   + cyl(f"{P}_button_face", (0, 0, 0), 0.013, 0.005, "yellow", mass=0.025, euler=(0, 90, 0), friction=(0.55, 0.005, 0.0001)))
    gates, acts, grains, names = "", "", "", []
    for i, (s, y) in enumerate((("a", 0.010), ("b", 0.042))):
        jn = f"{P}_gate_{s}_slide"
        gates += body(f"{P}_gate_{s}", (0.362, y, 0.345),
                      joint(jn, "slide", (1, 0, 0), (0, 0.029), damping=1.2, armature=0.003, solreflimit=MT.LIMIT_SOLREF)
                      + box(f"{P}_gate_{s}_tray", (0, 0, 0), (0.010, 0.009, 0.0016), "yellow", mass=0.025, friction=(0.16, 0.003, 0.0002)))
        for sign, lab in ((-1, "lo"), (1, "hi")):
            g.append(box(f"{P}_gate_{s}_side_{lab}", (0.362, y + sign * 0.009, 0.356), (0.011, 0.0015, 0.008), "dark"))
            g.append(box(f"{P}_gate_{s}_wall_{lab}", (0.362 + sign * 0.0095, y, 0.356), (0.0015, 0.008, 0.008), "dark"))
        acts += (f'<position name="{P}_gate_{s}_hold" joint="{jn}" kp="280" kv="7" ctrllimited="true" ctrlrange="0 0.029" '
                 f'forcelimited="true" forcerange="-4 4"/>')
        for j, (dx, dy) in enumerate(((-0.004, -0.0022), (0.001, 0.002), (0.005, -0.002))):
            n = f"{P}_grain_{i}_{j}"
            names.append(n)
            grains += (f'<body name="{n}" pos="{0.362 + dx} {y + dy} {0.3495}">' + free(n)
                       + sphere(f"{n}_g", (0, 0, 0), 0.00185, "yellow", mass=GRAIN_MASS, condim=3, friction=MT.friction("food_dry"),
                                **GRAIN_CONTACT) + "</body>")
    inner = "".join(g) + plunger + gates
    b = [dict(name=P, type="S05TwoBayFeeder", bind=dict(button=f"{P}_plunger_joint", tank=f"{T}_frame", grains=names,
                                                         gates=[f"{P}_gate_a_hold", f"{P}_gate_b_hold"]),
              params=dict(port=[[0.28, 0.33], list(PORT_Y), list(PORT_Z)], waterline=WATERLINE, half=[HX, HY]))]
    return Proto("feeder", world=inner, actuator=acts, bindings=b,
                 info=dict(plunger=f"{P}_plunger_joint", grains=names, grains_world=grains))


def tank_with_feeder(pos=(0, 0, 0.6)):
    """Tank and feeder together: the feeder's fixed parts are children of the tank body, its grains free bodies placed in tank
    coordinates shifted by the tank position."""
    t, fd = tank(pos=pos), feeder()
    world = t.world[:-len("</body>")] + fd.world + "</body>"
    import re
    gw = re.sub(r'<body name="([^"]+)" pos="([^"]+)">',
                lambda m: f'<body name="{m.group(1)}" pos="' + " ".join(f"{float(a) + b:.6f}" for a, b in zip(m.group(2).split(), pos)) + '">',
                fd.info["grains_world"])
    p = Proto("aquarium", world=world + gw, actuator=fd.actuator, bindings=t.bindings + fd.bindings, frames=t.frames,
              info={**t.info, **{k: v for k, v in fd.info.items() if k != "grains_world"}})
    return p


def vessel(name, pos, radius, height, wall=0.003, mass=0.15, volume_l=0.0, capacity_l=None, color="light", handle=True, n=12):
    """A free cylindrical vessel with thin walls (n sector boards) and an optional side handle; registers a LiquidContainer whose
    opening frame sits at the rim centre."""
    g = [cyl(f"{name}_bottom", (0, 0, wall / 2), radius, wall / 2, color, mass=mass * 0.3, condim=4)]
    seg = 2 * radius * math.tan(math.pi / n) + 0.002
    for k in range(n):
        a = 2 * math.pi * k / n
        g.append(box(f"{name}_wall_{k}", ((radius - wall / 2) * math.cos(a), (radius - wall / 2) * math.sin(a), height / 2),
                     (wall / 2 + 0.0005, seg / 2, height / 2), color, mass=mass * 0.6 / n, condim=4, euler=(0, 0, math.degrees(a))))
    if handle:
        g.append(box(f"{name}_handle", (radius + 0.03, 0, height * 0.6), (0.03, 0.008, 0.01), color, mass=mass * 0.1, condim=4))
    world = body(name, pos, free(name) + "".join(g))
    cap = capacity_l if capacity_l is not None else math.pi * radius ** 2 * height * 1e3 * 0.95
    b = [dict(name=name, type="LiquidContainer", bind=dict(opening=f"{name}_opening", level=f"{name}_water", steam=f"{name}_steam"),
              params=dict(capacity_l=cap, radius=radius - wall, height=height - wall, volume_l=volume_l, q_max=0.4))]
    return Proto(name, world=world, bindings=b, frames={f"{name}_opening": frame(name, (0, 0, height))},
                 info=dict(body=name, radius=radius, height=height, capacity_l=cap))


def water_kit(tank_name="aquarium"):
    """Dipper (0.5 L) that scoops from the tank, fish bucket (6 L), aged-water jug (1.2 of 2 L) and the child's drinking jug."""
    dip = vessel("aquarium_dipper", (0.62, -0.2, 0.6), 0.05, 0.08, mass=0.12, capacity_l=0.5, color="sage")
    dip.bindings.append(dict(name="aquarium_dipper_scoop", type="S05Scoop", bind=dict(opening="aquarium_dipper_opening"),
                             params=dict(dipper="aquarium_dipper", sources=[tank_name])))
    bucket = vessel("aquarium_bucket", (1.0, -0.6, 0.0), 0.11, 0.20, wall=0.003, mass=0.45, capacity_l=6.0, color="blue", handle=False)
    jug = vessel("fish_water_jug", (-0.5, -0.2, 0.6), 0.065, 0.18, mass=0.25, volume_l=1.2, capacity_l=2.0, color="light")
    drink = vessel("drinking_water_jug", (-0.7, -0.2, 0.6), 0.06, 0.17, mass=0.25, volume_l=1.0, capacity_l=1.5, color="blue")
    return dip + bucket + jug + drink
