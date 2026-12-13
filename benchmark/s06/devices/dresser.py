"""S06 changing dresser: the published asset `changing_dresser` (builder changing_dresser) with its changing pad on spring columns, and
its behaviour. Three drawers and a child latch on the bottom one (mechanism geometry the same as the prototype below, kept as
`xml()` for the single-device benches of the prototype tests).

Carcass 1.18 x 0.55 x 0.86 m with a rimmed changing top (design target, reference board: dresser with changing top at about 0.925 m).
Anchored to the wall (fixed), as nursery dressers are against tip-over. Drawers `<p>_drawer_top/mid/bottom` slide out along -y by
0.42 m on runners (damping and dry friction of ball-bearing runners; the joint limit is the runner stop). Bottoms are 15 mm boards
(boards are 12-18 mm). Contents ride in the drawers as free bodies.

Child latch on the bottom drawer: a hinged hook `<p>_latch` hangs under the divider rail; a strike bar inside the drawer front catches
it after about 2 cm of travel. Closing pushes the hook up and it drops behind the strike again. To open, press the latch tab down
(through the 2 cm gap) and pull. `S06Dresser` reads open distances and the latch state.
"""
import math

from roboaide import paths
from roboaide.behaviors.core import Behavior, In, Obs, register
from roboaide.physics.materials import spring_damping

from .common import LIMIT, METAL, NC, WOOD, WOOD_DARK, box, column_tendons, published, quat_z, v

ASSET = "changing_dresser"
DRAWER_FLOOR = 0.0285               # top of a drawer's bottom board above the drawer's lower edge (published asset; the top drawer 0.0435, its floor thickened to 42 mm)
# Changing pad: the 0.72 x 0.38 m middle between the raised edges, 4 cm deep, 8 x 4 columns,
# priority 1 over people. A firm foam changing pad: k_area 6e4 N/m^3 as the crib mattress (an 8.5 kg infant sinks a few mm).
PAD_COLUMNS = dict(x=(-0.565, 0.155), y=(-0.19, 0.19), top=0.90, depth=0.04, ny=4, pitch_x=0.09, k_area=6.0e4, tau=0.03, mass_area=2.0,
                   travel=0.03, friction=(0.7, 0.02, 0.003))

W2, D2, H = 0.59, 0.275, 0.86
TRAVEL = 0.42
DRAWERS = {"bottom": (0.06, 0.30), "mid": (0.32, 0.56), "top": (0.58, 0.82)}
INNER_W2, INNER_D = 0.55, 0.48
SIDE_H = 0.15


def _carcass(p):
    g = [box(f"{p}_side_l", (-W2 + 0.009, 0, H / 2), (0.009, D2, H / 2), WOOD),
         box(f"{p}_side_r", (W2 - 0.009, 0, H / 2), (0.009, D2, H / 2), WOOD),
         box(f"{p}_back", (0, D2 - 0.006, H / 2), (W2, 0.006, H / 2), WOOD_DARK),
         box(f"{p}_plinth", (0, -0.01, 0.025), (W2 - 0.02, D2 - 0.02, 0.025), WOOD_DARK),
         box(f"{p}_top", (0, 0, H - 0.01), (W2, D2, 0.01), WOOD),
         # changing-top rim: back and two sides, 7 cm high
         box(f"{p}_rim_back", (0, D2 - 0.01, H + 0.035), (W2, 0.01, 0.035), WOOD),
         box(f"{p}_rim_l", (-W2 + 0.01, 0, H + 0.035), (0.01, D2, 0.035), WOOD),
         box(f"{p}_rim_r", (W2 - 0.01, 0, H + 0.035), (0.01, D2, 0.035), WOOD)]
    for name, z in (("rail_low", 0.31), ("rail_high", 0.57)):
        g.append(box(f"{p}_{name}", (0, -D2 + 0.02, z), (W2 - 0.018, 0.02, 0.01), WOOD))
    return "".join(g)


def _drawer(p, name, z0, z1):
    hb = 0.0075                                             # 15 mm bottom board
    zb = z0 + hb
    front_t = 0.009
    g = [box(f"{p}_drawer_{name}_front", (0, -D2 + front_t, (z0 + z1) / 2), (W2 - 0.022, front_t, (z1 - z0) / 2), "0.93 0.80 0.70 1"),
         box(f"{p}_drawer_{name}_pull", (0, -D2 - 0.012, z1 - 0.05), (0.06, 0.006, 0.008), METAL),
         box(f"{p}_drawer_{name}_bottom", (0, -D2 + 0.018 + INNER_D / 2, zb), (INNER_W2, INNER_D / 2, hb), WOOD_DARK),
         box(f"{p}_drawer_{name}_side_l", (-INNER_W2 - 0.006, -D2 + 0.018 + INNER_D / 2, z0 + SIDE_H / 2), (0.006, INNER_D / 2, SIDE_H / 2), WOOD),
         box(f"{p}_drawer_{name}_side_r", (INNER_W2 + 0.006, -D2 + 0.018 + INNER_D / 2, z0 + SIDE_H / 2), (0.006, INNER_D / 2, SIDE_H / 2), WOOD),
         box(f"{p}_drawer_{name}_back", (0, -D2 + 0.018 + INNER_D + 0.006, z0 + SIDE_H / 2), (INNER_W2 + 0.012, 0.006, SIDE_H / 2), WOOD)]
    if name == "bottom":       # strike bar behind the latch hook (30 mm inside the hook when closed)
        g.append(f'<geom name="{p}_drawer_bottom_strike" type="capsule" fromto="{v(-0.05, -0.205, 0.258, 0.05, -0.205, 0.258)}" size="0.005" rgba="{METAL}"/>')
        for sx in (-1, 1):    # mounting posts to the front board, outside the hook's width
            g.append(box(f"{p}_drawer_bottom_strike_post{'lr'[sx > 0]}", (sx * 0.05, -0.2285, 0.258), (0.005, 0.0235, 0.005), METAL))
    return (f'<body name="{p}_drawer_{name}"><inertial pos="0 {-D2 + 0.25} {z0 + 0.06}" mass="4.5" diaginertia="0.12 0.45 0.55"/>'
            f'<joint name="{p}_drawer_{name}" type="slide" axis="0 -1 0" range="0 {TRAVEL}" {LIMIT} damping="6" frictionloss="2.5" armature="0.2"/>'
            + "".join(g) + "</body>")


def _latch(p):
    """Hook on a hinge (axis +x) under the low divider rail; 0 = hanging, positive = tip swung inward/up. The lower limit at 0 stops the
    tip from swinging outward, so a strike pulled against it from inside is blocked."""
    return (f'<body name="{p}_latch_body" pos="0 -0.235 0.296"><inertial pos="0 0 -0.02" mass="0.012" diaginertia="2e-6 2e-6 2e-6"/>'
            f'<joint name="{p}_latch" type="hinge" axis="1 0 0" range="0 70" {LIMIT} stiffness="0.02" springref="-10" damping="{spring_damping(0.002, 0.02):g}" armature="1e-5"/>'
            f'<geom name="{p}_latch_arm" type="box" pos="0 0 -0.018" size="0.004 0.003 0.016" rgba="{METAL}" {NC}/>'
            f'<geom name="{p}_latch_tip" type="capsule" fromto="-0.012 0 -0.036 0.012 0 -0.036" size="0.004" rgba="{METAL}"/>'
            f'<geom name="{p}_latch_tab" type="box" pos="0 -0.012 0.002" size="0.008 0.008 0.002" rgba="0.85 0.3 0.25 1" {NC}/>'
            "</body>")


def parts(p="changing_dresser", pos=(0, 0, 0), yaw=0.0, fixed=True):
    """(world fragment, mesh assets, contact) of the published dresser, anchored to the wall, with the pad's spring columns on the
    carcass."""
    from roboaide.physics import soft_surface
    frag, mesh, contact = published(ASSET, p, pos, yaw, fixed=True)
    c = PAD_COLUMNS
    from .common import columns_on, slab_geom
    if not columns_on():
        tag = f'<body name="{p}_carcass"'
        i = frag.index(tag)
        k = frag.index(">", i) + 1
        frag = frag[:k] + slab_geom(f"{p}_pad_slab", ((c["x"][0] + c["x"][1]) / 2, (c["y"][0] + c["y"][1]) / 2, c["top"]),
                                    ((c["x"][1] - c["x"][0]) / 2, (c["y"][1] - c["y"][0]) / 2, c["depth"] / 2), c["friction"]) + frag[k:]
        return frag, mesh, contact + catch_pair(p, frag)
    col = soft_surface.column_surface(f"{p}_pad", [dict(body=f"{p}_carcass", pos=((c["x"][0] + c["x"][1]) / 2, 0.0, c["top"]), quat=(1.0, 0.0, 0.0, 0.0),
                                              x=((c["x"][0] - c["x"][1]) / 2, (c["x"][1] - c["x"][0]) / 2), y=c["y"], depth=c["depth"])],
                            c["ny"], c["pitch_x"], c["k_area"], tau=c["tau"], mass_area=c["mass_area"], couple=0.0, travel=c["travel"],
                            friction=c["friction"], priority=1, condim=3)
    tag = f'<body name="{p}_carcass"'
    i = frag.index(tag)
    k = frag.index(">", i) + 1
    # the columns hang from one pad base on a short stiff slide (as the crib mattress's base): the 32 columns and the base are one tree,
    # so the neighbour tendons stay inside it and the tree may sleep. Columns straight on the fixed carcass were 32 trees joined by
    # passive tendons, which the engine keeps awake (AUTO_NEVER) and refuses to let sleep (setFixed FatalError)
    base = (f'<body name="{p}_pad_base"><joint name="{p}_pad_base" type="slide" axis="0 0 1" range="-0.0002 0.0002" limited="true" '
            f'stiffness="200000" damping="{spring_damping(2000, 200000):g}" armature="0.01" {LIMIT}/>'
            f'<inertial pos="{(c["x"][0] + c["x"][1]) / 2:.4f} 0 {c["top"]:.4f}" mass="0.2" diaginertia="0.003 0.003 0.003"/>')
    frag = frag[:k] + base + col["inserts"][f"{p}_carcass"] + "</body>" + frag[k:]
    contact += soft_surface.column_excludes(col["info"], [f"{p}_carcass", f"{p}_drawer_top"])
    contact += column_tendons(col["info"])                  # neighbour coupling, couple 2.0 as the crib
    contact += catch_pair(p, frag)
    return frag, mesh + col["asset"], contact


# The child latch works through one contact: the hook's tip against the strike bar in the bottom drawer. The self-collision scan
# (benchmark/s06/data/selfcollide.json) classes that pair `jam` (the drawer's travel passes through the hook: a catch cuts the travel
# by design) and excludes the body pair, so the catch is written here as the asset's one explicit pair, with the contact parameters of
# its two pieces by the engine's mixing rule (explicit pairs ignore <exclude>).
CATCH = ("drawer_bottom_c6", "latch_body_c0")          # fallback; the pieces are numbered by the builder, so read them from the table


def catch_geoms():
    """The (strike piece, hook piece) of the catch: the scan's `travel passes through part` entry between the bottom drawer and the
    latch in this room's self-collision table (piece numbers change whenever the builder adds pieces)."""
    import json
    path = paths.room_data("s06", "selfcollide.json")
    try:
        row = json.load(open(path, encoding="utf-8"))["assets"][ASSET]
        for r in row.get("review", []):
            if r.get("kind") == "travel passes through part" and {r["b1"], r["b2"]} == {"drawer_bottom", "latch_body"}:
                return (r["g1"], r["g2"]) if r["b1"] == "drawer_bottom" else (r["g2"], r["g1"])
    except (OSError, KeyError, ValueError):
        pass
    return CATCH


def catch_pair(p, frag):
    from roboaide.physics import selfcollide
    gp = selfcollide._geom_params(frag)
    a, b = (f"{p}_{g}" for g in catch_geoms())
    c = selfcollide.mix(gp[a], gp[b])
    return (f'<pair geom1="{a}" geom2="{b}" condim="{c["condim"]}" friction="{selfcollide._fmt(c["friction"])}" solref="{selfcollide._fmt(c["solref"])}" '
            f'solimp="{selfcollide._fmt(c["solimp"])}" margin="{c["margin"]:.6g}" gap="{c["gap"]:.6g}"/>')


def xml(p="dresser", pos=(0, 0, 0), yaw=0.0):
    """Prototype (placeholder look): fixed (anchored) carcass with its drawers and latch; used by the prototype bench tests."""
    return (f'<body name="{p}" pos="{v(*pos)}" quat="{quat_z(yaw)}">'
            + _carcass(p) + "".join(_drawer(p, n, *z) for n, z in DRAWERS.items()) + _latch(p) + "</body>")


def bindings(p="dresser"):
    j = {f"drawer_{n}": f"{p}_drawer_{n}" for n in DRAWERS}
    return [dict(name=p, type="S06Dresser", bind=dict(j, latch=f"{p}_latch"))], {}


@register
class S06Dresser(Behavior):
    """Open distance of each drawer and the child-latch state of the bottom drawer."""
    every_s = 0.01
    contract = "Slide joints <p>_drawer_top/mid/bottom (0 closed, + open) and the latch hinge <p>_latch (0 hanging)."
    inputs = dict(drawer_top=In("joint_pos", "top drawer"), drawer_mid=In("joint_pos", "middle drawer"), drawer_bottom=In("joint_pos", "bottom drawer"),
                  latch=In("joint_pos", "latch hook"))
    params = dict(closed_tol=(0.005, "m", "a drawer within this of 0 is closed"), hang_tol_deg=(8.0, "°", "the hook within this of hanging is in place"))
    observables = dict(top_open_m=Obs("float", "m", "top drawer opening"), mid_open_m=Obs("float", "m", "middle drawer opening"),
                       bottom_open_m=Obs("float", "m", "bottom drawer opening"), top_closed=Obs("bool", "", "top drawer closed"),
                       mid_closed=Obs("bool", "", "middle drawer closed"), bottom_closed=Obs("bool", "", "bottom drawer closed"),
                       latched=Obs("bool", "", "bottom drawer closed and the child-latch hook hanging behind its strike"))

    def setup(self, info):
        self.s.update(top_open_m=0.0, mid_open_m=0.0, bottom_open_m=0.0, top_closed=True, mid_closed=True, bottom_closed=True, latched=True)

    def step(self, inp, dt):
        s, tol = self.s, self.p["closed_tol"]
        for k in ("top", "mid", "bottom"):
            x = float(inp[f"drawer_{k}"])
            s[f"{k}_open_m"] = x
            s[f"{k}_closed"] = bool(x <= tol)
        s["latched"] = bool(s["bottom_closed"] and abs(math.degrees(inp["latch"])) <= self.p["hang_tol_deg"])


