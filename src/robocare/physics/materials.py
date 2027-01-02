"""Physics parameter tables: materials (friction, contact stiffness, density range) and joint dynamics rules (damping, dry friction,
armature).

1. How friction enters MuJoCo
  MuJoCo stores a friction coefficient on every geom; when two geoms touch it takes the **larger** of the two (for equal geom
  priority). In the real world friction is a property of a pair of materials. The two do not match, so the sliding coefficient mu
  of each material in this table means:
      "the friction coefficient of this material pressed on a hard smooth surface (laminate floor, painted wood, steel plate)".
  Taking the maximum then means "the grippier side wins": a rubber wheel on the floor gets rubber's 0.8, a stainless spoon on the
  floor gets the floor's 0.35, cloth on ceramic gets cloth's 0.5, all in the same range as the paired handbook values.
  Taking the maximum is wrong for one class only: a side made specifically to reduce friction (walker glides, Teflon pads under
  furniture feet). Such materials get priority=1, and MuJoCo then uses their own coefficients instead of the maximum. Writing
  <contact><pair> would do the same, but needs the names of both geoms, which is impractical with 2000+ geoms in the scene.
  The ground must use the floor's own coefficient (0.35), not 0.9: otherwise everything on the floor gets 0.9 and the material
  table is pointless.

2. The three coefficients
  mu    sliding friction coefficient (dimensionless)
  tors  torsional friction (a length, about contact patch radius x mu x 2/3), only active with condim >= 4
  roll  rolling friction (a length, rolling resistance coefficient Crr x rolling radius), only active with condim = 6
  The default condim is 3 (sliding only), so only things that roll (fruit, eggs, balls of yarn, paper balls, wheels) get
  condim = 6; other objects rest on several contact points and sliding friction alone stops them spinning in place.

3. Sources of the values
  Common dry friction ranges from machine design handbooks and engineering tribology (static is slightly above kinetic; MuJoCo
  does not distinguish them, so the value is taken near the kinetic end):
  rubber-hard floor 0.6–1.0; cotton-wood 0.4–0.6; leather-wood/metal 0.4–0.6; wood-wood (finished) 0.25–0.5; paper-paper 0.4–0.6,
  corrugated board-wood 0.35–0.5; hard plastic (ABS/PP/PC)-steel 0.2–0.4; polyethylene-steel 0.2–0.3; glazed ceramic/glass-wood
  0.2–0.4; steel-steel (dry, oxidised) 0.15–0.3, stainless-plastic 0.2–0.3; aluminium-steel 0.3–0.45; polished stone 0.35–0.5;
  nylon/Teflon glides 0.05–0.2.
  Rolling resistance coefficients: solid wheelchair tyre on a hard floor 0.015–0.03, small polyurethane casters 0.02–0.05.
"""

import math

import numpy as np

from robocare.physics.serial_compile import compile_spec

# name: dict(zh display name, mu sliding, tors torsional, roll rolling, rho (solid density low, high) kg/m³,
#            contact = contact class (a CONTACT class or a SPECIAL one; unset = hard): the one attribute that sets the material's
#              contact stiffness, wherever a geom of the material is written (assets, robots, the resident; contact_of),
#            absorbs = True for a soft or absorbing support that caps restitution at the material's own value
#              (restitution.e_support: a ball on a rug, a cup onto a cushion or an empty carton; paper, cardboard, dry food and
#              eggshell are hard contacts that still absorb, rubber is a stiffer-than-hard contact that does not),
#            priority, src = source of the values)
MATERIALS = {
    "rubber": dict(
        zh="rubber (feet pads, cane tips)",
        mu=0.90,
        tors=0.010,
        roll=0.0010,
        rho=(900, 1500),
        contact="rubber",
        src="rubber-dry hard floor 0.6–1.0",
    ),
    "antislip_pad": dict(
        zh="silicone-dot anti-slip backing (pillow underside)",
        mu=1.10,
        tors=0.020,
        roll=0.0030,
        rho=(900, 1300),
        contact="rubber",
        absorbs=True,
        src="silicone-dot anti-slip backing on fabric 1.0-1.2",
    ),
    "tile_antislip": dict(
        zh="anti-slip floor tile (R10/R11)",
        mu=0.70,
        tors=0.005,
        roll=0.0001,
        rho=(2000, 2500),
        src="R10/R11 floor tile dry 0.6-0.8",
    ),
    # kept apart from fabric: a sprung cover has its own friction range and rolling resistance (s06 crib, glider, play mat)
    "cover_spring_surface": dict(
        zh="fabric cover over springs (crib, play mat, glider)",
        mu=0.65,
        tors=0.020,
        roll=0.0030,
        rho=(20, 400),
        contact="soft",
        absorbs=True,
        src="fabric cover over springs 0.5-0.8",
    ),
    "rubber_wheel": dict(
        zh="solid rubber/polyurethane wheel",
        mu=0.80,
        tors=0.008,
        roll=0.0010,
        rho=(900, 1300),
        contact="rubber",
        src="tyre-hard floor 0.7–0.9; rolling resistance computed separately from the wheel radius",
    ),
    "silicone": dict(
        zh="silicone (soft-touch)",
        mu=0.90,
        tors=0.010,
        roll=0.0010,
        rho=(1050, 1250),
        contact="rubber",
        src="silicone-smooth hard surface 0.8–1.0",
    ),
    "shoe_sole": dict(
        zh="shoe sole (rubber/EVA)",
        mu=0.70,
        tors=0.010,
        roll=0.0010,
        rho=(150, 1200),
        contact="rubber",
        src="shoe sole-dry floor 0.5–0.8 (slip-resistance standards require ≥0.5)",
    ),
    "fabric": dict(
        zh="fabric (cotton, towel, knit, yarn)",
        mu=0.50,
        tors=0.020,
        roll=0.0030,
        rho=(80, 700),
        contact="soft",
        absorbs=True,
        src="cotton-wood 0.4–0.6",
    ),
    "fabric_knit": dict(
        zh="knitted beanie (whole soft hat)",
        mu=0.50,
        tors=0.020,
        roll=0.0060,
        rho=(80, 700),
        contact="soft",
        absorbs=True,
        src="as fabric; rolling friction Crr about 0.06 x hat radius 0.1 m: a soft hat flattens on contact and does not roll. "
        "The rigid hollow-shell stand-in rocks like a cradle on its side: with 0.003 a 5 cm drop took 3.5 s to settle and "
        "drifted 1.1–1.2 mm in 10 s on a soft surface after settling; with 0.006, 2.0 s and 0.2–0.36 mm (used only by beanie)",
    ),
    "leather": dict(
        zh="leather/faux leather",
        mu=0.50,
        tors=0.010,
        roll=0.0010,
        rho=(700, 1100),
        contact="rubber",
        absorbs=True,
        src="leather-wood/metal 0.4–0.6",
    ),
    "foam": dict(
        zh="sponge/foam",
        mu=0.70,
        tors=0.020,
        roll=0.0030,
        rho=(20, 120),
        contact="cushion",
        absorbs=True,
        src="polyurethane foam-hard surface 0.6–0.8",
    ),
    "wood_finished": dict(
        zh="wood (finished)", mu=0.35, tors=0.005, roll=0.0002, rho=(400, 900), src="painted wood-wood 0.25–0.5"
    ),
    "wood_finished_hard": dict(
        zh="wood (finished)",
        mu=0.35,
        tors=0.005,
        roll=0.0002,
        rho=(400, 900),
        priority=1,
        src="painted wood-wood 0.25–0.5; for chair frames that carry soft cushions: priority=1 makes the cushion-frame "
        "pair use the frame's hard contact parameters (same reason as bed_deck)",
    ),
    "wood_raw": dict(
        zh="wood (unfinished), cork, bamboo",
        mu=0.45,
        tors=0.005,
        roll=0.0002,
        rho=(200, 800),
        src="dry wood-wood 0.4–0.6",
    ),
    "laminate": dict(
        zh="melamine-faced board (panel furniture)",
        mu=0.30,
        tors=0.005,
        roll=0.0001,
        rho=(600, 800),
        src="melamine-plastic/ceramic 0.25–0.35",
    ),
    "laminate_floor": dict(
        zh="laminate floor", mu=0.35, tors=0.005, roll=0.0001, rho=(800, 1000), src="laminate floor dry 0.3–0.4"
    ),
    "painted_wall": dict(
        zh="emulsion-painted wall",
        mu=0.50,
        tors=0.005,
        roll=0.0001,
        rho=(1200, 2400),
        src="matt paint is grippier, 0.4–0.6",
    ),
    "cardboard": dict(
        zh="cardboard/corrugated board",
        mu=0.40,
        tors=0.005,
        roll=0.0005,
        rho=(100, 900),
        absorbs=True,
        src="corrugated board-wood 0.35–0.5",
    ),
    "paper": dict(
        zh="paper (newspaper, paper bags, tissue)",
        mu=0.45,
        tors=0.005,
        roll=0.0030,
        rho=(100, 1000),
        absorbs=True,
        src="paper-paper 0.4–0.6",
    ),
    "paper_coated": dict(
        zh="coated paper (book covers, Tetra Pak, prints)",
        mu=0.30,
        tors=0.005,
        roll=0.0003,
        rho=(700, 1200),
        src="laminated/coated paper 0.25–0.35",
    ),
    "plastic_hard": dict(
        zh="hard plastic (ABS/PP/PC/PET)",
        mu=0.30,
        tors=0.004,
        roll=0.0001,
        rho=(900, 1450),
        src="hard plastic-steel/wood 0.2–0.4",
    ),
    "plastic_soft": dict(
        zh="soft plastic (PE, soft PVC film, bags)",
        mu=0.40,
        tors=0.006,
        roll=0.0005,
        rho=(900, 1400),
        contact="soft",
        absorbs=True,
        src="soft PVC/PE film 0.3–0.5",
    ),
    "glide": dict(
        zh="low-friction glide (nylon/Teflon pad)",
        mu=0.15,
        tors=0.002,
        roll=0.0001,
        rho=(1100, 2200),
        priority=1,
        src="nylon/Teflon-hard floor 0.05–0.2; priority=1 so the maximum is not taken",
    ),
    "ceramic": dict(
        zh="ceramic/enamel (glazed)",
        mu=0.30,
        tors=0.003,
        roll=0.0001,
        rho=(2000, 2600),
        src="glaze-wood/melamine 0.2–0.4",
    ),
    "glass": dict(zh="glass", mu=0.30, tors=0.003, roll=0.0001, rho=(2400, 2600), src="glass-wood 0.2–0.35"),
    "stainless": dict(
        zh="stainless/chrome-plated steel",
        mu=0.25,
        tors=0.003,
        roll=0.0001,
        rho=(7700, 8000),
        src="steel-steel dry 0.15–0.3, steel-plastic 0.2–0.3",
    ),
    "painted_steel": dict(
        zh="powder-coated/enamelled steel, tinplate",
        mu=0.30,
        tors=0.003,
        roll=0.0001,
        rho=(7700, 7900),
        src="powder coating 0.25–0.35",
    ),
    "bed_deck": dict(
        zh="care bed deck (powder-coated steel under a soft mattress)",
        mu=0.50,
        tors=0.020,
        roll=0.0030,
        rho=(7700, 7900),
        priority=1,
        src="same material as painted_steel. priority=1 makes the soft mattress-deck contact use the deck's hard contact parameters: "
        "the mattress top must be soft (an elbow sinks 1 cm), but the same soft parameters on the mattress underside let it "
        "sink 8 mm into the deck (measured). MuJoCo docs: the solref, solimp and friction of the higher-priority geom are used. "
        "Friction is the middle of fabric on powder-coated steel, 0.4–0.6",
    ),
    "aluminium": dict(
        zh="aluminium (anodised)",
        mu=0.30,
        tors=0.003,
        roll=0.0001,
        rho=(2650, 2800),
        src="aluminium-steel 0.3–0.45, low end for oxide film",
    ),
    "stone": dict(
        zh="stone/terrazzo (polished)",
        mu=0.40,
        tors=0.005,
        roll=0.0001,
        rho=(2300, 2800),
        src="polished stone dry 0.35–0.5",
    ),
    "fruit_skin": dict(
        zh="fruit skin (waxy)",
        mu=0.40,
        tors=0.006,
        roll=0.0015,
        rho=(700, 1050),
        src="apple/citrus-hard surface 0.3–0.5; rolling resistance coefficient about 0.04",
    ),
    "eggshell": dict(
        zh="eggshell",
        mu=0.35,
        tors=0.004,
        roll=0.0020,
        rho=(1000, 1100),
        absorbs=True,
        src="matt calcareous surface 0.3–0.4; rolling resistance for a whole raw egg (internal losses of the sloshing contents "
        "included), coefficient about 0.06 x radius 32 mm (with 0.0006 an ellipsoid egg pushed at 3 m/s rolled 18 m and "
        "did not stop within 8 s; only eggs use this material)",
    ),
    "food_dry": dict(
        zh="dry baked goods (bread, biscuits)",
        mu=0.50,
        tors=0.008,
        roll=0.0020,
        rho=(150, 600),
        absorbs=True,
        src="bread crust-hard surface 0.4–0.6",
    ),
    "wax": dict(zh="wax", mu=0.25, tors=0.004, roll=0.0002, rho=(850, 950), src="paraffin-hard surface 0.2–0.3"),
    "skin": dict(
        zh="skin",
        mu=0.60,
        tors=0.010,
        roll=0.0010,
        rho=(950, 1100),
        contact="tissue",
        absorbs=True,
        src="dry skin-plastic/metal 0.4–0.8",
    ),
    "mattress": dict(
        zh="mattress, cushion, pillow (fabric over foam)",
        mu=0.50,
        tors=0.020,
        roll=0.0030,
        rho=(20, 400),
        contact="cushion",
        absorbs=True,
        src="cover as fabric 0.4–0.6; contact as foam",
    ),
}
DEFAULT = "plastic_hard"

# Contact stiffness comes in four classes. solref = (time constant, damping ratio), solimp = (impedance low, high, transition
# width ...).
#   A MuJoCo contact is a spring-damper "in the acceleration sense": the resting penetration r = (1-d)/d · g · (dmax·time constant)²
#   does not depend on the object's mass; hitting at speed v sinks in at most about v x time constant / e. So a smaller time
#   constant is harder. The contact floor is 4 ms, or four simulation steps.
#   When two geoms touch, MuJoCo combines them by the global option solmix="series" (model.PHYSICS): the two stiffnesses in
#   series (time constants: sqrt of the mean of their squares; impedances: mean of the compliances (1-d)/d), so the softer side
#   dominates as with two real elastic bodies. Per-geom weights no longer exist (MuJoCo 4.1).
# Hard is the world default (world.PHYSICS solref, 4 ms; the measurements below were taken at 5 ms).
# Measured (0.3 kg cup):
#   hard    rests 0.003 mm deep; a 5 cm drop sinks 0.4 mm at most; falling at 2 m/s onto a 5 mm shelf does not pass through (a 10 ms
#           time constant does)
#   rubber about 0.004 mm, soft about 0.006 mm, cushion about 0.02 mm (from the formula above; all far below anything visible, the
#   stiffness only shows at impact)
CONTACT = {
    "hard": dict(
        zh="hard (ceramic, glass, metal, stone, wood, hard plastic, cardboard)",
        solref="0.004 1.5",
        solimp="0.99 0.999 0.001 0.5 2",
    ),
    "rubber": dict(zh="rubber, shoe soles, silicone, leather", solref="0.008 1.5", solimp="0.99 0.999 0.001 0.5 2"),
    "soft": dict(
        zh="rigid shells of fabric items (towels, clothes, hats), soft plastic bags",
        solref="0.01 1.5",
        solimp="0.99 0.999 0.002 0.5 2",
    ),
    "cushion": dict(zh="foam, mattresses, cushions, pillows", solref="0.02 1.5", solimp="0.99 0.999 0.004 0.5 2"),
}
# The four classes differ only in the time constant (impact stiffness); the impedance is 0.99 for all: a low-impedance contact creeps
# fast under tangential force. With 0.9 for the cushion class, a blanket and a throw pillow stacked on the armchair slid 9–14 mm in 3 s.
# Joint limits: with MuJoCo's default 20 ms time constant a 38 kg door swung to its stop at 3 rad/s overshoots 1.2°, a drawer at 1 m/s
# overshoots 4.7 mm; with 5 ms it is 0.3° and 0.5 mm.
# Damping ratio 1.5 (overdamped): with 1.0 a flap of a few grams bounces back 3° off its stop (the window restrictor flap rests at 87°
# instead of 90°) and a door rebounds at 14% of its incoming speed; with 1.5 the flap rests at 90.0° and the door rebound drops to 7%.
# Under the default soft limit that flap actually overshoots the stop by 7° and rests at 97°.
# The impedance of every limit is LIMIT_SOLIMP_LIGHT below (0.99-0.9999).
LIMIT_SOLREF = "0.005 1.5"
FLOOR = "laminate_floor"  # floor and walls are written by the room's build / the room asset; this names the material they should use

# ---------------------------------------------------------------- rules for light objects and light parts (always on)
# Mechanism (MuJoCo docs modeling.rst "Solver parameters", computation/index.rst "Parameters"; measured with MuJoCo 4.0.1):
#   a constraint lets through (1−d) of the "unconstrained acceleration" a_u; the resting penetration is
#   r = a_u·(1−d)·time constant²·damping ratio² (shared among the contact points). Under gravity a_u = g, independent of mass;
#   but under an external force F (a hand pressing, something resting on top) a_u = F/m, so lighter objects sink deeper: a 1 g object
#   pressed with 300 N sinks 4.2 mm, a 0.2 g one passes straight through a 20 mm table top.
#   Joint limits behave the same with a_u = torque / effective inertia. The impedance d is capped at 0.9999 (mjMAXIMP); with the
#   discrete integrator the limit and contact springs take effect as written when time constant x damping ratio ≥ timestep (stiffer
#   ones are replaced by refsafe with the stiffest non-bouncing spring the step can resolve), so light objects can be stiffer than the
#   global default.
#   The friction directions use only solimp[0] (d0); d0 is unchanged, so creep and grasping are unaffected; only the normal impedance
#   dw beyond a penetration of width is raised to 0.9999.
# Choices (measured):
#   * Scope: the light contact applies to every movable body of an asset whose WHOLE mass (after scene scaling) is below
#     LIGHT_MASS. Light parts of heavier assets (bag handles, box lids, caps on bottles) keep their material contact:
#     giving them the stiff light contact made self-contact inside the asset blow up (tote_bag, shoe_box).
#   * LIGHT_MASS 0.035 kg: a heavy robot hand striking a 40-80 g object onto a table pushed it deeper and launched it
#     faster with the light contact than without (tooth_mug 40 g: support penetration 0.4 -> 9.5 mm, 0.44 -> 3.1 m/s;
#     call_button 50 g: 4.4 -> 15-31 m/s), so the rule stops below that mass.
#   * d0 0.97, width 0.5 mm: with d0 0.99 and a 0.2 mm width, resting light objects kept jittering and never came to rest
#     (peanut, bandage, toothpick, lint roller). d0 0.97 cures that; friction creep in a two-finger grip goes from
#     0.0021 to 0.0032 mm/s (micro test), no slip or drop.
LIGHT_MASS = 0.035  # assets (whole, scaled) lighter than this use LIGHT_CONTACT on all their movable bodies
# Crumbs too: at the 2 ms step a 0.05-0.1 g body squeezed between a 1.5 kg robot hand and a table blew up with the light contact
# (toothpick 2650 rad/s, seed_shell_1 22-87 m/s), so bodies under 0.15 g kept their material contact. At the 1 ms step (tiago_dual
# and rby1a hands, press and pinch, 0.1 and 0.5 m/s, 3 seeds) nothing does: no NaN or warning, and the light contact is calmer than
# the material one (top speed toothpick 2.2 vs 3.4 m/s, seed_shell_1 1.7 vs 2.7, a 0.055 g fish-food pellet 0.57, as at 0.2 g).
# Damping ratio 1.5 (time constant x ratio 4.5 ms): with ratio 1 a light object squeezed by a robot hand was shot out faster
# than the 2v + 0.1 m/s bound in 12 more squeeze cases (eraser 1.8 m/s at a 0.1 m/s approach, cracker 5.1 m/s at 1.5 m/s);
# 1.5 brings them back under it. Cost: the 4 m/s sugar-packet shot through a 5 mm shelf is no longer caught.
# Time constant 0.004 = 2 x the 2 ms timestep, the project's floor then, kept with the 1 ms step (not the engine's floor: refsafe only raises a time constant whose product with
# the damping ratio is below one timestep, to timestep / ratio, so 0.003 1.5 or 0.002 1 are used as written; measured with
# MuJoCo 4.0.1). With 0.003 the whole room chattered at rest: pill organiser, glasses case and sweets bounced one gravity step per step, 125 of 506 trees
# never fell asleep and a sweet crept 8-56 mm in 20 s. With 0.004: 43 awake, nothing over 1 mm (baseline 48 and 0). Cost on the
# 107-item drop list: tunnelling 13 -> 14 items, impact over-penetration 73 -> 77.
LIGHT_CONTACT = dict(solref="0.004 1.5", solimp="0.97 0.9999 0.0005 0.5 2")
LIGHT_RG_MASS = 0.1  # free root bodies lighter than this get the inertia floor (LIGHT_RG below)
# Mixed in series with the other side (model.PHYSICS solmix); the higher-priority side wins outright, so priority=1 surfaces such as
# the bed deck, chair frames and wheels are unaffected. Friction coefficients, condim and priority are not changed.
LIMIT_SOLIMP_LIGHT = "0.99 0.9999 0.001 0.5 2"  # all limits (except where the author wrote limit_solimp): impedance 0.95–0.99 -> 0.99–0.9999

# ---------------------------------------------------------------- special contact and limit classes (one place for every value
# outside the four material classes). An asset body names one with "contact_class" (contact) and a joint with
# "limit_class" (its limit); builders and rooms import the dicts instead of writing the numbers. A class carries solref and solimp
# together (and priority where it has one).
PAD_SOLREF = "0.010 1.5"  # priority-0 robot finger pads; the measurements are at src/robocare/robots/hands.py (PAD_PRIORITY, PAD_SOLREF)
PINCH_DIRECT = "-15000 -245"  # cloth contacts meant for the pinch set (finger pads): direct form, 0.5-1.9 mm fingertip sink (mixed parameters made fingertips sink)
# Explicit opt-in for backed panels in the first two geom user slots. The values
# encode onset as a fraction of half thickness, and limiting damping time in seconds.
PANEL_RESPONSE = (0.8, 0.0005)
_PANEL_USER = " ".join(map(str, PANEL_RESPONSE))
# The two rug grades have different shallow damping ratios. Each needs
# less extra damping near its midplane than a rigid plate or liner.
_CARPET_LIMIT = 0.0007
_FLATWEAVE_LIMIT = 0.0024
PANEL_LIMITS = (PANEL_RESPONSE[1], _CARPET_LIMIT, _FLATWEAVE_LIMIT)
SPECIAL = {
    # Cloth over a rigid backing. Lower impedance lets opposing contact rows relax.
    # Hold tc * damping ratio at 24 ms to limit the stroke without stiffening the reference spring.
    "supported_cloth": dict(solref="0.001 24", solimp="0.3 0.4 0.002 0.5 2"),
    # Thin supported faces: shorten the viscous stopping distance before the inner face can load.
    # Keep tc * damping ratio at the original material value to preserve the reference spring.
    "thin_rigid_panel": dict(solref=CONTACT["hard"]["solref"], solimp=CONTACT["hard"]["solimp"], user=_PANEL_USER),
    "backed_silicone_liner": dict(
        solref=CONTACT["rubber"]["solref"], solimp=CONTACT["rubber"]["solimp"], user=_PANEL_USER
    ),
    # Rounded tread ends overlap the flat rubber pads. Lower impedance lets
    # redundant rows relax as an item pivots over the seam. The 12 ms product
    # of time constant and damping ratio keeps the rubber reference spring.
    "backed_rubber_corner": dict(solref="0.004 3", solimp="0.3 0.4 0.002 0.5 2"),
    # Retain each carpet's original shallow response. An impact that reaches
    # the internal face can otherwise load both sides against the floor.
    "backed_carpet": dict(
        solref="0.004 2", solimp=CONTACT["soft"]["solimp"], user=f"{PANEL_RESPONSE[0]} {_CARPET_LIMIT}"
    ),
    "backed_flatweave": dict(
        solref="0.004 6", solimp=CONTACT["soft"]["solimp"], user=f"{PANEL_RESPONSE[0]} {_FLATWEAVE_LIMIT}"
    ),
    # rubber grade with a 10 ms time constant: the priority-0 pads of TIAGo++, RB-Y1 and G1 (Stretch's pads keep priority 1 and the rubber grade)
    "pad": dict(solref=PAD_SOLREF, solimp=CONTACT["rubber"]["solimp"]),
    # spring-column soft surfaces (src/robocare/physics/soft_surface.column_surface): the softness comes from the column springs, the contact
    # itself stays at the hard 5 ms (the columns keep 0.005), priority 1 over the person and the objects on it
    "spring_surface": dict(solref="0.005 1.5", solimp="0.99 0.999 0.001 0.5 2", priority=1),
    # rigid stand-in for a column surface (benchmark/objects/nursery/common.slab_geom, opening columns=off): hard contact, priority 1 as the columns
    "support_slab": dict(solref=CONTACT["hard"]["solref"], solimp=CONTACT["hard"]["solimp"], priority=1),
    # the resident's tissue blocks: the contact class of the "skin" material (contact_body.apply_contact writes it on every fitted
    # block; the single source, body.yaml no longer repeats it): 4 ms, damping ratio 1 (no rebound)
    "tissue": dict(solref="0.004 1.0", solimp="0.99 0.999 0.001 0.5 2"),
    # flex cloth of the soft-goods tables (benchmark/<room>/data/soft.json): soft by default; PINCH_DIRECT for the pinch set
    "cloth_flex": dict(solref="0.02 1", solimp="0.99 0.999 0.001 0.5 2"),
    # spring-latch tips that must not be driven through their strike (mahjong_case_leather; a local fix, the root fix is
    # the latch armature): direct form (stiffness 5000, damping 1000). Under solmix series it is mixed like any class (it enters as
    # the time constant 1/sqrt(5000) = 14 ms, see series_solref) and the pair stays in direct form: stiffness 8475 against hard,
    # 5814 rubber, 4706 soft, 1818 cushion; its own 5000 only against itself (the engine's old element-wise minimum is gone)
    "latch_direct": dict(solref="-5000 -1000", solimp="0.99 0.999 0.001 0.5 2"),
}
# Joint-limit classes (meta joint "limit_class"; an explicit limit_solref / limit_solimp still wins). "limit_thread": the lift slider and
# turn of threaded caps (a tightened cap pulled with 50 N rises 0.16 mm instead of 0.9 mm with the default).
LIMITS = {
    "default": dict(solreflimit=LIMIT_SOLREF, solimplimit=LIMIT_SOLIMP_LIGHT),
    # solreflimit None: the constraint time constant (constraint_solref: 2 timesteps, damping ratio 1)
    "limit_thread": dict(solreflimit=None, solimplimit="0.99 0.9999 0.0001 0.5 2"),
}


def contact_class(name):
    """The parameter dict of a contact class: one of CONTACT, "light" (LIGHT_CONTACT) or SPECIAL. KeyError for an unknown name."""
    if name in CONTACT:
        return CONTACT[name]
    if name == "light":
        return LIGHT_CONTACT
    return SPECIAL[name]


def contact_of(material):
    """The contact class name of a material: its "contact" attribute, "hard" when unset; an unknown material as DEFAULT."""
    return (MATERIALS.get(material) or MATERIALS[DEFAULT]).get("contact", "hard")


def contact_attr(name):
    """The <geom> attribute string of a contact class: solref and solimp always together, priority when the class has one."""
    c = contact_class(name)
    s = f' solref="{c["solref"]}" solimp="{c["solimp"]}"'
    if "user" in c:
        s += f' user="{c["user"]}"'
    return s + (f' priority="{c["priority"]}"' if c.get("priority") else "")


# Smallest time constant of a constraint (joint limit, tendon limit, equality) on a light part, in timesteps. A 6.8 g pill-box lid
# pressed into its closed stop rebounds below 2.5 steps (0 -> 1.5-4.5 deg past the stop, 20-35 rad/s, under a 5 kg box at 2.2-2.4 ms)
# and stays put from 2.5 on; 3 keeps a margin.
LIMIT_TC_MIN_STEPS = 3.0

# ---------------------------------------------------------------- constraint time constant (joint limits of a class, tendon limits,
# equalities). One rule:
#   * the constraint class (limit_class "limit_thread", the resident's joint and tendon limits in joints.yaml, every equality that
#     does not write its own solref: model.head's <default><equality>, and the "eq" table rule): time constant CONSTRAINT_STEPS
#     timesteps (2 ms at the 1 ms step), damping ratio as written (1; the resident's fingers 4);
#   * light-part floor, on every limited joint, limited tendon and equality of a compiled scene (constraint_floor, applied where a
#     scene is compiled): at least LIMIT_TC_MIN_STEPS timesteps (3 ms) when the moving side is lighter than LIGHT_MASS: a joint's
#     body subtree, a tendon's lightest jointed body subtree, an equality's lighter non-world body subtree. Authored values
#     (limit_solref, a solref written on an equality) are kept and get the floor as well; the default joint limit
#     (LIMIT_SOLREF with limit_tc's mass rule) is unchanged and already at or above it. Contacts are not constraints here.
# The limit and equality time constants span two steps at 1 ms.
CONSTRAINT_STEPS = 2.0


def constraint_tc(dt=None):
    """Time constant of the constraint class: CONSTRAINT_STEPS timesteps."""
    return CONSTRAINT_STEPS * (timestep() if dt is None else dt)


def constraint_solref(ratio=1.0, dt=None):
    """solref string of the constraint class (time constant constraint_tc, the given damping ratio)."""
    return f"{constraint_tc(dt):g} {float(ratio):g}"


def constraint_floor(model):
    """The light-part floor on a compiled model, in place: every standard-form limit (joint, tendon) and equality time constant is at
    least LIMIT_TC_MIN_STEPS timesteps when its moving side is lighter than LIGHT_MASS (subtree mass; see the comment above). Flex
    equalities (calibrated soft goods) are left alone. Returns {"joint": n, "tendon": n, "equality": n} changed."""
    import mujoco

    m = model
    lo = LIMIT_TC_MIN_STEPS * float(m.opt.timestep)
    sm = m.body_subtreemass
    out = dict(joint=0, tendon=0, equality=0)

    def light(bodies):
        ms = [float(sm[b]) for b in bodies if b > 0]
        return bool(ms) and min(ms) < LIGHT_MASS

    def raise_(ref, i, key):
        if 0 < ref[i, 0] < lo and ref[i, 1] > 0:
            ref[i, 0] = lo
            out[key] += 1

    for j in range(m.njnt):
        if m.jnt_limited[j] and light([int(m.jnt_bodyid[j])]):
            raise_(m.jnt_solref, j, "joint")
    for t in range(m.ntendon):
        if not m.tendon_limited[t]:
            continue
        bodies = []
        for w in range(int(m.tendon_adr[t]), int(m.tendon_adr[t] + m.tendon_num[t])):
            ty, o = int(m.wrap_type[w]), int(m.wrap_objid[w])
            if ty == int(mujoco.mjtWrap.mjWRAP_JOINT):
                bodies.append(int(m.jnt_bodyid[o]))
            elif ty == int(mujoco.mjtWrap.mjWRAP_SITE):
                bodies.append(int(m.site_bodyid[o]))
        if light(bodies):
            raise_(m.tendon_solref_lim, t, "tendon")
    for e in range(m.neq):
        ty, ot = int(m.eq_type[e]), int(m.eq_objtype[e])
        o1, o2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        if ty in (int(mujoco.mjtEq.mjEQ_CONNECT), int(mujoco.mjtEq.mjEQ_WELD)):
            if ot == int(mujoco.mjtObj.mjOBJ_SITE):
                bodies = [int(m.site_bodyid[x]) for x in (o1, o2) if x >= 0]
            else:
                bodies = [x for x in (o1, o2) if x >= 0]
        elif ty == int(mujoco.mjtEq.mjEQ_JOINT):
            bodies = [int(m.jnt_bodyid[x]) for x in (o1, o2) if x >= 0]
        else:
            continue
        if light(bodies):
            raise_(m.eq_solref, e, "equality")
    return out


def limit_tc(mass, dt=None):
    """Time constant of a default joint limit on a moving part of this mass (kg): LIMIT_SOLREF's 5 ms down to LIGHT_MASS, below it
    5 ms x sqrt(mass / LIGHT_MASS), at least LIMIT_TC_MIN_STEPS timesteps. The limit's stiffness per unit mass goes as 1 / tc^2, so
    this keeps the stop's physical stiffness (mass / tc^2) at that of a 35 g part, continuous in the mass (parts under 12.6 g sit on
    the floor). Why: a light part (a 3-12 g switch, rocker or latch lever) hit at speed went 2-9 deg past a 5 ms stop at the 1 ms
    step without the armature it carried at 2 ms; at 3 ms it stays within 1 deg of the old values. Old armature / rule at 5 ms /
    rule at 3 ms, rby1a hand at 1 m/s: kettle switch 2.28 / 4.02 / 2.53 deg, kettle_2 2.08 / 4.16 / 2.80, bed_head_light rocker
    2.75 / 4.79 / 3.36; 5 kg on the food carrier latch levers: 5.1 / 8.0 / 2.9 and 3.6 / 8.9 / 2.2."""
    tc, ratio = (float(x) for x in LIMIT_SOLREF.split())
    dt = timestep() if dt is None else dt
    if mass is None or mass >= LIGHT_MASS:
        return tc
    return max(LIMIT_TC_MIN_STEPS * dt, tc * math.sqrt(max(float(mass), 0.0) / LIGHT_MASS))


def limit_attr(j, mass=None):
    """solreflimit / solimplimit of one meta joint: its own limit_solref / limit_solimp, else its limit_class (solreflimit None: the
    constraint class, constraint_solref), else "default", whose time constant follows the moving part's mass (limit_tc; mass None:
    LIMIT_SOLREF as written). The light-part floor of every limit is applied to the compiled scene (constraint_floor)."""
    c = LIMITS[j.get("limit_class") or "default"]
    ref = j.get("limit_solref") or c["solreflimit"] or constraint_solref()
    if not j.get("limit_solref") and not j.get("limit_class") and mass is not None:
        tc = limit_tc(mass)
        if tc != float(LIMIT_SOLREF.split()[0]):
            ref = f"{float(f'{tc:.3g}'):g} {LIMIT_SOLREF.split()[1]}"
    return ref, j.get("limit_solimp") or c["solimplimit"]


def timestep():
    """The room's timestep (src/robocare/physics/model.PHYSICS)."""
    from robocare.physics.model import PHYSICS

    return float(PHYSICS["timestep"])


def refsafe_tc(tc, ratio, dt=None):
    """The time constant the engine actually uses for a standard-form solref (tc, damping ratio) with refsafe on (MuJoCo 4.0.1, measured
    from efc_KBIP): tc as written while tc x ratio >= timestep, otherwise timestep / ratio.
    So 0.002 1 and 0.003 1.25 are used as written, 0.001 1.5 becomes 1.33 ms and 0.003 0.5 becomes 4 ms (within 0.05 %). Normal rows
    only: the friction rows of a contact keep the written time constant (step.friction_b0)."""
    dt = timestep() if dt is None else dt
    return max(float(tc), dt / max(float(ratio), 1e-12))


def series_solref(r1, r2):
    """The solref of two touching geoms under solmix="series" (model.PHYSICS): MuJoCo 4.1's mj_mixSolRef, ported line for line.
    Standard form (time constant, damping ratio) on both sides stays standard; a direct form (-stiffness, -damping) on either side
    gives a direct result."""
    r10, r11 = (float(x) for x in r1)
    r20, r21 = (float(x) for x in r2)
    std1, std2 = r10 > 0 and r11 > 0, r20 > 0 and r21 > 0
    dir1, dir2 = r10 <= 0 and r11 <= 0, r20 <= 0 and r21 <= 0
    if (std1 or dir1) and (std2 or dir2):
        k1_zero, k2_zero = dir1 and r10 == 0, dir2 and r20 == 0
        if k1_zero or k2_zero:
            if k1_zero and k2_zero:
                b1, b2 = -r11, -r21
                lo, hi = min(b1, b2), max(b1, b2)
                b = lo / (0.5 * (1 + lo / hi)) if b1 > 0 and b2 > 0 else 0.0
            else:
                b = -r11 if k1_zero else -r21
            return (0.0, -b if b > 0 else 0.0)
        s1 = r10 * r11 if std1 else 1 / math.sqrt(-r10)
        s2 = r20 * r21 if std2 else 1 / math.sqrt(-r20)
        z1 = r11 if std1 else 0.5 * (-r11) * s1
        z2 = r21 if std2 else 0.5 * (-r21) * s2
        smax = max(s1, s2)
        if smax > 0:
            c1, c2 = (s1 / smax) ** 2, (s2 / smax) ** 2
            zeta = (c1 * z1 + c2 * z2) / (c1 + c2)
            s_ = smax * math.sqrt(0.5 * (c1 + c2))
            if std1 and std2:
                return (s_ / zeta, zeta)
            b = 2 / s_ * zeta
            return (-((1 / s_) ** 2), -b if b > 0 else 0.0)
    if r10 > 0 and r20 > 0:  # malformed mixed signs: the engine's legacy rule
        return (0.5 * (r10 + r20), 0.5 * (r11 + r21))
    return (min(r10, r20), min(r11, r21))


def series_solimp(i1, i2):
    """The solimp of two touching geoms under solmix="series": MuJoCo 4.1's mj_mixSolImp. d0 and dwidth: harmonic mean (the mean
    of the compliances (1-d)/d); width, midpoint and power: arithmetic mean."""
    i1, i2 = [float(x) for x in i1], [float(x) for x in i2]
    out = []
    for k in range(2):
        d1, d2 = i1[k], i2[k]
        lo, hi = min(d1, d2), max(d1, d2)
        out.append(lo / (0.5 * (1 + lo / hi)) if d1 > 0 and d2 > 0 else 0.0)
    return tuple(out + [0.5 * (x + y) for x, y in zip(i1[2:], i2[2:])])


def mixed(a, b):
    """solref and solimp of two contact classes in contact (names or dicts with solref / solimp / priority), as the engine mixes two
    geoms: the higher priority wins outright; at equal priority series_solref / series_solimp. Returns (solref, solimp) as tuples
    of floats."""
    A, B = (contact_class(x) if isinstance(x, str) else x for x in (a, b))
    pa, pb = int(A.get("priority", 0)), int(B.get("priority", 0))
    sa, sb = [float(x) for x in A["solref"].split()], [float(x) for x in B["solref"].split()]
    ia, ib = [float(x) for x in A["solimp"].split()], [float(x) for x in B["solimp"].split()]
    if pa != pb:
        return (tuple(sa), tuple(ia)) if pa > pb else (tuple(sb), tuple(ib))
    return series_solref(sa, sb), series_solimp(ia, ib)


def is_light(asset_mass):
    """True when the rules are on and an asset of this total mass (kg, after scene scaling) counts as light."""
    return asset_mass < LIGHT_MASS


def wants_inertia_floor(body_mass, is_free_root):
    """True when the rules are on and this body gets the LIGHT_RG inertia floor: free root bodies lighter than LIGHT_RG_MASS
    (thin rods, nuts, pills spinning about a thin axis). Parts inside an articulated asset and massless chain links are left alone."""
    return is_free_root and body_mass < LIGHT_RG_MASS


# Inertia floor for light bodies: the radius of gyration about every principal axis is at least LIGHT_RG (I_i ≥ m·LIGHT_RG²).
# Toothpicks, chopsticks, pills and nuts have only 1e-11–1e-8 kg·m² about their thin axis; one knock sets them spinning at hundreds
# to thousands of rad/s, a hull edge turns past a face in one step, each contact kicks the body up and the energy keeps growing.
# The floor scales with mass (rather than an absolute value): an absolute floor of 1e-7 cures chopsticks, but raises a 0.1 g
# sunflower-seed shell a hundredfold and it wobbles for 6 s without settling (measured).
# Only the inertia changes, not mass or centre of mass, so gravity and resting forces are unchanged; a 6 mm chopstick really has a
# 2.1 mm radius of gyration about its long axis, raised to 2.5 mm its inertia grows 1.4 times, which is not visible.
# 2.5 mm, half the former 5 mm: measured on the nine lightest objects (0.3 m tilted drops and 0.3 m/s side knocks, at 1 and 0.5 ms),
# no NaN at either value; peak spin rises 1.1-8 times (a pill 132 -> 300 rad/s, a chopstick 20 -> 160) but round parts settle
# sooner (a pill: at 5 mm two of three seeds still rolling after 2.5 s, 31-70 mm away; at 2.5 mm at rest in 0.9-1.1 s; toothpicks
# alike). Independent of the timestep.
LIGHT_RG = 0.0025
_INERT_CACHE = {}


def body_inertials(asset):
    """Compile the asset alone (mass not scaled) and return {body name: (mass, centre of mass pos, principal axes quat, principal
    inertia)}, all in the body's own frame. Cached per asset directory."""
    import os

    key = (asset.dir, os.path.getmtime(os.path.join(asset.dir, "object.json")))
    if key in _INERT_CACHE:
        return _INERT_CACHE[key]
    import mujoco

    keep = getattr(asset, "prefix", None)
    xml = (
        "<mujoco><asset>"
        + asset.asset_xml
        + "</asset><worldbody>"
        + asset.body_xml(fixed=True, prefix="m", _bare=True)
        + "</worldbody></mujoco>"
    )
    if keep is not None:
        asset.prefix = keep
    m = compile_spec(mujoco.MjSpec.from_string(xml))
    out = {}
    for b in range(1, m.nbody):
        out[m.body(b).name[2:]] = (
            float(m.body_mass[b]),
            m.body_ipos[b].copy(),
            m.body_iquat[b].copy(),
            m.body_inertia[b].copy(),
        )
    _INERT_CACHE[key] = out
    return out


def light_inertial(asset, body, ms):
    """When the rules are on: the <inertial> fragment of this light body with the LIGHT_RG floor applied; an empty string when no
    floor is needed (or the inertia is unavailable). ms is the scene's mass scale."""
    p = body_inertials(asset).get(body)
    if not p or p[0] <= 0:
        return ""
    mass, pos, quat, I = p
    mass, I = mass * ms, I * ms
    floor = mass * LIGHT_RG**2
    if (I >= floor).all():
        return ""
    I = [max(float(x), floor) for x in I]
    return (
        f'<inertial pos="{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}" quat="{quat[0]:.8g} {quat[1]:.8g} {quat[2]:.8g} {quat[3]:.8g}" '
        f'mass="{mass:.6g}" diaginertia="{I[0]:.6g} {I[1]:.6g} {I[2]:.6g}"/>'
    )


WALL = "painted_wall"


def _mu(material, m):
    """Sliding friction of a material: the table's, or the correction when the "mu" switch is on (src/robocare/physics/table_rules.py)."""
    from . import table_rules as table_rules

    if table_rules.on("mu") and material in table_rules.MU:
        return table_rules.MU[material]
    return m["mu"]


def friction(material):
    m = MATERIALS.get(material) or MATERIALS[DEFAULT]
    return _mu(material, m), m["tors"], m["roll"]


def friction_str(material):
    """The friction attribute value of a material ("0.35 0.005 0.0001")."""
    return " ".join(f"{x:g}" for x in friction(material))


FLOOR_FRICTION = friction_str(FLOOR)  # "0.35 0.005 0.0001": every room floor, shell floor and stand-in floor
WALL_FRICTION = friction_str(WALL)  # "0.5 0.005 0.0001": walls, including temporary shells


# ---------------------------------------------------------------- rolling resistance of round things
# Dimensionless rolling-resistance coefficient Crr of a round object of this material rolling on a hard household floor or table
# (rolling torque = Crr x radius x N; MuJoCo's rolling friction is that lever arm, Crr x radius, with condim 6). Sources: hard spheres
# and cylinders on hard floors 0.001-0.01 (marble 0.001-0.003, bowling and billiard balls about 0.01, glass and steel lower), hard
# plastic about 0.005-0.01; deformable or soft shells and food much higher (apple about 0.04, cloth/foam balls 0.05-0.1). The floor's
# own value enters as MuJoCo's maximum of the two geoms' rolling friction (rugs and mattresses carry their own, larger lever).
CRR = dict(
    plastic_hard=0.008,
    plastic_soft=0.02,
    ceramic=0.006,
    glass=0.005,
    stainless=0.005,
    painted_steel=0.005,
    aluminium=0.005,
    stone=0.005,
    wood_finished=0.01,
    wood_finished_hard=0.01,
    wood_raw=0.012,
    laminate=0.01,
    rubber=0.015,
    rubber_wheel=0.015,
    silicone=0.02,
    shoe_sole=0.03,
    wax=0.02,
    fruit_skin=0.04,
    eggshell=0.03,
    food_dry=0.05,
    paper=0.03,
    paper_coated=0.02,
    cardboard=0.03,
    leather=0.05,
    fabric=0.08,
    fabric_knit=0.1,
    foam=0.1,
    cover_spring_surface=0.1,
    antislip_pad=0.05,
)
CRR_DEFAULT = 0.01


def rolling_lever(material, radius):
    """MuJoCo rolling friction (metres) of a round body of this material and rolling radius: Crr x radius."""
    return CRR.get(material, CRR_DEFAULT) * float(radius)


def geom_attr(material, condim=None, wheel=None, light=False, roll=None):
    """Return the attribute string written into <geom>. wheel=dict(radius, crr): rolling friction is Crr x radius, and condim=6.
    light=True (from is_light): the contact stiffness becomes LIGHT_CONTACT regardless of material.
    roll (metres): this body's own rolling-resistance lever arm b = Crr x rolling radius (the body's "roll" in its description, with
    condim 6). Only the rolling friction changes; priority, sliding and torsional friction and contact stiffness follow the material
    (unlike wheel, which also sets priority=1). Without it the output is unchanged."""
    m = MATERIALS.get(material) or MATERIALS[DEFAULT]
    mu, tors, roll = _mu(material, m), m["tors"], (m["roll"] if roll is None else roll)
    if wheel:
        roll = wheel.get("crr", 0.02) * wheel["radius"]
        if wheel.get("patch"):
            tors = mu * wheel["patch"] * 2.0 / 3.0
        condim = 6
    s = f' friction="{mu:g} {tors:g} {roll:g}"'
    if condim:
        s += f' condim="{condim}"'
    cls = contact_of(material)
    if light:
        c = LIGHT_CONTACT
        s += f' solref="{c["solref"]}" solimp="{c["solimp"]}"'
    elif cls != "hard":  # hard is the model's global default and is not written
        c = contact_class(cls)
        s += f' solref="{c["solref"]}" solimp="{c["solimp"]}"'
    if (
        m.get("priority") or wheel
    ):  # wheels get priority=1 too: torsional and rolling friction are the wheel's own, not the
        # maximum with the floor (the floor's torsional coefficient would lock the casters)
        s += f' priority="{m.get("priority", 1)}"'
    return s


# ---------------------------------------------------------------- joint dynamics
# One set of rules per joint role. Units: hinge I in kg·m², damping N·m·s/rad, friction N·m; slide I in kg, damping N·s/m, friction N.
#   damping    joints without a spring: c = I / tau. tau is "the time for the speed to decay to 37% after a push and release",
#              set per role. (Equivalent to a virtual spring with natural period 2π·2ζ·tau and damping ratio ζ; without a spring there
#              is no natural frequency, so a time constant is clearer.)
#              joints with a return spring: c = 2·zeta·sqrt(k·I), zeta is the damping ratio (buttons use 1.0, critical damping, no bounce).
#   dry friction  f = f0 + fI·I + fG·G + fL·N. G is the largest gravity torque over the range (or gravity component along the slide),
#              N the weight carried by this wheel.
#              Roles with fG >= 1 (lids on damped hinges, glasses temples) stay wherever they are released; those with a very small fG
#              (bin lids) fall back under gravity.
#   armature   when a part is very light (a 1 g button, a 5 g temple), the effective inertia at the joint is raised to I_MIN so that
#              limits and friction constraints are stable at the 1 ms step. The inertia needed scales with the step squared: the
#              floor was 2e-6 kg·m² / 0.02 kg at the former 2 ms step and is a quarter of that at 1 ms.
# Every functional joint names its role explicitly in its description ("role"; a name outside ROLES is an error). A role carries
#   the dynamics rule above (tau / zeta, f0, fI, fG, fL) for joints whose description writes no values, and
#   band       what a hand must apply to operate the part: (lo, hi, unit). "N": the force at the handle (hinges: generalized force at
#              HAND_REACH x the reach of the part); "N m": the torque on the joint (knobs, caps). kind says what the band measures:
#              hold    the part stays where it is left; the band is the force to start it moving (friction + gravity at rest). A part
#                      that a closer or soft-close pulls into a seat at the end of its range (a sliding door's -2 mm seat) rests in
#                      that seat: its rest is measured from the seat, not from the reference position
#              return  the part springs back; the band is the force to hold it at the end of its travel (spring + friction). A joint
#                      whose own spring (stiffness, springref on the side it rests at) brings it back from the far end of its range is
#                      a return part, whatever it looks like (a clothespin jaw, a reacher trigger, a spring-shut flap)
#              fall    the part falls back under gravity; the band is the force to start lifting it. Judged below the part's
#                      over-centre angle (where the gravity torque on it changes sign): past it the open end is a rest of its own (a
#                      pail lid at 105 deg, a carry handle laid over)
#   stow       (fold) the object's other parts of this role are stowed first when one of them is worked: a wheelchair's footplates
#              go up before it folds (the role bench holds them at their far end, as it holds the latches open)
#   Parts that a hand moves only through another part (the trailing leaves of a telescopic sliding door, pushed along by the leading
#   leaf) are linkage: the set is operated, and judged, at the leaf the hand moves.
#              Roles without a band (generic, wheel, linkage, ...) are not operated by a hand.
#   band_rule  the continuous corrections of the band by the part's own physics (role_band): lo_w (a light part may start at
#              lo_w x its weight, never under lo_min), hi_w (a heavy part may need hi_w x its weight), lo_mg / hi_mg (per newton of
#              weight on top: curtains drag their own runners), r_ref (knobs: a knob of reach r scales the band by min(1, (r/r_ref)^2),
#              grip torque grows with the knob's size).
#   Sources of the bands: ADA 2010 Standards 404.2.9 (interior doors <= 22.2 N) and 309.4 (operable parts <= 22.2 N); switch and
#   push-button datasheets (tactile buttons 1.5-5 N over 1-3 mm; NKK maintained rockers 1.84 N); ball-bearing drawer runners 2-5 N
#   (the 1.5 N floor plus a creep check: project choice); re-closed screw caps 0.2-0.6 N m (project choice); mop-wringer pedals
#   50-150 N; child-safety catches: two actions (press, then pull or slide), each 2-30 N, never force alone (project choice).
ROLES = {
    # 38 kg door: damping about 7, friction about 0.8 N·m; a little over 1 N at the handle moves it
    "door": dict(zh="room door", tau=1.5, f0=0.30, fI=0.05, band=(5.0, 22.2, "N"), kind="hold"),
    # cabinet, wardrobe, toy and fridge doors (concealed cup hinge friction; the door stays where opened)
    "cabinet_door": dict(zh="cabinet door", tau=0.40, f0=0.08, fI=0.05, band=(1.0, 15.0, "N"), kind="hold"),
    "drawer": dict(
        zh="drawer", tau=0.25, f0=1.0, fI=0.4, band=(1.5, 15.0, "N"), kind="hold", creep=True
    ),  # runner friction about 1 N + 4% of the weight
    "window": dict(
        zh="sliding window, screen leaf, drop-side rail", tau=0.40, f0=2.0, fI=0.3, band=(2.0, 30.0, "N"), kind="hold"
    ),
    # dry friction about 0.5 N + 17% of the curtain weight (plastic runners in an aluminium track, μ 0.15–0.25); about 4 N for a
    # 2 kg blackout curtain. The band grows with the weight the pulled runner drags (the whole run behind it)
    "curtain": dict(
        zh="curtain (runners, hooks on a track)",
        tau=0.5,
        f0=0.5,
        fI=1.7,
        band=(0.5, 5.0, "N"),
        kind="hold",
        band_rule=dict(lo_mg=0.05, hi_mg=0.5),
    ),
    "lid_hold": dict(
        zh="damped lid, flap, glasses temple (stays anywhere)",
        tau=0.08,
        f0=0.002,
        fG=1.25,
        band=(0.5, 5.0, "N"),
        kind="hold",
        band_rule=dict(lo_w=2.5, lo_min=0.1, hi_w=0.6),
    ),
    # a thin, very light flap (a 2 g wipes-pack flap, I 5e-6 kg m^2) that a closing part drives against its stop: lid_hold otherwise. With
    # armature_rule alone a drawer closing on the pack's flap threw it 23.5 deg past the stop (1.96 with 1e-4; 7.2 with 2.5e-5; a stiffer
    # stop does not help: 5 deg at a 2 ms limit). Armature added on top of armature_rule.
    "light_flap": dict(
        zh="light flap",
        tau=0.08,
        f0=0.002,
        fG=1.25,
        armature=1e-4,
        band=(0.5, 5.0, "N"),
        kind="hold",
        band_rule=dict(lo_w=2.5, lo_min=0.1, hi_w=0.6),
    ),
    "lid_fall": dict(
        zh="lid that falls back under gravity",
        tau=0.15,
        f0=0.0005,
        fG=0.05,
        band=(0.2, 5.0, "N"),
        kind="fall",
        band_rule=dict(hi_w=0.6),
    ),
    "lift_lid": dict(
        zh="lid or stopper lifted vertically",
        tau=0.05,
        f0=0.02,
        fG=0.1,
        band=(0.5, 5.0, "N"),
        kind="hold",
        band_rule=dict(hi_w=0.6),
    ),
    "fold": dict(zh="folding hinge (held by a latch)", tau=0.2, f0=0.2, band=(2.0, 30.0, "N"), kind="hold", stow=True),
    "lever": dict(zh="lever, toggle, crank, hook", tau=0.05, f0=0.02, band=(1.0, 15.0, "N"), kind="hold"),
    # knob, cap: frictionloss is a soft constraint and creeps on a near-massless part (a cap turn frame of 1e-7 kg m2 turned under a
    # quarter of its 0.24 N m friction); the armature of the fingers on it (5e-5 kg m2) lets the friction hold: caps 0.05 -> 0.24-0.5 N m
    "knob": dict(
        zh="knob, valve, dial",
        tau=0.05,
        f0=0.01,
        band=(0.05, 0.3, "N m"),
        kind="hold",
        band_rule=dict(r_ref=0.02),
        armature=5e-5,
    ),
    # T = mu x F_axial x r at the seat (CAP_SEAT_FORCE_N, the cap's material, its seat radius); the band is the re-closed cap
    "cap": dict(zh="screw cap", tau=0.05, f0=0.03, band=(0.2, 0.6, "N m"), kind="hold", armature=5e-5),
    "rocker": dict(zh="rocker switch", tau=0.02, f0=0.004, fG=1.5, band=(1.5, 5.0, "N"), kind="hold"),
    "bead": dict(zh="abacus bead, bead on a string", tau=0.05, f0=0.1, band=(0.05, 1.0, "N"), kind="hold"),
    "bolt": dict(
        zh="lock slide, barrel bolt, gate, slide switch (stays)", tau=0.05, f0=1.0, band=(0.5, 10.0, "N"), kind="hold"
    ),
    "cover_snap": dict(
        zh="snap-fit cover or lid (battery cover, snap lid)", tau=0.05, f0=0.5, band=(2.0, 10.0, "N"), kind="hold"
    ),
    # rolling resistance sits in the tyre-floor contact (see geom_attr); the bearing keeps only a small friction
    "wheel": dict(zh="wheel axle (rolling bearing)", tau=30.0, f0=1e-4, fL=2e-5),
    "caster_swivel": dict(zh="caster swivel axis", tau=0.15, f0=0.001, fL=1e-4),
    "button": dict(
        zh="push button, key (spring return)", zeta=1.0, force=2.5, f0=0.05, band=(1.5, 5.0, "N"), kind="return"
    ),
    # pressed by a foot or a whole hand: floor-lamp foot switches, wall flush plates, push-to-ignite gas knobs, airpot pumps
    "heavy_button": dict(
        zh="foot switch, flush button, safety push knob, pump",
        zeta=1.0,
        force=10.0,
        f0=0.2,
        band=(5.0, 22.2, "N"),
        kind="return",
    ),
    "lever_spring": dict(
        zh="spring-return lever", zeta=1.0, torque=0.45, f0=0.01, band=(2.0, 25.0, "N"), kind="return"
    ),
    "pedal": dict(zh="pedal (spring return)", zeta=1.0, torque=0.45, f0=0.01, band=(10.0, 150.0, "N"), kind="return"),
    "latch": dict(zh="latch bolt (spring return)", zeta=1.0, force=4.0, f0=0.05, band=(2.0, 10.0, "N"), kind="return"),
    # a catch that takes a deliberate action: the two actions of a child-safety catch (press, then pull or slide; each a spring-return
    # part, the second blocked until the first is done), and the fold / anti-tip catches of walking aids and ramps. Not "hard to
    # move" by force alone: each action stays inside a hand's reach
    "safety_catch": dict(
        zh="child-safety catch, fold or anti-tip catch",
        zeta=1.0,
        force=10.0,
        f0=0.1,
        band=(2.0, 30.0, "N"),
        kind="return",
    ),
    "pull_cord": dict(
        zh="pull-cord switch (spring return)", zeta=1.0, force=6.0, f0=0.05, band=(5.0, 10.0, "N"), kind="return"
    ),
    "elastic": dict(zh="elastic band or cord segment (its spring is the material)", tau=0.1, f0=0.0),
    "linkage": dict(zh="driven pivot in a linkage (door closer arm, coupled runner)", tau=0.5, f0=0.0),
    "telescopic": dict(zh="telescopic leg (held by a pin)", tau=0.05, f0=3.0),
    "actuated": dict(zh="electric actuator/gas spring", tau=0.1, f0=0.5, f0_slide=5.0),
    # moved by something other than a hand: soft-close dampers, motor-driven louvres, tip-over switches pressed by the floor
    "non_manual": dict(zh="not operated by hand (damper, motor, tip-over switch)", tau=0.1, f0=0.01, fG=0.2),
    "generic": dict(zh="other", tau=0.1, f0=0.01, fG=0.2),
    # a small geared motor reflects J_rotor x N^2 onto what it turns (rotor ~1e-8 kg m2, gear N ~100:1: 1e-8 x 100^2 = 1e-4 kg m2): without it a few grams of felt
    # figures on a mobile's hanger (6.7e-7 kg m2) made the motor's speed loop unstable at the 1 ms step (spun at -5 rad/s)
    "geared": dict(zh="turned by a small geared motor (mobile hanger, turntable)", tau=0.1, f0=0.0, armature=1e-4),
}
HAND_REACH = 0.9  # a hand grips a hinged part at 0.9 x its reach (the farthest point of the part from the axis)
BAND_MARGIN = (
    1.2  # rule values are placed inside [lo x margin, hi / margin], so a measured start force sits in the band
)
CAP_SEAT_FORCE_N = (
    60.0  # axial force of a re-closed cap on its seat: a hand turning a cap closed, 0.3 x 60 N x 15 mm = 0.27 N m
)


I_MIN = dict(hinge=5e-7, slide=0.005)
# Joint springs under the discrete integrator: stiffness and damping are both implicit in the step (per-step amplitude
# |lambda|^2 = 1 / (1 + c·dt/I + k·dt²/I)), so a spring is stable at any omega·dt and the step itself adds about k·dt of damping.
# The damping written for a joint spring is therefore spring_damping(c, k) = max(0, c - k·dt), where c is the damping the role, the
# description or the band asks for. Measured on the single-asset spring bench against the same rule at 0.25 ms: |t90 error| median
# 14.3% -> 8.6%, maximum 33% -> 18%, no NaN or warning. Where k·dt is above c (the glasses case spring, the refrigerator's two key
# buttons) the step's own damping is more than asked for; accepted. The former guard (an armature bringing omega·dt to 1) is gone: it
# assumed explicit springs, and the latch chatter it was added for did not come from the springs (with or without it the latch tips
# sleep within 9 ms). One rule for every implicit joint spring, wherever it is written: asset joints, soft-surface columns, the
# resident's joints, hand-written device springs and springs a behaviour sets at run time (sites listed at spring_damping). Fixed
# tendon springs are explicit (no numerical damping) and are not compensated; the scene's passive actuators (door closers, pull-in
# ramps, one-way dampers) have no restoring bias stiffness, so they have nothing to compensate.


def spring_damping(c, k, dt=None):
    """The damping written for a joint spring k (N·m/rad or N/m) that should act as damping c: c less the k·dt the discrete step adds,
    not below 0. Scalars are rounded at 4 significant digits; arrays (per-DOF values written into a compiled model) are not.
    Every joint spring goes through it: asset joints (asset.py), soft-surface columns (soft_surface.py), the resident's joints
    (resident/joints.py, resident/body.py), hand-written device springs (benchmark s05/s06) and springs a behaviour writes at run time
    (spring_writer)."""
    dt = timestep() if dt is None else dt
    if np.ndim(c) or np.ndim(k):
        return np.maximum(0.0, np.asarray(c, float) - np.asarray(k, float) * dt)
    return float(f"{max(0.0, float(c) - float(k) * dt):.4g}")


def spring_writer(model, j):
    """A writer w((k, springref)) for a spring set on compiled joint j at run time (a behaviour's joint_spring output, a switch's
    state): the damping asked of the joint is fixed when the writer is made (the written damping plus the k·dt of the spring it was
    written for) and each write sets the DOF's damping to spring_damping(asked, k) at the model's timestep."""
    v, a = int(model.jnt_dofadr[j]), int(model.jnt_qposadr[j])
    dt = float(model.opt.timestep)
    asked = float(model.dof_damping[v]) + float(model.jnt_stiffness[j]) * dt

    def w(x):
        model.jnt_stiffness[j], model.qpos_spring[a] = x
        model.dof_damping[v] = max(0.0, asked - float(x[0]) * dt)

    return w


# Serial chains of light links (a coiled phone cord as 5 g links joined through 0.5 g gimbal bodies, a blood-pressure tube, a
# latch's lever-and-tip): a joint in a run of at least CHAIN_MIN_LINKS jointed bodies in series, each lighter than LIGHT_MASS, gets
# CHAIN_ARMATURE more. Measured (single-asset slam, shared pack): the big-button phone handset's cord at armature_rule alone: 17 of
# 20 links diverge (to 5.8e6 rad/s, engine warnings; 1 link at the old hand-tuned 2e-5); with 5e-5: none, at most 222 rad/s (1e-4:
# 163). The other chains hit by the rule calm down or stay as they were (slam top speed, rule alone -> with 5e-5: food carrier
# latches 412 -> 115 rad/s, mahjong case latches 523 -> 158, blood-pressure tube 287 -> 141, resistance bands 135-145 -> 137-152,
# shower hose 25 -> 24; no new warnings).
CHAIN_MIN_LINKS = 3
CHAIN_ARMATURE = 5e-5


def chain_links(bodies, name):
    """Number of jointed bodies lighter than LIGHT_MASS in the serial run through body `name` (its jointed light ancestors, itself,
    and its descendants while each has exactly one jointed light child); 0 when the body itself is not one. bodies: meta["bodies"]."""

    def light(b):
        return bool(b.get("joint")) and float(b.get("mass") or 0.0) < LIGHT_MASS

    if name not in bodies or not light(bodies[name]):
        return 0
    n, up = 1, bodies[name].get("parent")
    while up in bodies and light(bodies[up]):
        n, up = n + 1, bodies[up].get("parent")
    cur = name
    while True:
        kids = [k for k, b in bodies.items() if b.get("parent") == cur and light(b)]
        if len(kids) != 1:
            return n
        n, cur = n + 1, kids[0]


def armature_rule(jtype, I, role=None, chain=0):
    """The armature of a passive joint: the I_MIN floor (none for ball joints); a joint in a serial chain of at least CHAIN_MIN_LINKS light links (chain: chain_links) adds CHAIN_ARMATURE; a role with its own "armature"
    (light_flap) adds that. I: effective inertia at the joint without armature."""
    floor = float(f"{max(0.0, I_MIN.get(jtype, 0.0) - float(I)):.4g}")
    extra = float((ROLES.get(role) or {}).get("armature", 0.0)) if role else 0.0
    extra += CHAIN_ARMATURE if chain >= CHAIN_MIN_LINKS else 0.0
    return floor + extra


# Every passive joint's armature is armature_rule: there is no per-joint list. A part that needs more says so through its role (ROLES
# "armature", light_flap) or its structure (chain_links). Robot joints are not passive joints: their armature is the motors' reflected rotor
# inertia, set in robots/.


# Dry friction is a soft constraint in MuJoCo: the default impedance 0.9 means friction cancels only 90% of the applied force and the
# remaining 10% lets the joint creep (pedals and brake levers drift a few degrees per second under gravity).
# Raising the impedance to the 0.9999 cap cuts the creep speed to a thousandth.
SOLIMP_FRICTION = "0.9999 0.9999 0.001"


def joint_dynamics(role, jtype, I, G=0.0, load=0.0, rng=None):
    """Compute one joint's parameters from its role. I: effective inertia at the joint (other joints locked); G: largest gravity
    load over the range; load: weight carried by the wheel (N); rng: range (degrees or metres).
    Returns dict(damping, frictionloss, armature[, stiffness, springref])."""
    r = role_spec(role)
    arm = max(0.0, I_MIN[jtype] - I)
    Ie = I + arm
    out = {}
    if "zeta" in r:  # has a return spring
        span = abs(rng[1] - rng[0]) if rng else (0.003 if jtype == "slide" else 20.0)
        if jtype == "hinge":
            span = math.radians(span)
        k = (r.get("force", 2.5) if jtype == "slide" else r.get("torque", 0.3)) / max(span, 1e-6)
        out["stiffness"] = k
        out["damping"] = 2.0 * r["zeta"] * math.sqrt(k * Ie)
    else:
        out["damping"] = Ie / r["tau"]
    f0 = r.get("f0_slide", r["f0"]) if jtype == "slide" else r["f0"]
    out["frictionloss"] = f0 + r.get("fI", 0.0) * I + r.get("fG", 0.0) * G + r.get("fL", 0.0) * load
    out["armature"] = arm
    return {k: float(f"{v:.4g}") for k, v in out.items()}


_DYN_CACHE = {}


def measure_asset(asset):
    """Compile one asset alone into a MuJoCo model and measure, per joint, the effective inertia I, the largest gravity load G over
    the range, the weight carried by each wheel and the load against opening at rest (against0: gravity plus the asset's own passive
    actuators, so a door closer's moment counts in the door's start force). asset is a usd_import.Asset. Returns {joint name: dict(I, G, load, type, range)}.
    Cached per asset directory."""
    import os

    key = (asset.dir, os.path.getmtime(os.path.join(asset.dir, "object.json")))
    if key in _DYN_CACHE:
        return _DYN_CACHE[key]
    import mujoco
    import numpy as np

    B = asset.meta["bodies"]
    out = {}
    if any(b.get("joint") and b["parent"] for b in B.values()):
        keep = getattr(asset, "prefix", None)
        act = (asset.meta.get("actuator") or "").replace(
            "{P}", "m_"
        )  # the asset's own passive actuators (a door closer's torque)
        xml = (
            "<mujoco><asset>"
            + asset.asset_xml
            + "</asset><worldbody>"
            + asset.body_xml(fixed=True, prefix="m", _bare=True)
            + "</worldbody>"
            + (f"<actuator>{act}</actuator>" if act else "")
            + "</mujoco>"
        )
        if keep is not None:
            asset.prefix = keep
        m = compile_spec(mujoco.MjSpec.from_string(xml))
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        for v in range(m.nv):  # build the mass matrix column by column (works with every MuJoCo version)
            e, col = np.zeros(m.nv), np.zeros(m.nv)
            e[v] = 1.0
            mujoco.mj_mulM(m, d, col, e)
            M[:, v] = col
        total = float(sum(m.body_mass))
        nwheel = max(1, sum(1 for b in B.values() if b.get("joint") and b["joint"]["role"] == "wheel"))
        # Range probes need only the gravity component of qfrc_bias. Preserve
        # the full reference state for actuator forces, anchors and geom poses.
        # Tendon armature can add bias beyond the rigid-body recursion.
        probe = mujoco.MjData(m) if not m.ntendon else None
        for j in range(m.njnt):
            name = m.joint(j).name[2:]
            v, a = m.jnt_dofadr[j], m.jnt_qposadr[j]
            jt = "hinge" if m.jnt_type[j] == 3 else "slide"
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (0.0, 2 * np.pi if jt == "hinge" else 0.0)
            G = 0.0
            for q in np.linspace(lo, hi, 13):
                state = probe if probe is not None else d
                state.qpos[:] = m.qpos0
                state.qpos[a] = q
                if probe is None:
                    mujoco.mj_forward(m, state)
                else:
                    mujoco.mj_kinematics(m, state)
                    mujoco.mj_comPos(m, state)
                    mujoco.mj_comVel(m, state)
                    mujoco.mj_rne(m, state, 0, state.qfrc_bias)
                G = max(G, abs(float(state.qfrc_bias[v])))
            if probe is None:
                d.qpos[:] = m.qpos0
                mujoco.mj_forward(m, d)
            q0 = float(d.qpos[a])
            sgn = (
                1.0 if (hi - q0) >= (q0 - lo) else -1.0
            )  # opening: towards the far end of the range (as the bench pushes)
            b = int(m.jnt_bodyid[j])
            sub = [g for g in range(m.ngeom) if _under(m, int(m.geom_bodyid[g]), b)]
            reach = None
            if jt == "hinge" and sub:  # farthest point of the moving part from the axis: its geoms' box corners
                ax, p = d.xaxis[j], d.xanchor[j]
                sg = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
                box = m.geom_aabb[sub]  # (centre, half size) in each geom's frame
                loc = box[:, None, :3] + sg[None] * box[:, None, 3:]
                gp = (
                    np.einsum("gij,gkj->gki", d.geom_xmat[sub].reshape(-1, 3, 3), loc) + (d.geom_xpos[sub] - p)[:, None]
                )
                reach = float(np.linalg.norm(gp - (gp @ ax)[..., None] * ax, axis=-1).max())
            mat = (B.get(m.body(b).name[2:]) or {}).get("material")
            out[name] = dict(
                I=float(M[v, v]),
                G=G,
                load=total * 9.81 / nwheel,
                type=jt,
                mass=float(m.body_subtreemass[b]),
                reach=reach,
                against0=sgn * float(d.qfrc_bias[v] - d.qfrc_actuator[v]),
                mu=friction(mat)[0],
            )
    _DYN_CACHE[key] = out
    return out


def _under(m, b, anc):
    while b > 0:
        if b == anc:
            return True
        b = int(m.body_parentid[b])
    return False


def role_spec(role):
    """The ROLES entry of an explicit role. A role name outside ROLES is an error (there are no aliases: every functional joint names
    its role)."""
    if role not in ROLES:
        raise KeyError(f"joint role {role!r} is not a role of materials.ROLES")
    return ROLES[role]


def hand_lever(jtype, unit, reach):
    """Generalized force per unit of hand force: 1 for slides and for N m bands, HAND_REACH x reach (m) for hinges."""
    if jtype == "slide" or unit == "N m":
        return 1.0
    return max(HAND_REACH * float(reach or 0.05), 1e-3)


def role_band(role, jtype, meas):
    """(lo, hi, unit) of the hand force (torque) that operates a joint of this role, from the role's band and the part's own physics
    (meas: measure_asset's row: mass moved, reach, G, against0); None for roles without a band. Continuous in every input: the light /
    heavy / weight corrections of band_rule, and for hold roles that must hold against gravity (fG) the upper end is raised to what
    holding needs (a heavy lid that stays anywhere needs more than 5 N to start)."""
    r = role_spec(role)
    if "band" not in r:
        return None
    lo, hi, unit = r["band"]
    br = r.get("band_rule") or {}
    w = 9.81 * float(meas.get("mass") or 0.0)
    if "lo_w" in br:
        lo = min(lo, max(br.get("lo_min", 0.0), br["lo_w"] * w))
    if "hi_w" in br:
        hi = max(hi, br["hi_w"] * w)
    lo, hi = lo + br.get("lo_mg", 0.0) * w, hi + br.get("hi_mg", 0.0) * w
    if "r_ref" in br:
        s = min(1.0, (float(meas.get("reach") or br["r_ref"]) / br["r_ref"]) ** 2)
        lo, hi = lo * s, hi * s
    if r.get("kind") == "hold" and r.get("fG"):
        c = hand_lever(jtype, unit, meas.get("reach"))
        need = (r["fG"] * float(meas.get("G") or 0.0) + float(meas.get("against0") or 0.0)) / c
        hi = max(hi, need * BAND_MARGIN**2)
    return lo, hi, unit


def fit_band(j, out, meas):
    """Place one joint's dynamics inside its role's band (role_band). hold / fall roles: the dry friction is moved to the nearest point
    of [lo x BAND_MARGIN, hi / BAND_MARGIN] for the start force (friction + gravity + a written spring at rest, at the hand); a value
    already inside is kept; a fall part's friction stays under half its largest gravity torque (G), so that it does fall back. Screw caps: mu x CAP_SEAT_FORCE_N x the seat radius (the joint's seat_radius, else its reach), then the same. return
    roles: the spring stiffness is scaled so the force at the end of the travel (spring + friction) is inside; a return role
    without a spring gets one at the geometric middle of the band, with zero at its rest end; friction over half of that force
    (it would stop the return) is cut to a fifth of it; damping is at least critical for the new spring. A spring referenced at
    its rest end is preloaded past it by BAND_MARGIN x (friction + the load towards the travel at rest) / k while the force at the
    end of the travel stays in the band (no dead band, no sag at rest). out: dict(damping,
    frictionloss, stiffness?, springref?) in the description's units; returned with the changed values."""
    role, jtype = j.get("role"), j.get("type")
    band = role_band(role, jtype, meas) if jtype in ("hinge", "slide") else None
    if band is None:
        return out
    lo, hi, unit = band
    lo_t, hi_t = lo * BAND_MARGIN, hi / BAND_MARGIN
    if lo_t > hi_t:
        lo_t = hi_t = math.sqrt(lo * hi)
    c = hand_lever(jtype, unit, meas.get("reach"))
    g0 = float(meas.get("against0") or 0.0)
    kind = ROLES[role].get("kind")
    f = float(out.get("frictionloss") or 0.0)
    if role == "cap":
        f = meas.get("mu", 0.3) * CAP_SEAT_FORCE_N * float(j.get("seat_radius") or meas.get("reach") or 0.015)
    if kind in ("hold", "fall"):
        k, rng = float(out.get("stiffness") or 0.0), j.get("range")
        if k and rng:  # an authored spring (a lid's lift spring) loads the part at rest like gravity does
            deg = math.radians(1.0) if jtype == "hinge" else 1.0
            lo_q, hi_q = min(rng) * deg, max(rng) * deg
            q0 = min(max(float(j.get("ref") or 0.0) * deg, lo_q), hi_q)
            sgn = 1.0 if (hi_q - q0) >= (q0 - lo_q) else -1.0
            g0 += sgn * k * (q0 - float(out.get("springref", 0.0)) * deg)
        f = min(max(f, lo_t * c - g0), hi_t * c - g0)
        if kind == "fall" and meas.get(
            "G"
        ):  # a part that falls back must not be held by its friction: under half the largest
            f = min(
                f, 0.5 * float(meas["G"])
            )  # gravity torque on it (mop strands, a carry handle), whatever the start force
        out["frictionloss"] = float(f"{max(f, 0.0):.4g}")
        return out
    rng = j.get("range")
    if not rng:
        return out
    deg = math.radians(1.0) if jtype == "hinge" else 1.0
    lo_q, hi_q = min(rng) * deg, max(rng) * deg
    q0 = min(max(float(j.get("ref") or 0.0) * deg, lo_q), hi_q)
    far = hi_q if (hi_q - q0) >= (q0 - lo_q) else lo_q
    k = float(out.get("stiffness") or 0.0)
    ref = float(out.get("springref", _rest(j))) * deg if k else _rest(j) * deg
    defl = abs(far - ref)
    if defl <= 0:
        return out
    full = (k * defl + f) / c
    target = math.sqrt(lo_t * hi_t) if k <= 0 else min(max(full, lo_t), hi_t)
    if not (k > 0 and abs(target - full) <= 1e-12 * max(full, 1.0)):
        if f > 0.5 * target * c:
            f = 0.2 * target * c
            out["frictionloss"] = float(f"{f:.4g}")
        k = float(f"{max(target * c - f, 0.0) / defl:.4g}")
        Ie = max(float(meas.get("I") or 0.0), I_MIN.get(jtype, 0.0))
        out["stiffness"] = k
        out["springref"] = ref / deg
        out["damping"] = float(f"{max(float(out.get('damping') or 0.0), 2.0 * math.sqrt(k * Ie)):.4g}")
    # preload: a spring referenced at the rest end leaves a dead band of f / k short of the rest (the part stops where the spring
    # torque falls to the friction) and lets the part sag under a load towards the travel. Its reference is moved past the rest end
    # by BAND_MARGIN x (friction + that load at rest) / k, so that at rest it still holds them; kept only while the force at the end
    # of the travel stays in the band (a stapler's press handle stopped 16 % short of its rest and hung 0.7 deg)
    if k > 0 and abs(ref - _rest(j) * deg) <= 1e-9:
        sag = max(-float(meas.get("against0") or 0.0), 0.0)
        pre = BAND_MARGIN * (f + sag) / k
        sgn = 1.0 if far > ref else -1.0
        if pre > 0 and (k * (defl + pre) + f) / c <= hi_t:
            out["springref"] = float(f"{(ref - sgn * pre) / deg:.4g}")
    return out


def tuned_joint(asset, j):
    """The final parameters of one joint written into the MJCF. Values authored in the description (damping / frictionloss / stiffness /
    springref) take precedence; missing ones come from the role rules; either way the role's band then holds (fit_band: a value
    already inside the band is kept, one outside is moved to the band). The armature is always armature_rule (_armature);
    an armature written in the description is not used.
    Returns dict(damping, frictionloss, armature, stiffness?, springref?, role, auto)."""
    role = j["role"]
    authored = ("damping" in j or "frictionloss" in j) and not j.get("auto")
    if j.get("auto") and "damping" in j:  # already computed and stored in the description
        out = {k: j[k] for k in ("damping", "frictionloss", "armature", "stiffness", "springref") if k in j}
        meas = (measure_asset(asset).get(j["name"]) if asset is not None else None) or dict(
            I=j.get("I_eff", 1e-4), G=j.get("G_max", 0.0)
        )
        return _armature(asset, j, dict(fit_band(j, out, meas), role=role, auto=True))
    meas = measure_asset(asset).get(j["name"], dict(I=1e-4, G=0.0, load=0.0))
    calc = joint_dynamics(role, j["type"], meas["I"], meas["G"], meas["load"], j.get("range"))
    arm0 = float(
        f"{max(0.0, I_MIN[j['type']] - meas['I']):.4g}"
    )  # the armature floor alone (armature_rule adds the role's and chain's share in _armature)
    if authored:  # keep the authored values; fill the missing ones from the rules
        if "stiffness" in j and "damping" not in j:
            calc["damping"] = float(f"{2.0 * math.sqrt(j['stiffness'] * max(meas['I'], I_MIN[j['type']])):.4g}")
        out = dict(
            damping=j.get("damping", calc["damping"]),
            frictionloss=j.get("frictionloss", calc["frictionloss"]),
            armature=j.get("armature", arm0),
        )
        if "stiffness" in j:
            out["stiffness"], out["springref"] = j["stiffness"], j.get("springref", 0.0)
        return _armature(asset, j, dict(fit_band(j, out, meas), role=role, auto=False), meas["I"])
    if "stiffness" in j:  # only the spring is authored: damping is set to critical
        calc["stiffness"] = j["stiffness"]
        calc["armature"] = arm0
        calc["damping"] = float(f"{2.0 * math.sqrt(j['stiffness'] * max(meas['I'], I_MIN[j['type']])):.4g}")
    if "stiffness" in calc:
        calc["springref"] = j.get("springref", _rest(j))
    return _armature(asset, j, dict(fit_band(j, calc, meas), role=role, auto=True), meas["I"])


def _armature_floor(asset, j, out, I=None):
    """ "armature" rule switch: the I_MIN floor holds even where the description wrote a smaller armature. Off: out unchanged."""
    from . import table_rules as table_rules

    if not table_rules.on("armature") or j.get("type") not in I_MIN:  # ball joints have no floor (as before)
        return out
    if I is None:
        I = (measure_asset(asset).get(j["name"]) or dict(I=j.get("I_eff", 1e-4)))["I"]
    floor = float(f"{max(0.0, I_MIN[j['type']] - I):.4g}")
    if floor > float(out.get("armature") or 0.0):
        out["armature"] = floor
    return out


def _armature(asset, j, out, I=None):
    """The joint's armature, whatever wrote the rest of its dynamics (rule, description or stored rule values): armature_rule (the
    I_MIN floor, a serial chain of light links, and the role's own armature).
    Armatures written in descriptions are not used. I: the measured effective inertia; measured now when not given (a stored I_eff
    can be stale)."""
    if I is None:  # (no asset: a bare description, as in tests; its stored I_eff)
        I = ((measure_asset(asset).get(j["name"]) if asset is not None else None) or dict(I=j.get("I_eff", 1e-4)))["I"]
    B = asset.meta["bodies"] if asset is not None else {}
    body = next((k for k, b in B.items() if (b.get("joint") or {}).get("name") == j.get("name")), None)
    out["armature"] = armature_rule(j.get("type"), I, j.get("role"), chain_links(B, body) if body else 0)
    return out


def _rest(j):
    """Rest position of a spring-return joint: the end of the range closest to 0 (0 for most buttons; a few assets' ranges do not
    contain 0)."""
    r = j.get("range")
    if not r:
        return 0.0
    lo, hi = min(r), max(r)
    return 0.0 if lo <= 0.0 <= hi else (lo if abs(lo) < abs(hi) else hi)
