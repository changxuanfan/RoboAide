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

# name: dict(zh display name, mu sliding, tors torsional, roll rolling, rho (solid density low, high) kg/m³, soft = soft contact,
#            priority, src = source of the values)
MATERIALS = {
    "rubber":        dict(zh="rubber (feet pads, cane tips)", mu=0.90, tors=0.010, roll=0.0010, rho=(900, 1500), src="rubber-dry hard floor 0.6–1.0"),
    "antislip_pad":  dict(zh="silicone-dot anti-slip backing (pillow underside)", mu=1.10, tors=0.020, roll=0.0030, rho=(900, 1300),
                          src="silicone-dot anti-slip backing on fabric 1.0-1.2"),
    "tile_antislip": dict(zh="anti-slip floor tile (R10/R11)", mu=0.70, tors=0.005, roll=0.0001, rho=(2000, 2500),
                          src="R10/R11 floor tile dry 0.6-0.8"),
    "cover_spring_surface": dict(zh="fabric cover over springs (crib, play mat, glider)", mu=0.65, tors=0.020, roll=0.0030, rho=(20, 400),
                          src="fabric cover over springs 0.5-0.8"),
    "rubber_wheel":  dict(zh="solid rubber/polyurethane wheel", mu=0.80, tors=0.008, roll=0.0010, rho=(900, 1300),
                          src="tyre-hard floor 0.7–0.9; rolling resistance computed separately from the wheel radius"),
    "silicone":      dict(zh="silicone (soft-touch)", mu=0.90, tors=0.010, roll=0.0010, rho=(1050, 1250), src="silicone-smooth hard surface 0.8–1.0"),
    "shoe_sole":     dict(zh="shoe sole (rubber/EVA)", mu=0.70, tors=0.010, roll=0.0010, rho=(150, 1200),
                          src="shoe sole-dry floor 0.5–0.8 (slip-resistance standards require ≥0.5)"),
    "fabric":        dict(zh="fabric (cotton, towel, knit, yarn)", mu=0.50, tors=0.020, roll=0.0030, rho=(80, 700), soft=True, src="cotton-wood 0.4–0.6"),
    "fabric_knit":   dict(zh="knitted beanie (whole soft hat)", mu=0.50, tors=0.020, roll=0.0060, rho=(80, 700), soft=True,
                          src="as fabric; rolling friction Crr about 0.06 x hat radius 0.1 m: a soft hat flattens on contact and does not roll. "
                              "The rigid hollow-shell stand-in rocks like a cradle on its side: with 0.003 a 5 cm drop took 3.5 s to settle and "
                              "drifted 1.1–1.2 mm in 10 s on a soft surface after settling; with 0.006, 2.0 s and 0.2–0.36 mm (used only by beanie)"),
    "leather":       dict(zh="leather/faux leather", mu=0.50, tors=0.010, roll=0.0010, rho=(700, 1100), src="leather-wood/metal 0.4–0.6"),
    "foam":          dict(zh="sponge/foam", mu=0.70, tors=0.020, roll=0.0030, rho=(20, 120), soft=True, src="polyurethane foam-hard surface 0.6–0.8"),
    "wood_finished": dict(zh="wood (finished)", mu=0.35, tors=0.005, roll=0.0002, rho=(400, 900), src="painted wood-wood 0.25–0.5"),
    "wood_finished_hard": dict(zh="wood (finished)", mu=0.35, tors=0.005, roll=0.0002, rho=(400, 900), priority=1,
                               src="painted wood-wood 0.25–0.5; for chair frames that carry soft cushions: priority=1 makes the cushion-frame "
                                   "pair use the frame's hard contact parameters (same reason as bed_deck)"),
    "wood_raw":      dict(zh="wood (unfinished), cork, bamboo", mu=0.45, tors=0.005, roll=0.0002, rho=(200, 800), src="dry wood-wood 0.4–0.6"),
    "laminate":      dict(zh="melamine-faced board (panel furniture)", mu=0.30, tors=0.005, roll=0.0001, rho=(600, 800),
                          src="melamine-plastic/ceramic 0.25–0.35"),
    "laminate_floor": dict(zh="laminate floor", mu=0.35, tors=0.005, roll=0.0001, rho=(800, 1000), src="laminate floor dry 0.3–0.4"),
    "painted_wall":  dict(zh="emulsion-painted wall", mu=0.50, tors=0.005, roll=0.0001, rho=(1200, 2400), src="matt paint is grippier, 0.4–0.6"),
    "cardboard":     dict(zh="cardboard/corrugated board", mu=0.40, tors=0.005, roll=0.0005, rho=(100, 900), src="corrugated board-wood 0.35–0.5"),
    "paper":         dict(zh="paper (newspaper, paper bags, tissue)", mu=0.45, tors=0.005, roll=0.0030, rho=(100, 1000), src="paper-paper 0.4–0.6"),
    "paper_coated":  dict(zh="coated paper (book covers, Tetra Pak, prints)", mu=0.30, tors=0.005, roll=0.0003, rho=(700, 1200),
                          src="laminated/coated paper 0.25–0.35"),
    "plastic_hard":  dict(zh="hard plastic (ABS/PP/PC/PET)", mu=0.30, tors=0.004, roll=0.0001, rho=(900, 1450), src="hard plastic-steel/wood 0.2–0.4"),
    "plastic_soft":  dict(zh="soft plastic (PE, soft PVC film, bags)", mu=0.40, tors=0.006, roll=0.0005, rho=(900, 1400), src="soft PVC/PE film 0.3–0.5"),
    "glide":         dict(zh="low-friction glide (nylon/Teflon pad)", mu=0.15, tors=0.002, roll=0.0001, rho=(1100, 2200), priority=1,
                          src="nylon/Teflon-hard floor 0.05–0.2; priority=1 so the maximum is not taken"),
    "ceramic":       dict(zh="ceramic/enamel (glazed)", mu=0.30, tors=0.003, roll=0.0001, rho=(2000, 2600), src="glaze-wood/melamine 0.2–0.4"),
    "glass":         dict(zh="glass", mu=0.30, tors=0.003, roll=0.0001, rho=(2400, 2600), src="glass-wood 0.2–0.35"),
    "stainless":     dict(zh="stainless/chrome-plated steel", mu=0.25, tors=0.003, roll=0.0001, rho=(7700, 8000),
                          src="steel-steel dry 0.15–0.3, steel-plastic 0.2–0.3"),
    "painted_steel": dict(zh="powder-coated/enamelled steel, tinplate", mu=0.30, tors=0.003, roll=0.0001, rho=(7700, 7900), src="powder coating 0.25–0.35"),
    "bed_deck":      dict(zh="care bed deck (powder-coated steel under a soft mattress)", mu=0.50, tors=0.020, roll=0.0030, rho=(7700, 7900), priority=1,
                          src="same material as painted_steel. priority=1 makes the soft mattress-deck contact use the deck's hard contact parameters: "
                              "the mattress top must be soft (an elbow sinks 1 cm), but the same soft parameters on the mattress underside let it "
                              "sink 8 mm into the deck (measured). MuJoCo docs: the solref, solimp and friction of the higher-priority geom are used. "
                              "Friction is the middle of fabric on powder-coated steel, 0.4–0.6"),
    "aluminium":     dict(zh="aluminium (anodised)", mu=0.30, tors=0.003, roll=0.0001, rho=(2650, 2800), src="aluminium-steel 0.3–0.45, low end for oxide film"),
    "stone":         dict(zh="stone/terrazzo (polished)", mu=0.40, tors=0.005, roll=0.0001, rho=(2300, 2800), src="polished stone dry 0.35–0.5"),
    "fruit_skin":    dict(zh="fruit skin (waxy)", mu=0.40, tors=0.006, roll=0.0015, rho=(700, 1050),
                          src="apple/citrus-hard surface 0.3–0.5; rolling resistance coefficient about 0.04"),
    "eggshell":      dict(zh="eggshell", mu=0.35, tors=0.004, roll=0.0020, rho=(1000, 1100),
                          src="matt calcareous surface 0.3–0.4; rolling resistance for a whole raw egg (internal losses of the sloshing contents "
                              "included), coefficient about 0.06 x radius 32 mm (with 0.0006 an ellipsoid egg pushed at 3 m/s rolled 18 m and "
                              "did not stop within 8 s; only eggs use this material)"),
    "food_dry":      dict(zh="dry baked goods (bread, biscuits)", mu=0.50, tors=0.008, roll=0.0020, rho=(150, 600), src="bread crust-hard surface 0.4–0.6"),
    "wax":           dict(zh="wax", mu=0.25, tors=0.004, roll=0.0002, rho=(850, 950), src="paraffin-hard surface 0.2–0.3"),
    "skin":          dict(zh="skin", mu=0.60, tors=0.010, roll=0.0010, rho=(950, 1100), soft=True, src="dry skin-plastic/metal 0.4–0.8"),
    "mattress":      dict(zh="mattress, cushion, pillow (fabric over foam)", mu=0.50, tors=0.020, roll=0.0030, rho=(20, 400), soft=True,
                          src="cover as fabric 0.4–0.6; contact as foam"),
}
DEFAULT = "plastic_hard"

# Contact stiffness comes in four classes. solref = (time constant, damping ratio), solimp = (impedance low, high, transition
# width ...), solmix = weight when two geoms are mixed.
#   A MuJoCo contact is a spring-damper "in the acceleration sense": the resting penetration r = (1-d)/d · g · (dmax·time constant)²
#   does not depend on the object's mass; hitting at speed v sinks in at most about v x time constant / e. So a smaller time
#   constant is "harder"; the lower bound is two timesteps (4 ms at a 2 ms step).
#   When two geoms touch, solref and solimp are averaged with solmix as weights. Two real elastic bodies act in series and the
#   softer one dominates, so soft materials get a large solmix.
# Hard is the world default (world.PHYSICS solref, 4 ms; the measurements below were taken at 5 ms).
# Measured (0.3 kg cup):
#   hard    rests 0.003 mm deep; a 5 cm drop sinks 0.4 mm at most; falling at 2 m/s onto a 5 mm shelf does not pass through (a 10 ms
#           time constant does)
#   rubber about 0.004 mm, soft about 0.006 mm, cushion about 0.02 mm (from the formula above; all far below anything visible, the
#   stiffness only shows at impact)
CONTACT = {
    "hard":    dict(zh="hard (ceramic, glass, metal, stone, wood, hard plastic, cardboard)", solref="0.004 1.5", solimp="0.99 0.999 0.001 0.5 2", solmix=1),
    "rubber":  dict(zh="rubber, shoe soles, silicone, leather", solref="0.008 1.5", solimp="0.99 0.999 0.001 0.5 2", solmix=3),
    "soft":    dict(zh="rigid shells of fabric items (towels, clothes, hats), soft plastic bags", solref="0.01 1.5", solimp="0.99 0.999 0.002 0.5 2", solmix=5),
    "cushion": dict(zh="foam, mattresses, cushions, pillows", solref="0.02 1.5", solimp="0.99 0.999 0.004 0.5 2", solmix=10),
}
# The four classes differ only in the time constant (impact stiffness); the impedance is 0.99 for all: a low-impedance contact creeps
# fast under tangential force. With 0.9 for the cushion class, a blanket and a throw pillow stacked on the armchair slid 9–14 mm in 3 s.
CONTACT_OF = {"rubber": "rubber", "rubber_wheel": "rubber", "antislip_pad": "rubber", "cover_spring_surface": "soft", "silicone": "rubber", "shoe_sole": "rubber", "leather": "rubber", "skin": "rubber",
              "fabric": "soft", "fabric_knit": "soft", "plastic_soft": "soft", "foam": "cushion", "mattress": "cushion"}       # everything not listed is hard
# Joint limits: with MuJoCo's default 20 ms time constant a 38 kg door swung to its stop at 3 rad/s overshoots 1.2°, a drawer at 1 m/s
# overshoots 4.7 mm; with 5 ms it is 0.3° and 0.5 mm.
# Damping ratio 1.5 (overdamped): with 1.0 a flap of a few grams bounces back 3° off its stop (the window restrictor flap rests at 87°
# instead of 90°) and a door rebounds at 14% of its incoming speed; with 1.5 the flap rests at 90.0° and the door rebound drops to 7%.
# Under the default soft limit that flap actually overshoots the stop by 7° and rests at 97°.
# The impedance of every limit is LIMIT_SOLIMP_LIGHT below (0.99-0.9999).
LIMIT_SOLREF = "0.005 1.5"
FLOOR = "laminate_floor"        # floor and walls are written in s01.py / the room asset; this names the material they should use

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
LIGHT_MASS = 0.035                               # assets (whole, scaled) lighter than this use LIGHT_CONTACT on all their movable bodies
# ... but not crumbs below LIGHT_MIN_MASS: squeezed between a 1.5 kg robot hand and a table, a 0.05-0.1 g body with the stiff
# light contact blew up at the 2 ms step (mass ratio > 10^4; toothpick 2650 rad/s, seed_shell_1 22-87 m/s),
# while 0.2 g pills behave. Those crumbs keep their material contact (they still get the inertia floor).
LIGHT_MIN_MASS = 0.00015
# Damping ratio 1.5 (time constant x ratio 4.5 ms): with ratio 1 a light object squeezed by a robot hand was shot out faster
# than the 2v + 0.1 m/s bound in 12 more squeeze cases (eraser 1.8 m/s at a 0.1 m/s approach, cracker 5.1 m/s at 1.5 m/s);
# 1.5 brings them back under it. Cost: the 4 m/s sugar-packet shot through a 5 mm shelf is no longer caught.
# Time constant 0.004 = 2 x timestep, the project's floor (not the engine's: refsafe only raises a time constant whose product with
# the damping ratio is below one timestep, to timestep / ratio, so 0.003 1.5 or 0.002 1 are used as written; measured with
# MuJoCo 4.0.1, tests/unit/physics/test_contact_table.py). With 0.003 the whole room chattered at rest: pill organiser, glasses case and sweets bounced one gravity step per step, 125 of 506 trees
# never fell asleep and a sweet crept 8-56 mm in 20 s. With 0.004: 43 awake, nothing over 1 mm (baseline 48 and 0). Cost on the
# 107-item drop list: tunnelling 13 -> 14 items, impact over-penetration 73 -> 77.
LIGHT_CONTACT = dict(solref="0.004 1.5", solimp="0.97 0.9999 0.0005 0.5 2", solmix=1000)
LIGHT_RG_MASS = 0.1                              # free root bodies lighter than this get the inertia floor (LIGHT_RG below)
# solmix 1000: when mixed with another geom, almost all parameters come from the light side (the documented mixing rule: weights in
# the ratio of solmix; the higher-priority side wins outright, so priority=1 surfaces such as the bed deck, chair frames and wheels
# are unaffected). Friction coefficients, condim and priority are not changed.
LIMIT_SOLIMP_LIGHT = "0.99 0.9999 0.001 0.5 2"     # all limits (except where the author wrote limit_solimp): impedance 0.95–0.99 -> 0.99–0.9999

# ---------------------------------------------------------------- special contact and limit classes (one place for every value
# outside the four material classes). An asset body names one with "contact_class" (contact) and a joint with
# "limit_class" (its limit); builders and rooms import the dicts instead of writing the numbers. A class carries solref, solimp and
# solmix together (and priority where it has one): a contact that replaces only solref keeps the other side's solmix and mixes to a
# value nobody chose.
PAD_SOLREF = "0.010 1.5"         # priority-0 robot finger pads; the measurements are at roboaide/robots/hands.py (PAD_PRIORITY, PAD_SOLREF)
PINCH_DIRECT = "-15000 -245"     # cloth contacts meant for the pinch set (finger pads): direct form, 0.5-1.9 mm fingertip sink (mixed parameters made fingertips sink)
SPECIAL = {
    # rubber grade with a 10 ms time constant: the priority-0 pads of TIAGo++, RB-Y1 and G1 (Stretch's pads keep priority 1 and the rubber grade)
    "pad":            dict(solref=PAD_SOLREF, solimp=CONTACT["rubber"]["solimp"], solmix=CONTACT["rubber"]["solmix"]),
    # spring-column soft surfaces (roboaide/physics/soft_surface.column_surface): the softness comes from the column springs, the contact
    # itself stays at the hard 5 ms (the columns keep 0.005), priority 1 over the person and the objects on it
    "spring_surface": dict(solref="0.005 1.5", solimp="0.99 0.999 0.001 0.5 2", solmix=1, priority=1),
    # rigid stand-in for a column surface (benchmark/s06/devices/common.slab_geom, opening columns=off): hard contact, priority 1 as the columns
    "support_slab":   dict(solref=CONTACT["hard"]["solref"], solimp=CONTACT["hard"]["solimp"], solmix=1, priority=1),
    # the resident's tissue blocks (roboaide/resident/data/body.yaml "contact" is authoritative; contact_body falls back to this):
    # 4 ms, damping ratio 1 (no rebound), weighted as the rubber grade
    "tissue":         dict(solref="0.004 1.0", solimp="0.99 0.999 0.001 0.5 2", solmix=3),
    # flex cloth of the soft-goods tables (benchmark/<room>/data/soft.json): soft by default; PINCH_DIRECT for the pinch set
    "cloth_flex":     dict(solref="0.02 1", solimp="0.99 0.999 0.001 0.5 2", solmix=1000),
    # spring-latch tips that must not be driven through their strike (mahjong_case_leather; a local fix, the root fix is
    # the latch armature): direct form, so the element-wise minimum with the other side keeps it
    "latch_direct":   dict(solref="-5000 -1000", solimp="0.99 0.999 0.001 0.5 2", solmix=1),
    # proposed for light hinged seats that must not be driven into a dropped object (the rollator seat, which keeps its measured
    # contact_solref "0.002 1" until the S03 stress rounds 173/174/180/182 are re-run with this class)
    "seat_stiff":     dict(solref="0.004 1.0", solimp="0.99 0.999 0.001 0.5 2", solmix=1),
}
# Joint-limit classes (meta joint "limit_class"; an explicit limit_solref / limit_solimp still wins). "limit_thread": the lift slider and
# turn of threaded caps (a tightened cap pulled with 50 N rises 0.16 mm instead of 0.9 mm with the default).
LIMITS = {
    "default":      dict(solreflimit=LIMIT_SOLREF, solimplimit=LIMIT_SOLIMP_LIGHT),
    "limit_thread": dict(solreflimit="0.004 1", solimplimit="0.99 0.9999 0.0001 0.5 2"),
}


def contact_class(name):
    """The parameter dict of a contact class: one of CONTACT, "light" (LIGHT_CONTACT) or SPECIAL. KeyError for an unknown name."""
    if name in CONTACT:
        return CONTACT[name]
    if name == "light":
        return LIGHT_CONTACT
    return SPECIAL[name]


def contact_attr(name):
    """The <geom> attribute string of a contact class: solref, solimp and solmix always together, priority when the class has one."""
    c = contact_class(name)
    s = f' solref="{c["solref"]}" solimp="{c["solimp"]}" solmix="{c["solmix"]:g}"'
    return s + (f' priority="{c["priority"]}"' if c.get("priority") else "")


def limit_attr(j):
    """solreflimit / solimplimit of one meta joint: its own limit_solref / limit_solimp, else its limit_class, else "default"."""
    c = LIMITS[j.get("limit_class") or "default"]
    return j.get("limit_solref") or c["solreflimit"], j.get("limit_solimp") or c["solimplimit"]


def timestep():
    """The room's timestep (roboaide/physics/model.PHYSICS)."""
    from roboaide.physics.model import PHYSICS
    return float(PHYSICS["timestep"])


def refsafe_tc(tc, ratio, dt=None):
    """The time constant the engine actually uses for a standard-form solref (tc, damping ratio) with refsafe on (MuJoCo 4.0.1, measured
    from efc_KBIP: tests/unit/physics/test_contact_table.py): tc as written while tc x ratio >= timestep, otherwise timestep / ratio.
    So 0.002 1 and 0.003 1.25 are used as written, 0.001 1.5 becomes 1.33 ms and 0.003 0.5 becomes 4 ms (within 0.05 %). Normal rows
    only: the friction rows of a contact keep the written time constant (step.friction_b0)."""
    dt = timestep() if dt is None else dt
    return max(float(tc), dt / max(float(ratio), 1e-12))


def mixed(a, b):
    """solref, solimp and solmix-weighted mix of two contact classes (names or dicts with solref / solimp / solmix / priority), as the
    engine mixes two geoms: the higher priority wins outright; at equal priority solref and solimp are averaged with solmix as weights,
    except when either solref is in the direct form (negative), where the element-wise minimum is taken. Returns (solref, solimp) as
    tuples of floats."""
    A, B = (contact_class(x) if isinstance(x, str) else x for x in (a, b))
    pa, pb = int(A.get("priority", 0)), int(B.get("priority", 0))
    sa, sb = [float(x) for x in A["solref"].split()], [float(x) for x in B["solref"].split()]
    ia, ib = [float(x) for x in A["solimp"].split()], [float(x) for x in B["solimp"].split()]
    if pa != pb:
        return (tuple(sa), tuple(ia)) if pa > pb else (tuple(sb), tuple(ib))
    ma, mb = float(A.get("solmix", 1)), float(B.get("solmix", 1))
    w = 0.5 if ma + mb <= 0 else ma / (ma + mb)
    if min(sa + sb) <= 0:
        sr = tuple(min(x, y) for x, y in zip(sa, sb))
    else:
        sr = tuple(w * x + (1 - w) * y for x, y in zip(sa, sb))
    return sr, tuple(w * x + (1 - w) * y for x, y in zip(ia, ib))


def is_light(asset_mass):
    """True when the rules are on and an asset of this total mass (kg, after scene scaling) counts as light."""
    return LIGHT_MIN_MASS <= asset_mass < LIGHT_MASS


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
# 2.1 mm radius of gyration about its long axis, raised to 5 mm its inertia grows 5.6 times, which is not visible.
LIGHT_RG = 0.005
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
    xml = "<mujoco><asset>" + asset.asset_xml + "</asset><worldbody>" + asset.body_xml(fixed=True, prefix="m", _bare=True) + "</worldbody></mujoco>"
    if keep is not None:
        asset.prefix = keep
    m = mujoco.MjModel.from_xml_string(xml)
    out = {}
    for b in range(1, m.nbody):
        out[m.body(b).name[2:]] = (float(m.body_mass[b]), m.body_ipos[b].copy(), m.body_iquat[b].copy(), m.body_inertia[b].copy())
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
    floor = mass * LIGHT_RG ** 2
    if (I >= floor).all():
        return ""
    I = [max(float(x), floor) for x in I]
    return (f'<inertial pos="{pos[0]:.6g} {pos[1]:.6g} {pos[2]:.6g}" quat="{quat[0]:.8g} {quat[1]:.8g} {quat[2]:.8g} {quat[3]:.8g}" '
            f'mass="{mass:.6g}" diaginertia="{I[0]:.6g} {I[1]:.6g} {I[2]:.6g}"/>')
WALL = "painted_wall"


def _mu(material, m):
    """Sliding friction of a material: the table's, or the correction when the "mu" switch is on (roboaide/physics/table_rules.py)."""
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


FLOOR_FRICTION = friction_str(FLOOR)     # "0.35 0.005 0.0001": every room floor, shell floor and stand-in floor
WALL_FRICTION = friction_str(WALL)       # "0.5 0.005 0.0001": walls, including temporary shells


# ---------------------------------------------------------------- rolling resistance of round things
# Dimensionless rolling-resistance coefficient Crr of a round object of this material rolling on a hard household floor or table
# (rolling torque = Crr x radius x N; MuJoCo's rolling friction is that lever arm, Crr x radius, with condim 6). Sources: hard spheres
# and cylinders on hard floors 0.001-0.01 (marble 0.001-0.003, bowling and billiard balls about 0.01, glass and steel lower), hard
# plastic about 0.005-0.01; deformable or soft shells and food much higher (apple about 0.04, cloth/foam balls 0.05-0.1). The floor's
# own value enters as MuJoCo's maximum of the two geoms' rolling friction (rugs and mattresses carry their own, larger lever).
CRR = dict(plastic_hard=0.008, plastic_soft=0.02, ceramic=0.006, glass=0.005, stainless=0.005, painted_steel=0.005, aluminium=0.005,
           stone=0.005, wood_finished=0.01, wood_finished_hard=0.01, wood_raw=0.012, laminate=0.01, rubber=0.015, rubber_wheel=0.015,
           silicone=0.02, shoe_sole=0.03, wax=0.02, fruit_skin=0.04, eggshell=0.03, food_dry=0.05, paper=0.03, paper_coated=0.02,
           cardboard=0.03, leather=0.05, fabric=0.08, fabric_knit=0.1, foam=0.1, cover_spring_surface=0.1, antislip_pad=0.05)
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
    cls = CONTACT_OF.get(material if material in MATERIALS else DEFAULT)
    if light:
        c = LIGHT_CONTACT
        s += f' solref="{c["solref"]}" solimp="{c["solimp"]}" solmix="{c["solmix"]:g}"'
    elif cls:                                        # hard is the global default in world.py and is not written
        c = CONTACT[cls]
        s += f' solref="{c["solref"]}" solimp="{c["solimp"]}" solmix="{c["solmix"]}"'
    if m.get("priority") or wheel:                   # wheels get priority=1 too: torsional and rolling friction are the wheel's own, not the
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
#              limits and friction constraints are stable at the 2 ms step.
ROLES = {
    # 38 kg door: damping about 7, friction about 0.8 N·m; a little over 1 N at the handle moves it
    "door":          dict(zh="room door", tau=1.5, f0=0.30, fI=0.05),
    "cabinet_door":  dict(zh="cabinet door", tau=0.40, f0=0.08, fI=0.05),        # friction of the concealed cup hinge; the door stays where opened
    "drawer":        dict(zh="drawer", tau=0.25, f0=1.0, fI=0.4),                  # runner friction about 1 N + 4% of the weight
    "window":        dict(zh="sliding window", tau=0.40, f0=2.0, fI=0.3),
    # dry friction about 0.5 N + 17% of the curtain weight (plastic runners in an aluminium track, μ 0.15–0.25); about 4 N for a
    # 2 kg blackout curtain
    "curtain":       dict(zh="curtain (runners, hooks on a track)", tau=0.5, f0=0.5, fI=1.7),
    "lid_hold":      dict(zh="damped lid, flap, glasses temple (stays anywhere)", tau=0.08, f0=0.002, fG=1.25),
    "lid_fall":      dict(zh="lid that falls back under gravity", tau=0.15, f0=0.0005, fG=0.05),
    "lift_lid":      dict(zh="lid or stopper lifted vertically", tau=0.05, f0=0.02, fG=0.1),
    # rolling resistance sits in the tyre-floor contact (see geom_attr); the bearing keeps only a small friction
    "wheel":         dict(zh="wheel axle (rolling bearing)", tau=30.0, f0=1e-4, fL=2e-5),
    "caster_swivel": dict(zh="caster swivel axis", tau=0.15, f0=0.001, fL=1e-4),
    "button":        dict(zh="push button (spring return)", zeta=1.0, force=2.5, f0=0.05),       # about 2.5 N fully pressed
    "rocker":        dict(zh="rocker switch", tau=0.02, f0=0.004, fG=1.5),        # bistability needs a behaviour script; this only keeps it on the pressed side
    "knob":          dict(zh="knob, valve", tau=0.05, f0=0.01),
    "cap":           dict(zh="screw cap", tau=0.05, f0=0.03),
    "lever":         dict(zh="lever, toggle", tau=0.05, f0=0.02),
    "lever_spring":  dict(zh="spring-return lever", zeta=1.0, torque=0.45, f0=0.01),     # about 0.45 N·m at full travel
    "pedal":         dict(zh="pedal (spring return)", zeta=1.0, torque=0.45, f0=0.01),
    "latch":         dict(zh="latch bolt (spring return)", zeta=1.0, force=4.0, f0=0.05),
    "pull_cord":     dict(zh="pull-cord switch (spring return)", zeta=1.0, force=6.0, f0=0.05),      # emergency call cord (bathroom, bed), 5–10 N pull
    "linkage":       dict(zh="driven pivot in a linkage (door closer arm)", tau=0.5, f0=0.0),
    "fold":          dict(zh="folding hinge (held by a latch)", tau=0.2, f0=0.2),
    "telescopic":    dict(zh="telescopic leg (held by a pin)", tau=0.05, f0=3.0),
    "actuated":      dict(zh="electric actuator/gas spring", tau=0.1, f0=0.5, f0_slide=5.0),
    "generic":       dict(zh="other", tau=0.1, f0=0.01, fG=0.2),
}
I_MIN = dict(hinge=2e-6, slide=0.02)
# Joint springs are explicit in the step (the discrete integrator makes damping implicit, not stiffness): a spring of stiffness k on an
# effective inertia I is stable only while omega·dt = sqrt(k / I)·dt stays well under 2, and the project keeps it at or below 1
# (the mahjong latch tips at k 15000 chattered and kept the room awake until armature brought
# them to 0.54). SPRING_OMEGA_DT is that bound; spring_armature gives the armature that reaches it.
SPRING_OMEGA_DT = 1.0


def spring_armature(k, I, dt=None):
    """The smallest armature that brings a joint spring k (N·m/rad or N/m) on effective inertia I (kg·m² or kg, without armature) to
    omega·dt <= SPRING_OMEGA_DT; 0 when it is already there. Rounded up at 4 significant digits."""
    dt = timestep() if dt is None else dt
    need = float(k) * (dt / SPRING_OMEGA_DT) ** 2 - float(I)
    if need <= 0:
        return 0.0
    e = math.floor(math.log10(need)) - 3
    return math.ceil(need / 10 ** e) * 10 ** e


# Role labels used by descriptions that are not role names of their own: each is read as the role it behaves as. Every joint that carries
# one of these today has its damping and dry friction written in its description (only the armature floor and the spring guard come
# from the rules), so the mapping changes no built value; it decides what a regenerated joint gets instead of "generic".
ROLE_ALIASES = {
    "hinge": "cabinet_door", "hinge_lid": "lid_hold", "lid": "lid_hold", "lid_spring": "lever_spring", "spring": "lever_spring",
    "slide": "drawer", "sliding_leaf": "window", "handle": "lid_fall", "strap": "lid_fall", "indicator": "generic", "valve_lever": "lever",
    "free_part": "generic", "zip_lip": "generic", "zip_press": "button", "zip_slider": "generic", "zip_yaw": "generic",
}
# Dry friction is a soft constraint in MuJoCo: the default impedance 0.9 means friction cancels only 90% of the applied force and the
# remaining 10% lets the joint creep (pedals and brake levers drift a few degrees per second under gravity).
# Raising the impedance to the 0.9999 cap cuts the creep speed to a thousandth.
SOLIMP_FRICTION = "0.9999 0.9999 0.001"

def joint_dynamics(role, jtype, I, G=0.0, load=0.0, rng=None):
    """Compute one joint's parameters from its role. I: effective inertia at the joint (other joints locked); G: largest gravity
    load over the range; load: weight carried by the wheel (N); rng: range (degrees or metres).
    Returns dict(damping, frictionloss, armature[, stiffness, springref])."""
    r = ROLES.get(ROLE_ALIASES.get(role, role)) or ROLES["generic"]
    from . import table_rules as table_rules
    if table_rules.on("roles"):                          # role rules sized to real hand forces (off by default)
        r = dict(r, **table_rules.ROLES.get(ROLE_ALIASES.get(role, role), {}))
    arm = max(0.0, I_MIN[jtype] - I)
    Ie = I + arm
    out = {}
    if "zeta" in r:                                # has a return spring
        span = abs(rng[1] - rng[0]) if rng else (0.003 if jtype == "slide" else 20.0)
        if jtype == "hinge":
            span = math.radians(span)
        k = (r.get("force", 2.5) if jtype == "slide" else r.get("torque", 0.3)) / max(span, 1e-6)
        arm = max(arm, spring_armature(k, I))      # explicit spring stable at the step (see spring_armature)
        Ie = I + arm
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
    the range and the weight carried by each wheel. asset is a usd_import.Asset. Returns {joint name: dict(I, G, load, type, range)}.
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
        xml = ("<mujoco><asset>" + asset.asset_xml + "</asset><worldbody>" + asset.body_xml(fixed=True, prefix="m", _bare=True) + "</worldbody></mujoco>")
        if keep is not None:
            asset.prefix = keep
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        M = np.zeros((m.nv, m.nv))
        for v in range(m.nv):                      # build the mass matrix column by column (works with every MuJoCo version)
            e, col = np.zeros(m.nv), np.zeros(m.nv)
            e[v] = 1.0
            mujoco.mj_mulM(m, d, col, e)
            M[:, v] = col
        total = float(sum(m.body_mass))
        nwheel = max(1, sum(1 for b in B.values() if b.get("joint") and b["joint"]["role"] == "wheel"))
        for j in range(m.njnt):
            name = m.joint(j).name[2:]
            v, a = m.jnt_dofadr[j], m.jnt_qposadr[j]
            jt = "hinge" if m.jnt_type[j] == 3 else "slide"
            lo, hi = (m.jnt_range[j] if m.jnt_limited[j] else (0.0, 2 * np.pi if jt == "hinge" else 0.0))
            G = 0.0
            for q in np.linspace(lo, hi, 13):
                d.qpos[:] = m.qpos0
                d.qpos[a] = q
                mujoco.mj_forward(m, d)
                G = max(G, abs(float(d.qfrc_bias[v])))
            out[name] = dict(I=float(M[v, v]), G=G, load=total * 9.81 / nwheel, type=jt)
    _DYN_CACHE[key] = out
    return out


def tuned_joint(asset, j):
    """The final parameters of one joint written into the MJCF. Values authored in the description (damping / frictionloss / stiffness /
    armature / springref) take precedence; missing ones come from the role rules.
    Returns dict(damping, frictionloss, armature, stiffness?, springref?, role, auto)."""
    role = j["role"]
    authored = ("damping" in j or "frictionloss" in j) and not j.get("auto")
    if j.get("auto") and "damping" in j:          # already computed and stored in the description
        out = {k: j[k] for k in ("damping", "frictionloss", "armature", "stiffness", "springref") if k in j}
        from . import table_rules as table_rules
        rk = ROLE_ALIASES.get(role, role)
        if table_rules.on("roles") and rk in table_rules.ROLES and "stiffness" not in out and j.get("I_eff") is not None:
            # the stored values were computed with the old role rule: with the "roles" switch on they are computed again from the
            # stored effective inertia and gravity load (otherwise the switch would never reach a published asset's joints)
            calc = joint_dynamics(role, j["type"], float(j["I_eff"]), float(j.get("G_max") or 0.0), 0.0, j.get("range"))
            out["damping"], out["frictionloss"] = calc["damping"], calc["frictionloss"]
        return _spring_guard(asset, j, dict(out, role=role, auto=True))
    meas = measure_asset(asset).get(j["name"], dict(I=1e-4, G=0.0, load=0.0))
    calc = joint_dynamics(role, j["type"], meas["I"], meas["G"], meas["load"], j.get("range"))
    arm0 = float(f"{max(0.0, I_MIN[j['type']] - meas['I']):.4g}")     # the armature floor alone (calc's also holds the guard of the rule's own spring)
    if authored:                                    # keep the authored values; fill the missing ones from the rules
        if "stiffness" in j and "damping" not in j:
            calc["damping"] = float(f"{2.0 * math.sqrt(j['stiffness'] * max(meas['I'], I_MIN[j['type']])):.4g}")
        out = dict(damping=j.get("damping", calc["damping"]), frictionloss=j.get("frictionloss", calc["frictionloss"]),
                   armature=j.get("armature", arm0))
        if "stiffness" in j:
            out["stiffness"], out["springref"] = j["stiffness"], j.get("springref", 0.0)
        return _spring_guard(asset, j, dict(out, role=role, auto=False), meas["I"])
    if "stiffness" in j:                            # only the spring is authored: damping is set to critical
        calc["stiffness"] = j["stiffness"]
        calc["armature"] = arm0
        calc["damping"] = float(f"{2.0 * math.sqrt(j['stiffness'] * max(meas['I'], I_MIN[j['type']])):.4g}")
    if "stiffness" in calc:
        calc["springref"] = j.get("springref", _rest(j))
    return _spring_guard(asset, j, dict(calc, role=role, auto=True), meas["I"])


def _armature_floor(asset, j, out, I=None):
    """"armature" rule switch: the I_MIN floor holds even where the description wrote a smaller armature. Off: out unchanged."""
    from . import table_rules as table_rules
    if not table_rules.on("armature") or j.get("type") not in I_MIN:      # ball joints have no floor (as before)
        return out
    if I is None:
        I = (measure_asset(asset).get(j["name"]) or dict(I=j.get("I_eff", 1e-4)))["I"]
    floor = float(f"{max(0.0, I_MIN[j['type']] - I):.4g}")
    if floor > float(out.get("armature") or 0.0):
        out["armature"] = floor
    return out


def _spring_guard(asset, j, out, I=None):
    """Raise the armature of a joint with a spring to spring_armature (omega·dt <= SPRING_OMEGA_DT), whatever wrote the spring (rule,
    description or stored rule values). I: the measured effective inertia; measured now when not given (a stored I_eff can be stale)."""
    out = _armature_floor(asset, j, out, I)
    k = out.get("stiffness")
    if not k:
        return out
    if I is None:
        I = (measure_asset(asset).get(j["name"]) or dict(I=j.get("I_eff", 1e-4)))["I"]
    need = spring_armature(k, I)
    if need > float(out.get("armature") or 0.0):
        out["armature"] = need
    return out


def _rest(j):
    """Rest position of a spring-return joint: the end of the range closest to 0 (0 for most buttons; a few assets' ranges do not
    contain 0)."""
    r = j.get("range")
    if not r:
        return 0.0
    lo, hi = min(r), max(r)
    return 0.0 if lo <= 0.0 <= hi else (lo if abs(lo) < abs(hi) else hi)
