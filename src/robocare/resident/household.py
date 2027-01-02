"""Household members: up to two more people in an opening besides the room's main resident.

Each member is a passive, fully physical body built exactly the S01 way (src/robocare/resident/body_model.py, contact_body.py, body.py):
an Anny body with single-axis joints, tissue contact shapes fitted to the skin with the S01 method, muscle tone and joint limits from
body.yaml, scaled to the member's size. Members do not act; the framework reads their state and the contact forces on them.

    make_member(role, prefix, outfit=None, **shape)   -> Human with its published contact shapes installed (before building the model)
    member_body(model, data, human, posture)         -> robocare.resident.body.Body for one member (mass, tone, segment split by age)
    member_stepper(model, data, members)             -> one callable stepping every member's Body after each physics step

Roles (body shape: Anny phenotype; age in years mapped with Anny's own morphological age table, data/shape_calibration):
    mother          woman, 45 y, 1.60 m, 56 kg       the mother (home cast: nursery S06 with the baby; kids' room S05 when a task needs her)
    child           boy, 8 y, 1.28 m, 25.5 kg
    baby            girl, 8 months, 0.687 m, 8.0 kg
Sources of the targets: WHO Child Growth Standards (length/height-for-age, weight-for-age and head circumference-for-age medians:
girls 8 months 68.7 cm, 7.9 kg, 43.0 cm; WHO 2007 reference boys 8 years 127.3 cm, 25.4 kg); adults: Report on Chinese residents'
chronic diseases and nutrition 2020 (mean height of adults 18-44: men 169.7 cm, women 158.0 cm), rounded to a plausible individual.
The measured values of the built bodies are in ROSTER.
"""

import copy
import json
import os

import mujoco
import numpy as np

from robocare import paths

# ---------------------------------------------------------------------------------------------------------------------------------
# Anny age: years -> Anny's age parameter, by Anny's own morphological age table (anny/data/shape_calibration, anchors
# years 0, 1, 4, 11, 16, 18, 64, 110 = age 0, 0.05, 0.215, 0.415, 0.67, 0.77, 0.83, 1.0; the S01 resident's age 0.9 reads 82.9 years).
AGE_YEARS = (0.0, 1.0, 4.0, 11.0, 16.0, 18.0, 64.0, 110.0)
AGE_ANNY = (0.0, 0.05, 0.215, 0.415, 0.67, 0.77, 0.83, 1.0)


def anny_age(years):
    return float(np.interp(years, AGE_YEARS, AGE_ANNY))


# Infant shape. Anny's infant at 8 months (age 0.033) has a head circumference of 38.8 cm (WHO girls 8 months: median 43.0, 3rd
# percentile 40.5) and a skinned volume of 6.1 L at 0.69 m (WHO median weight 7.9 kg at a body density of about 1.0): the head is
# too small and the trunk and limbs too thin for a healthy 8-month-old. The morph scales the head about the neck joint and fills
# out the trunk and limbs radially about their bone axes (baby fat), blended by the skin weights so the seams stay smooth.
# BABY_HEAD_SCALE was set so the morphed head measures about 42.8 cm. BABY_FAT (0.85 x the first calibration, which had assumed a body
# density of 1.0) gives a closed-skin volume of 7.66 L at the length 68.7 cm: 8.0 kg at an infant's body density of 1.042 g/ml (Siri
# with about 25% body fat at 6-9 months, Fomon et al. 1982 Am J Clin Nutr 35:1169); WHO weight-for-length median, girls 68.5-69 cm:
# 7.9-8.0 kg.
BABY_HEAD_SCALE = 1.125
BABY_FAT = {
    k: round(0.85 * v, 4)
    for k, v in {
        "upperleg01": 0.276,
        "lowerleg01": 0.239,
        "foot": 0.092,
        "upperarm01": 0.258,
        "lowerarm01": 0.202,
        "wrist": 0.092,
        "root": 0.147,
        "spine05": 0.166,
        "spine03": 0.184,
        "spine01": 0.129,
        "neck01": 0.166,
        "clavicle": 0.092,
        "shoulder01": 0.129,
    }.items()
}


def baby_morph(h, Vf, Wf, head_scale=None, fat=None):
    """Human(morph=...) hook: (vertices, bone heads, bone tails) of the baby. Head: uniform scale about the head bone's head (the
    upper neck joint), weighted by the head's skin weight (the head and every bone collapsed into it: eyes, jaw, face); the bones
    under the head move with it. Fat: every vertex moves away from the axis of each bone it is weighted to (bone head -> kept child
    head) by fat x its radial distance, x the skin weight. Joint centres of the trunk and limbs do not move."""
    head_scale = BABY_HEAD_SCALE if head_scale is None else head_scale
    fat = BABY_FAT if fat is None else fat
    labels = h.labels
    V = np.array(Vf, float)
    heads, tails = np.array(h.heads, float), np.array(h.tails, float)
    hi = labels.index("head")
    p0 = heads[hi].copy()
    V += (head_scale - 1.0) * Wf[:, hi : hi + 1] * (Vf - p0)
    for i in range(len(labels)):
        if h.to_kept[i] == hi:
            if i != hi:
                heads[i] = p0 + head_scale * (heads[i] - p0)
            tails[i] = p0 + head_scale * (tails[i] - p0)
    kept_children = {}
    for i in h.kept:
        if h.parent[i] >= 0:
            kept_children.setdefault(h.parent[i], []).append(i)
    D = np.zeros_like(V)
    for i in h.kept:
        n = labels[i]
        base = n[:-2] if n[-2:] in (".L", ".R") else n
        f = fat.get(base)
        if not f:
            continue
        a = h.heads[i]
        ch = [c for c in kept_children.get(i, []) if not labels[c].startswith(("clavicle", "breast"))]
        if base.startswith("spine") or base in ("root", "neck01"):
            ch = [c for c in ch if labels[c].startswith(("spine", "neck", "head"))]
        b = np.mean([h.heads[c] for c in ch], 0) if ch else h.tails[i]
        u = (b - a) / max(np.linalg.norm(b - a), 1e-9)
        r = (Vf - a) - np.outer((Vf - a) @ u, u)
        D += f * Wf[:, i : i + 1] * r
    return V + D, heads, tails


# ---------------------------------------------------------------------------------------------------------------------------------
# Segment mass fractions. Adults: de Leva 1996 Table 4 (male and female columns, cut at joint centres, the same source as body.yaml,
# here without body.yaml's correction for men over 75): head-neck, upper / middle / lower trunk, upper arm, forearm, hand, thigh,
# shank, foot. Children and infants differ from adults mainly in the head (an 8-month-old's head is about 17% of body mass, an
# 8-year-old's about 10%: Schneider & Zernicke 1992 J Biomech 25:145 for infant limbs; Jensen 1989 J Biomech 22:529 for 4-20 years);
# for them (VOLUME) the head-neck share is the volume share of their own head and neck collision shapes (uniform density) and the
# other segments keep de Leva's proportions among themselves (member_cfg; h.segment_fractions records the result).
# Each column sums to 1.000 with the limb segments counted twice.
DE_LEVA = {
    "m": dict(
        head_neck=0.0694,
        upper_trunk=0.1596,
        middle_trunk=0.1633,
        lower_trunk=0.1117,
        upper_arm=0.0271,
        forearm=0.0162,
        hand=0.0061,
        thigh=0.1416,
        shank=0.0433,
        foot=0.0137,
    ),
    "f": dict(
        head_neck=0.0668,
        upper_trunk=0.1545,
        middle_trunk=0.1465,
        lower_trunk=0.1247,
        upper_arm=0.0255,
        forearm=0.0138,
        hand=0.0056,
        thigh=0.1478,
        shank=0.0481,
        foot=0.0129,
    ),
}
VOLUME = "volume"

# Role table. shape: Anny phenotype; years: for the record; mass_kg: the body's mass (Body); segments: DE_LEVA key or VOLUME;
# height_m, mass_kg: targets (the built body's measured stature is in ROSTER).
# The phenotype is chosen so the closed skin's volume x the body density is mass_kg (within 3%) at the target stature (1 cm), and the
# BMI is the age's (densities by Siri's equation from typical body fat: woman 45 y ~30% -> 1.031, boy 8 y ~18% -> 1.05, infant
# 1.042). Anny's weight parameter is not a BMI scale: for this Asian woman of 1.60 m it spans 41-54 L (BMI 16.6-21.7) and her
# weight=1.0 is 53.9 L = 55.6 kg, BMI 21.9 (target 21-23); for the boy of 1.27 m, muscle 0.35 and weight 0 give 24.4 L = 25.6 kg,
# BMI 15.7 = the WHO 2007 BMI-for-age median of 8-year-old boys (muscle 0.5 / weight 0.06 had 26.3 L = 27.6 kg, BMI 17.0).
MOTHER_SHAPE_TARGETS = {
    "head/head-oval": 0.12,
    "cheek/l-cheek-volume-incr": 0.25,
    "cheek/r-cheek-volume-incr": 0.25,
    "eyes/l-eye-scale-incr": 0.25,
    "eyes/r-eye-scale-incr": 0.25,
    "eyes/l-eye-eyefold-down": 0.16,
    "eyes/r-eye-eyefold-down": 0.16,
    "eyebrows/eyebrows-trans-backward": 0.4,
    "chin/chin-width-decr": 0.33,
    "nose/nose-hump-decr": 0.3,
    "nose/nose-greek-decr": 0.3,
    "chin/chin-height-decr": 0.18,
    "mother_cranium.npz": 1.0,
    "hand_proportions_mother.npz": 1.0,
}
CHILD_SHAPE_TARGETS = {
    "head/head-back-scale-depth-decr": 0.32,
    "head/head-age-decr": 0.4,
    "eyes/l-eye-scale-incr": 0.26,
    "eyes/r-eye-scale-incr": 0.26,
    "eyes/l-eye-height2-incr": 0.02,
    "eyes/r-eye-height2-incr": 0.02,
    "forehead/forehead-trans-forward": 0.35,
    "nose/nose-scale-vert-decr": 0.34,
    "nose/nose-greek-decr": 0.6,
    "nose/nose-hump-decr": 0.5,
    "nose/nose-trans-backward": 0.3,
    "cheek/l-cheek-volume-incr": 0.5,
    "cheek/r-cheek-volume-incr": 0.5,
    "chin/chin-width-decr": 0.25,
    "chin/chin-bones-decr": 0.5,
    "eyebrows/eyebrows-trans-backward": 0.4,
    "head/head-round": 0.15,
    "mouth/mouth-trans-backward": 0.41,
    "mouth/mouth-upperlip-volume-decr": 0.27,
    "mouth/mouth-lowerlip-volume-decr": 0.15,
    "chin/chin-height-decr": 0.28,
    "child_cranium.npz": 1.0,
    "hand_proportions_child.npz": 1.0,
}
BABY_SHAPE_TARGETS = {
    "head/head-age-decr": 0.4,
    "eyes/l-eye-scale-incr": 0.25,
    "eyes/r-eye-scale-incr": 0.25,
    "nose/nose-scale-vert-decr": 0.4,
    "nose/nose-greek-decr": 0.5,
    "chin/chin-prominent-decr": 0.3,
    "forehead/forehead-trans-forward": 0.5,
    "baby_cranium.npz": 1.0,
    "hand_proportions_baby.npz": 1.0,
}
ROLES = {
    "mother": dict(
        shape_targets=MOTHER_SHAPE_TARGETS,
        years=45,
        sex="f",
        shape=dict(age=anny_age(45), gender=1.0, muscle=0.5, weight=1.0, height=0.436),
        mass_kg=56.0,
        segments="f",
    ),
    "child": dict(
        shape_targets=CHILD_SHAPE_TARGETS,
        years=8,
        sex="m",
        shape=dict(age=anny_age(8), gender=0.0, muscle=0.35, weight=0.0, height=0.352),
        mass_kg=25.5,
        segments=VOLUME,
    ),
    "baby": dict(
        shape_targets=BABY_SHAPE_TARGETS,
        years=0.667,
        sex="f",
        shape=dict(age=anny_age(0.667), gender=1.0, muscle=0.5, weight=1.0, height=0.387),
        mass_kg=8.0,
        segments=VOLUME,
        morph="baby",
    ),
}
MORPHS = {"baby": baby_morph}

# Each member's own range of motion. joints.yaml holds the S01 resident's older-man ranges and is never changed; a member's override
# (Human.rom_override {base bone: {axis: [lo, hi] deg}} / tendon_override {item name: {field: value}}, read by joints.bone_defs /
# extra_xml) is derived here from a short clinical table per role by three physics rules:
#   1. joint boxes: the clinical limits (CLINICAL[role]["box"], deg from the rest-pose zero of each axis);
#   2. end-of-range springs and tendon limits follow a widened box: every end-range tendon of joints.yaml whose edge depends
#      on a widened axis moves outward with it (edge += sum of coef * widening), so a spring starts as far from the new end as it
#      started from the old one (as the S01 springs were fitted); a narrowed box leaves its springs alone (the hard limit holds);
#   3. the shoulder: the clinical flexion / abduction / extension targets are humerus directions in the trunk frame; their
#      glenohumeral (elev, plane) solutions with the girdle coupled (SHOULDER_GH: Nelder-Mead inverse of joint_axes.girdle_follow
#      on the built members, the same within 0.3 deg for all three bodies) are added to the joints.yaml polygon by moving each
#      polygon edge just far enough out to hold them; the passive edges keep their joints.yaml distance inside; the humeral
#      rotation limits are the clinical internal / external rotation.
# Hip external rotation narrows with flexion to 80% at 90 deg as in joints.yaml (hip_er), from each member's own external rotation.
# Sources (approximate healthy values; [inf] = no direct measurement for that age, the conservative end is used):
#   mother (45): Soucie et al. 2011, Haemophilia 17:500 (women 20-44 and 45-69, passive); AAOS 1965 norms; Gill et al. 2020,
#     shoulder flexion 165 / abduction 160 (between active and passive); hip flexion 132, extension 18, rotation IR 40 / ER 45,
#     abduction 45 / adduction 30; ankle plantarflexion 60; wrist flexion 80 / extension 70; elbow as joints.yaml (148, within 2 of 150);
#     neck lateral flexion 42 (AAOS 45, Youdas et al. 1992); knee 145 (kneeling back on the heels).
#   child (8): Soucie 2011 (boys 2-8), Boone & Azen 1979, Sutherland 1988, Lynch-Caris 2008 (neck, 8-10 y); shoulder flexion 175 /
#     abduction 170 / extension 60 / IR 70 / ER 90 [inf, at or above adult norms, Barnes 2001]; hip extension 20 (conservative
#     active), rotation IR 55 / ER 45 (Sutherland, 7 y), flexion 130, abduction 48 / adduction 25; knee 145; ankle dorsiflexion 18;
#     wrist 80 / 75 [inf]; neck rotation 70, flexion 59, extension 80, lateral flexion 45 [inf, the 4-6 y values]; subtalar
#     inversion 30 [inf].
#   baby (8 months): hip: no hyperextension (an infant keeps a 5-10 deg flexion contracture at 6-9 months, Coon 1975, Phelps 1985;
#     the model's rest hip sits at 2.4 deg, so the bound is the neutral 0), flexion 140 [inf], abduction 60 extended and up to
#     78 flexed 90 (frog posture; hip_abd_flexed: abd - 0.2 flex <= 60) [inf], rotation ER 65 / IR 50 (Sutherland 1988, 1 y;
#     ER > IR, Coon 1975); knee 0 to 150 (Reade 1984: no hyperextension at 8-10 months; flexion [inf]); ankle dorsiflexion 30
#     (Harris 1990, Sutherland 1988), plantarflexion kept at joints.yaml's 58 (no infant value: an [inf] limit never narrows); neck rotation 100, lateral flexion 65 (Ohman 2008, passive);
#     shoulder as the child's [inf]; elbow 0 to 150 (Harris 1990); wrist 80 / 80 [inf]; forearm 85 / 90 [inf]; subtalar 30 [inf].
#   The inherited subtalar arc for the mother is an isolated joint limit, not a whole-foot inversion measurement.
#   The child and baby inherit trunk, wrist deviation and finger limits from joints.yaml [inf].
#   Neck and head share each neck total as joints.yaml does (rotation 0.35 / 0.65, flexion 0.72 / 0.28, lateral 0.82 / 0.18).
CLINICAL = {
    "mother": dict(
        box={
            "upperleg01": {"flex": [-18.0, 132.0], "abd": [-30.0, 45.0], "rot": [-45.0, 40.0]},
            "lowerleg01": {"flex": [-2.0, 145.0]},
            "foot": {"tc": [-60.0, 14.0]},
            "wrist": {"flex": [-70.0, 80.0]},
            "lowerarm01": {"pron": [-82.0, 90.0]},
        },
        neck=dict(lat=42.0),
        shoulder=dict(flex=165, abd=160, ext=60, ir=70, er=85),
    ),
    "child": dict(
        box={
            "upperleg01": {"flex": [-20.0, 130.0], "abd": [-25.0, 48.0], "rot": [-45.0, 55.0]},
            "lowerleg01": {"flex": [-2.0, 145.0]},
            "foot": {"tc": [-58.0, 18.0], "st": [-20.0, 30.0]},
            "wrist": {"flex": [-75.0, 80.0]},
        },
        neck=dict(twist=70.0, flex=59.0, ext=80.0, lat=45.0),
        shoulder=dict(flex=175, abd=170, ext=60, ir=70, er=90),
        rot_spring_deg=25.0,
    ),
    "baby": dict(
        box={
            "upperleg01": {"flex": [0.0, 140.0], "abd": [-20.0, 78.0], "rot": [-65.0, 50.0]},
            "lowerleg01": {"flex": [0.0, 150.0]},
            "foot": {"tc": [-58.0, 30.0], "st": [-20.0, 30.0]},
            "wrist": {"flex": [-80.0, 80.0]},
            "lowerarm01": {"flex": [0.0, 150.0], "pron": [-85.0, 90.0]},
        },
        neck=dict(twist=100.0, lat=65.0),
        shoulder=dict(flex=175, abd=170, ext=60, ir=70, er=90),
        rot_spring_deg=25.0,
        abd_flexed=(60.0, 0.2),
    ),
}
# glenohumeral (elev, plane) deg that point the humerus at a clinical shoulder angle (girdle coupled; see rule 3)
SHOULDER_GH = {
    ("flex", 175): (117.1, 24.0),
    ("flex", 165): (109.1, 26.9),
    ("abd", 170): (119.2, 13.3),
    ("abd", 160): (116.3, 4.6),
    ("ext", 60): (-31.5, -38.5),
}


def _neck_box(spec, neck):
    """{bone: {axis: [lo, hi]}} for the neck totals (twist / lat: each side; flex: forward, ext: backward), each segment keeping
    its joints.yaml share of the total."""
    out = {}
    for ax, tot in (
        ("twist", neck.get("twist")),
        ("lat", neck.get("lat")),
        ("flex", neck.get("flex")),
        ("ext", neck.get("ext")),
    ):
        if tot is None:
            continue
        a = "flex" if ax == "ext" else ax
        segs = {b: next(x for x in spec["bones"][b]["axes"] if x["name"] == a)["range_deg"] for b in ("neck01", "head")}
        k = 0 if ax == "ext" else 1  # ext: the lower bounds; flex / twist / lat: the upper
        old = sum(abs(r[k]) for r in segs.values())
        for b, r in segs.items():
            cur = out.setdefault(b, {}).get(a, list(map(float, r)))
            v = abs(r[k]) * tot / old
            cur[k] = -v if k == 0 else v
            if ax in ("twist", "lat"):
                cur[0] = -v
            out[b][a] = [round(cur[0], 2), round(cur[1], 2)]
    return out


def member_rom(role):
    """(rom_override, tendon_override) of a household role from CLINICAL by the rules above; ({}, {}) for a role without one."""
    from . import joints as JJ

    c = CLINICAL.get(role)
    if c is None:
        return {}, {}
    spec = JJ.load_spec()
    box = copy.deepcopy(c["box"])
    for b, axes in _neck_box(spec, c.get("neck", {})).items():
        box.setdefault(b, {}).update(axes)
    ten = {}
    sh = c.get("shoulder")
    if sh:  # rule 3: the glenohumeral polygon
        pts = [SHOULDER_GH[(k, sh[k])] for k in ("flex", "abd", "ext")]
        lim = {it["name"]: it for it in spec["tendon_limits"]}
        pas = {it["name"]: it for it in spec["passive"]}
        for i in range(1, 8):
            e = lim[f"upperarm01{{side}}_e{i}"]
            ce, cp = (e["joints"][f"upperarm01{{side}}_{a}"] for a in ("elev", "plane"))
            hi = max(e["range_deg"][1], max(ce * p[0] + cp * p[1] for p in pts) + 0.5)
            ten[e["name"]] = {"range_deg": [e["range_deg"][0], round(hi, 2)]}
            pe = pas[f"upperarm01{{side}}_pe{i}"]
            ten[pe["name"]] = {
                "springlength_deg": [
                    pe["springlength_deg"][0],
                    round(hi - (e["range_deg"][1] - pe["springlength_deg"][1]), 2),
                ]
            }
        for lname, pname, k, v in (("rotIR", "protIR", 1, sh["ir"]), ("rotER", "protER", 0, -sh["er"])):
            e, pe = lim[f"upperarm01{{side}}_{lname}"], pas[f"upperarm01{{side}}_{pname}"]
            r = list(e["range_deg"])
            s = list(pe["springlength_deg"])
            s[k] = round(v + (s[k] - r[k]), 2)
            r[k] = float(v)
            ten[e["name"]], ten[pe["name"]] = {"range_deg": r}, {"springlength_deg": s}
        ua = {x["name"]: x["range_deg"] for x in spec["bones"]["upperarm01"]["axes"]}
        el = [p[0] for p in pts]
        pl = [p[1] for p in pts]
        er_gap = (
            lim["upperarm01{side}_rotER"]["range_deg"][0] - ua["rot"][0]
        )  # the box reaches this far beyond the limits
        ir_gap = ua["rot"][1] - lim["upperarm01{side}_rotIR"]["range_deg"][1]
        box["upperarm01"] = {
            "elev": [min(ua["elev"][0], min(el) - 2), max(ua["elev"][1], max(el) + 2)],
            "plane": [min(ua["plane"][0], min(pl) - 2), max(ua["plane"][1], max(pl) + 2)],
            "rot": [min(ua["rot"][0], -sh["er"] - er_gap), max(ua["rot"][1], sh["ir"] + ir_gap)],
        }
    hip = box.get("upperleg01", {})
    if "rot" in hip:  # hip_er: 80% of the member's external rotation at 90 deg flexion
        er = -hip["rot"][0]
        ten["hip_er{side}"] = {
            "joints": {"upperleg01{side}_rot": 1, "upperleg01{side}_flex": round(-0.2 * er / 90, 6)},
            "range_deg": [-er, 3000],
        }
    if c.get("rot_spring_deg"):  # looser rotation: the passive rotation resistance starts later
        for n in ("hip_rot_er{side}", "hip_rot_ir{side}"):
            ten[n] = {"springlength_deg": [-3000, c["rot_spring_deg"]]}
    if c.get("abd_flexed"):  # infant: abduction grows with hip flexion (frog posture)
        a0, k = c["abd_flexed"]
        ten["hip_abd_flexed{side}"] = {
            "add": "tendon_limits",
            "range_deg": [-3000, a0],
            "joints": {"upperleg01{side}_abd": 1, "upperleg01{side}_flex": -k},
        }
    # rule 2: springs and limits follow widened boxes
    old = {
        f"{b}{{side}}_{x['name']}": x.get("range_deg") for b, bs in spec["bones"].items() for x in bs.get("axes", [])
    }
    wide = {}
    for b, axes in box.items():
        for a, (lo, hi) in axes.items():
            o = old.get(f"{b}{{side}}_{a}")
            if o is not None and not isinstance(
                o, dict
            ):  # sided bones write {side} in the tendon joints, the trunk not
                wide[f"{b}{{side}}_{a}"] = wide[f"{b}_{a}"] = (min(0.0, lo - o[0]), max(0.0, hi - o[1]))
    for kind, field in (("passive", "springlength_deg"), ("tendon_limits", "range_deg")):
        for it in spec[kind]:
            if it.get("name") in ten or field not in it or not isinstance(it[field], list):
                continue
            # Tenodesis couples the fingers to the wrist around neutral (relaxed finger shape, wrist +/-15 deg).
            # Widening the wrist stops must leave that dead band intact, or a fully flexed MCP can go unopposed.
            if it["name"].startswith("tenodesis_"):
                continue
            js = it.get("joints") or {}
            up = sum(max(0.0, cf * (wide[j][1] if cf > 0 else wide[j][0])) for j, cf in js.items() if j in wide)
            dn = sum(min(0.0, cf * (wide[j][0] if cf > 0 else wide[j][1])) for j, cf in js.items() if j in wide)
            lo, hi = it[field]
            new = [lo if abs(lo) >= 360 else round(lo + dn, 3), hi if abs(hi) >= 360 else round(hi + up, 3)]
            if new != [lo, hi]:
                ten[it["name"]] = {field: new}
    return box, ten


# ---------------------------------------------------------------------------------------------------------------------------------
# Outfits: the existing outfit system (Human(outfit=...): skin, eyes, worn assets with look parameters) with
#   - the built garments (crew-neck top, its ribbing, elastic-waist trousers; thickness, ribbed openings and folds from the S01
#     cloth simulation) re-derived for each body by src/robocare/resident/garments.py ("tailor" look parameter): fitted, no lumps, no
#     ballooning hem, the cloth bridging hollows; children and infants scaled to their size;
#   - real fabric scans for the cloth (Poly Haven, CC0: cotton jersey, jersey melange, jogging melange, knitted fleece, stretch
#     poplin, rough linen, gingham), tiled at their real size (uv_scale), desaturated and recoloured (gain normalises the scan's
#     brightness so the tint is the garment's colour); the ribbing keeps the procedural rib knit, tinted to match;
#   - each member's own skin tone (skin_look: hue / saturation / value of the skin texture),
#     set so the cheek albedo of the MakeHuman texture becomes a realistic East Asian tone for the age and sex (the
#     light texture rendered with the S01 resident's value 1.257 comes out near white, cheek about sRGB 252/216/187). Measured
#     texture cheeks and targets (sRGB): carer 228/180/150 -> 214/160/130, man 213/168/144 -> 206/150/120, woman 231/184/152 ->
#     220/168/140, boy 212/166/142 -> 222/170/142, infant 218/167/140 -> 228/176/152 (the S01 resident renders about 219/167/139).
# The layout contains the prepared head appearance. The original textured hair shells are used only in
# MuJoCo's own view. Skins are MakeHuman system skins (CC0, released September 2020).
FABRIC = os.path.join(paths.LIBRARY, "polyhaven", "textures")
# fabric scans: physical size of one texture tile (m, estimated from the stitch, thread and check sizes) and the median linear
# brightness of the scan (gain = 1 / brightness)
FABRICS = {
    "cotton_jersey": (0.15, 0.540),
    "jersey_melange": (0.14, 0.456),
    "jogging_melange": (0.18, 0.451),
    "knitted_fleece": (0.22, 0.0953),
    "stretch_poplin": (0.15, 0.658),
    "rough_linen": (0.14, 0.611),
    "gingham_check": (0.18, 1.0),
    "polar_fleece": (0.12, 0.5),
    "terry_cloth": (0.10, 0.6),
}
RIB_BRIGHT = 0.133  # median linear brightness of the procedural rib knit (assets/resident/clothes/rib_color.png)
UV_PER_M = {
    "sweater": 21.1,
    "sweater_rib": 37.7,
    "pants": 49.1,
}  # garment texture units per metre on the S01 resident (median edge ratio)
S01_STATURE = 1.676


def _fabric(garment, scan, tint, height_m, sheen=0.3, rough=(0.6, 0.35), normal=0.7, sat=0.0):
    tile, bright = FABRICS[scan]
    d = os.path.join(FABRIC, scan)
    return dict(
        diffuse=os.path.join(d, "diff.jpg"),
        normal=os.path.join(d, "nor.jpg"),
        rough_map=os.path.join(d, "rough.jpg"),
        uv_scale=round(height_m / S01_STATURE / (tile * UV_PER_M[garment]), 5),
        sat=sat,
        gain=round(1.0 / bright, 3),
        tint=tint,
        rough_gain=rough,
        sheen=sheen,
        sheen_rough=0.5,
        normal_strength=normal,
    )


# tailoring per body size (tailor.tailor params): gap from the skin, how much of the S01 resident's ease is kept, the most ease,
# how much of the fold detail, smoothing passes, size (distance scale for small bodies)
_TAILOR = {
    "adult": {
        "sweater": dict(
            gap=0.004,
            scale=0.85,
            max_ease=0.045,
            fold=0.85,
            smooth=4,
            size=1.0,
            over=("pants",),
            chest_folds=(0.0035, 0.032, 0.60, 0.69),
        ),
        "sweater_rib": dict(follow="sweater", size=1.0, over=("pants",)),
        "pants": dict(gap=0.003, scale=0.7, max_ease=0.034, fold=0.45, smooth=6, size=1.0, tight_top=(0.10, 0.006)),
    },
    "child": {
        "sweater": dict(gap=0.004, scale=0.8, max_ease=0.036, fold=0.7, smooth=4, size=0.8, over=("pants",)),
        "sweater_rib": dict(follow="sweater", size=0.8, over=("pants",)),
        "pants": dict(gap=0.003, scale=0.6, max_ease=0.026, fold=0.35, smooth=6, size=0.8, tight_top=(0.10, 0.006)),
    },
    "baby": {
        "sweater": dict(gap=0.003, scale=0.75, max_ease=0.022, fold=0.5, smooth=6, size=0.5, over=("pants",)),
        "sweater_rib": dict(follow="sweater", size=0.5, over=("pants",)),
        "pants": dict(gap=0.0025, scale=0.6, max_ease=0.018, fold=0.3, smooth=8, size=0.5, tight_top=(0.10, 0.006)),
    },
}


def _top(scan, tint, rib_tint, height_m, size="adult", exposed=None, tailor=None, rib_tailor=None, **kw):
    """exposed: keep the covered skin this near exposed skin drawn (layer_fix's last pass; default 3.5 cm). The collar stands off the
    neck at the back, and seen from behind and above the hidden band under it showed as a black patch at the nape."""
    rib_x = dict(hide_margin_exposed=exposed) if exposed else {}
    return [
        (
            "sweater",
            dict(
                kind="cloth",
                built=True,
                layer=2,
                hide_margin=0.035,
                hide_margin_cloth=-1,
                tailor=dict(_TAILOR[size]["sweater"], **(tailor or {})),
                **_fabric("sweater", scan, tint, height_m, **kw),
            ),
        ),
        (
            "sweater_rib",
            dict(
                kind="cloth",
                built=True,
                layer=2,
                hide_margin=0.07,
                hide_margin_cloth=-1,
                tailor=dict(_TAILOR[size]["sweater_rib"], **(rib_tailor or {})),
                **rib_x,
                sat=0.0,
                gain=round(1.0 / RIB_BRIGHT, 3),
                tint=rib_tint,
                rough=0.9,
                sheen=0.3,
                sheen_rough=0.5,
                normal_strength=1.2,
            ),
        ),
    ]


KNIT_BRIGHT = 0.162  # median linear brightness of the procedural knit (assets/resident/clothes/knit_color.png)


def _bottom(scan, tint, height_m, size="adult", tailor=None, **kw):
    """tailor: tailoring parameters over the size's (e.g. hang, for ease)."""
    return [
        (
            "pants",
            dict(
                kind="cloth",
                built=True,
                layer=1,
                tailor=dict(_TAILOR[size]["pants"], **(tailor or {})),
                **_fabric("pants", scan, tint, height_m, **kw),
            ),
        )
    ]


def _shoes(tint):
    return ("toigo_mj_cloth_shoes", dict(kind="cloth", sat=0.0, tint=tint, gain=1.0, rough=0.9, layer=0.5, rigid=True))


def _slippers(tint, scan="polar_fleece", uv=4.0):
    """Closed-back plush house slippers: the cloth shoe mesh with a fleece fabric (slippers at home, not outdoor
    shoes)."""
    tile, bright = FABRICS[scan]
    d = os.path.join(FABRIC, scan)
    return (
        "toigo_mj_cloth_shoes",
        dict(
            kind="cloth",
            diffuse=os.path.join(d, "diff.jpg"),
            normal=os.path.join(d, "nor.jpg"),
            rough_map=os.path.join(d, "rough.jpg"),
            uv_scale=uv,
            sat=0.0,
            gain=round(1.0 / bright, 3),
            tint=tint,
            rough_gain=(0.9, 0.1),
            sheen=0.6,
            sheen_rough=0.4,
            normal_strength=0.8,
            layer=0.5,
            rigid=True,
        ),
    )


PRINT_VERSION = 1


def _print_diffuse(scan, tint, motif_rgb, per_tile=5, star_r=0.042):
    """A small star print on a fabric scan (the baby's printed sleepsuit). Made on first use from the scan's own diffuse
    texture (its grain kept as grey) and stored by content (published in assets/resident/prints/, otherwise made once per process in temporary storage). Stars of
    radius star_r (in tile units: 0.042 x the scan's tile) on a half-drop grid of per_tile x per_tile per tile, each turned a little;
    their colour is motif_rgb (sRGB 0-1) after the garment's tint and gain, so the material is used with sat=1."""
    import hashlib

    from PIL import Image, ImageDraw

    from .body_model import _cached

    src = os.path.join(FABRIC, scan, "diff.jpg")
    key = hashlib.sha256(
        json.dumps([PRINT_VERSION, scan, list(tint), list(motif_rgb), per_tile, star_r]).encode()
    ).hexdigest()[:24]
    out = _cached(os.path.join("prints", f"{scan}_{key}.png"))  # the pack's copy, or this machine's own
    if os.path.isfile(out):
        return out
    lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    srgb = lambda x: np.where(x <= 0.0031308, x * 12.92, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)
    a = lin(np.asarray(Image.open(src).convert("RGB"), float) / 255.0)
    g = a @ np.array([0.2126, 0.7152, 0.0722])
    H, W = g.shape
    ss = 2
    m = Image.new("L", (W * ss, H * ss), 0)
    dr = ImageDraw.Draw(m)
    rng = np.random.default_rng(7)
    for i in range(per_tile):
        for j in range(per_tile):
            cx = (i + 0.5) / per_tile
            cy = (j + 0.5 + 0.5 * (i % 2)) / per_tile
            rot = rng.uniform(0, 2 * np.pi / 5)
            for ox in (-1, 0, 1):
                for oy in (-1, 0, 1):
                    pts = []
                    for k in range(10):
                        r = star_r if k % 2 == 0 else star_r * 0.45
                        t = rot + k * np.pi / 5
                        pts.append(((cx + ox + r * np.sin(t)) * W * ss, (cy + oy - r * np.cos(t) * W / H) * H * ss))
                    dr.polygon(pts, fill=255)
    mask = np.asarray(m.resize((W, H), Image.LANCZOS), float) / 255.0
    rel = (g / np.median(g))[..., None]
    bright = FABRICS[scan][1]
    bg = rel * bright * np.ones(3)
    fg = rel * bright * lin(np.asarray(motif_rgb, float)) / lin(np.asarray(tint, float))
    img = bg * (1 - mask[..., None]) + fg * mask[..., None]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + f".tmp{os.getpid()}.png"
    Image.fromarray((np.clip(srgb(np.clip(img, 0, 1)), 0, 1) * 255 + 0.5).astype(np.uint8)).save(tmp)
    os.replace(tmp, out)
    return out


def _printed(parts, motif_rgb, **kw):
    """The garment parts (sweater, pants) of _top / _bottom with the star print on their fabric (sat=1: the print keeps its colour)."""
    res = []
    for name, L in parts:
        if name in ("sweater", "pants"):
            scan = os.path.basename(os.path.dirname(L["diffuse"]))
            L = dict(L, diffuse=_print_diffuse(scan, L["tint"], motif_rgb, **kw), sat=1.0)
        res.append((name, L))
    return res


_BROWS = ("eyebrow001", dict(kind="hair", sat=0.0, tint=(0.25, 0.22, 0.2), gain=1.0))
_LASHES = ("eyelashes01", dict(kind="hair"))
SKIN_TONES = {"mother": (0.503, 1.10, 0.867), "child": (0.503, 1.069, 1.109), "baby": (0.498, 0.951, 1.107)}


def _outfit(role, skin, wear):
    # the trousers are tailored first: the top and its ribbing are then kept outside them (tailor.over)
    wear = [w for w in wear if w[0] == "pants"] + [w for w in wear if w[0] != "pants"]
    return dict(
        skin=skin,
        eyes="brown",
        skin_look=dict(skin_tone=SKIN_TONES[role], **SKIN_LOOKS.get(role, {})),
        wear=wear + [_BROWS, _LASHES],
    )


# less waxy skin (less subsurface weight and radius, stronger pores and fine lines, more roughness variation) and a subtle own
# lip tint. The S01 resident keeps the defaults.
SKIN_LOOKS = {
    "mother": dict(
        scalp_mix=0.85,
        scalp_tint=(70, 58, 50),
        sss=0.15,
        sss_scale=0.0021,
        pore=0.6,
        fine_lines=0.3,
        skin_rough=0.5,
        rough_var=0.18,
        lip_sat=0.95,
        lip_val=0.92,
        lip_mix=0.7,
        lip_tint=(232, 190, 184),
    ),
    "child": dict(
        scalp_mix=0.85,
        scalp_tint=(66, 56, 50),
        sss=0.18,
        sss_scale=0.0022,
        pore=0.45,
        fine_lines=0.15,
        skin_rough=0.52,
        rough_var=0.16,
        lip_sat=0.9,
        lip_val=0.95,
        lip_mix=0.65,
        lip_tint=(236, 200, 192),
    ),
    "baby": dict(
        scalp_mix=0.97,
        scalp_tint=(92, 74, 60),
        sss=0.2,
        sss_scale=0.0022,
        pore=0.3,
        fine_lines=0.08,
        skin_rough=0.54,
        rough_var=0.14,
        lip_sat=0.95,
        lip_val=0.96,
        lip_mix=0.65,
        lip_tint=(240, 198, 192),
    ),
}


# the carer's clothes: the top a normal knit cut close to the body (median <= 15 mm off the trunk; the earlier hang pass - falling
# straight from the bust, max_ease 45 mm - made a shell 3-7 cm off her belly and sides, which with the apron over it read as a
# pregnant dome), smoothed so the navel and the cleavage do not print through; the trouser legs fall from the seat and thighs
MOTHER_TOP_EASE = dict(gap=0.005, scale=0.5, max_ease=0.016, fold=0.25, smooth=10, chest_folds=None)
# her ribbing follows the close-cut top; the collar band kept 3 mm outside the neck (following the top alone left 12 % of it inside)
MOTHER_RIB = dict(skin_gap=0.003)
# Slate-blue linen apron over the sage jersey. The rest cut uses 9 mm folds and wraps 4 cm around the hips.
# At draw time the bib follows the shoulders and the lower panel drapes across the thighs.
MOTHER_APRON = dict(
    scan="rough_linen",
    tint=(0.36, 0.43, 0.54),
    top=0.80,
    waist=0.615,
    bottom=0.40,
    half_width=0.17,
    bib_half=0.105,
    off=0.012,
    taper=-0.6,
    wrap=0.04,
    gather=0.05,
    fold=0.009,
    thick=0.0025,
    hem_roll=0.0015,
    tie=0.024,
    w_smooth=6,
)
MOTHER_PANTS_EASE = dict(
    gap=0.0035,
    scale=0.7,
    max_ease=0.03,
    hang=dict(kind="legs", top=0.46, drop=0.12, taper=0.25, ease=0.0, max_push=0.015),
)  # slimmer at the thighs (S06 still: bulky)


OUTFITS = {
    # carer (soft home wear): a sage smooth cotton jersey long-sleeve top (the melange read as felt; deeper than the first pale sage,
    # which read as skin from across the room), charcoal melange lounge trousers (oatmeal ones read as bare legs), dove-grey
    # plush house slippers (no knit: its stitch pattern stretched over the bust; no outdoor shoes indoors)
    "mother": _outfit(
        "mother",
        "middleage_asian_female",
        _top(
            "cotton_jersey",
            (0.46, 0.57, 0.48),
            (0.41, 0.52, 0.43),
            1.60,
            exposed=0.06,
            tailor=MOTHER_TOP_EASE,
            rib_tailor=MOTHER_RIB,
            sheen=0.12,
            rough=(0.6, 0.3),
            normal=0.45,
        )
        + _bottom(
            "jogging_melange",
            (0.24, 0.25, 0.28),
            1.60,
            tailor=MOTHER_PANTS_EASE,
            sheen=0.3,
            rough=(0.55, 0.4),
            normal=0.7,
        )
        + [_slippers((0.62, 0.60, 0.58))],
    )
    | dict(apron=MOTHER_APRON),
    # boy at home: mustard cotton jersey long-sleeve top, grey-navy melange jogging trousers, navy fleece slippers over soft grey
    # socks (no outdoor shoes indoors; the slipper mesh alone showed his instep and toes: _socks covers the feet; the
    # slipper mesh stays, it sets the sole height the openings stand on)
    "child": dict(
        _outfit(
            "child",
            "young_asian_male",
            _top(
                "cotton_jersey",
                (0.86, 0.66, 0.30),
                (0.80, 0.60, 0.27),
                1.28,
                size="child",
                exposed=0.05,
                sheen=0.3,
                normal=0.8,
            )
            + _bottom("jogging_melange", (0.26, 0.30, 0.42), 1.28, size="child", sheen=0.35, normal=0.8)
            + [_slippers((0.22, 0.28, 0.44))],
        ),
        socks=(0.58, 0.58, 0.60),
    ),
    # infant: a one-piece cream-yellow cotton sleepsuit (top and leggings of one fabric, ribbed cuffs and neckline, no
    # waist band: one_piece drops the hem ribbing), barefoot
    # printed - small soft-blue stars on warm white, soft-blue ribbed cuffs and neckline; the legs' hem evened (_even_hem)
    "baby": dict(
        _outfit(
            "baby",
            "young_asian_female",
            _top("cotton_jersey", (0.95, 0.92, 0.84), (0.66, 0.76, 0.88), 0.69, size="baby", sheen=0.35, normal=0.6)
            + _bottom("cotton_jersey", (0.95, 0.92, 0.84), 0.69, size="baby", sheen=0.35, normal=0.6),
        ),
        motif=(0.56, 0.68, 0.86),
        one_piece=True,
    ),
}
# variants (make_member(..., variant=...)): the child in pyjamas (light blue gingham cotton, top and trousers), barefoot
VARIANTS = {
    ("child", "pyjamas"): _outfit(
        "child",
        "young_asian_male",
        _top(
            "gingham_check",
            (0.66, 0.78, 0.95),
            (0.60, 0.72, 0.90),
            1.28,
            size="child",
            sheen=0.2,
            rough=(0.4, 0.5),
            normal=0.6,
        )
        + _bottom("gingham_check", (0.66, 0.78, 0.95), 1.28, size="child", sheen=0.2, rough=(0.4, 0.5), normal=0.6),
    ),
}


# Source style and lengths for head hair, brows and lashes (len_scale on the S01 short-hair
# length table; length / tail in metres for long styles), hairline elevation, strand count and radius, colour (melanin -> palette,
# linear RGB: East Asian hair is near-black with a dark-brown cast; an infant's hair is finer and a little lighter).
_BLACK = [(0.0, (0.16, 0.11, 0.075)), (0.5, (0.045, 0.032, 0.024)), (1.0, (0.018, 0.015, 0.013))]
_BROWN_BLACK = [
    (0.0, (0.22, 0.14, 0.085)),
    (0.35, (0.085, 0.055, 0.035)),
    (0.7, (0.035, 0.026, 0.02)),
    (1.0, (0.016, 0.013, 0.011)),
]
# expressions (Anny's ARKit face units, 0-1): per opening, through make_member(look=...)
EXPRESSIONS = {
    "smile": dict(
        mouthSmileLeft=0.34,
        mouthSmileRight=0.34,
        cheekSquintLeft=0.16,
        cheekSquintRight=0.16,
        eyeSquintLeft=0.04,
        eyeSquintRight=0.04,
        mouthFrownLeft=-0.15,
        mouthFrownRight=-0.15,
        mouthPressLeft=0.18,
        mouthPressRight=0.18,
        mouthClose=0.12,
    ),
    "attentive": dict(
        mouthSmileLeft=0.18,
        mouthSmileRight=0.18,
        browInnerUp=0.18,
        browOuterUpLeft=0.08,
        browOuterUpRight=0.08,
        eyeWideLeft=0.08,
        eyeWideRight=0.08,
        mouthFrownLeft=-0.12,
        mouthFrownRight=-0.12,
        mouthPressLeft=0.15,
        mouthPressRight=0.15,
        mouthClose=0.1,
    ),
    "tender": dict(
        mouthSmileLeft=0.40,
        mouthSmileRight=0.40,
        cheekSquintLeft=0.26,
        cheekSquintRight=0.26,
        eyeSquintLeft=0.22,
        eyeSquintRight=0.22,
        browInnerUp=0.12,
        mouthFrownLeft=-0.15,
        mouthFrownRight=-0.15,
        mouthPressLeft=0.16,
        mouthPressRight=0.16,
        mouthClose=0.12,
    ),
    "rest": dict(
        mouthSmileLeft=0.10,
        mouthSmileRight=0.10,
        mouthFrownLeft=-0.12,
        mouthFrownRight=-0.12,
        mouthPressLeft=0.12,
        mouthPressRight=0.12,
        mouthClose=0.1,
    ),
    # asleep: lids closed (0.72 just closes), the face slack, lips closed
    "asleep": dict(
        eyeBlinkLeft=0.72,
        eyeBlinkRight=0.72,
        eyeSquintLeft=0.1,
        eyeSquintRight=0.1,
        mouthSmileLeft=0.05,
        mouthSmileRight=0.05,
        mouthPressLeft=0.1,
        mouthPressRight=0.1,
        mouthClose=0.12,
    ),
    # content (the baby awake): a small smile, the cheeks a little raised
    "content": dict(
        mouthSmileLeft=0.22, mouthSmileRight=0.22, cheekSquintLeft=0.12, cheekSquintRight=0.12, mouthClose=0.04
    ),
}
# gaze: eyes turned in the head (yaw to her left +, pitch up +, degrees), by what the opening looks at
GAZE = {
    "ahead": (0.0, -3.0),
    "robot": (0.0, 2.0),
    "baby": (0.0, -28.0),
    "baby_left": (22.0, -26.0),
    "down": (0.0, -22.0),
    "book": (0.0, -30.0),
    "tv": (0.0, 0.0),
    "robot_seated": (-8.0, 4.0),
    "mother": (0.0, 6.0),
}
# looks per opening (expression, gaze); a carer's *_rx opening: attentive, at the robot; the rest: the role's default
OPENING_LOOKS = {
    ("mother", "glider_shoulder"): ("tender", "baby_left"),
    ("mother", "glider_shoulder_rx"): ("attentive", "robot_seated"),
    ("mother", "lap"): ("tender", "baby"),
    ("mother", "glider"): ("rest", "ahead"),
    ("mother", "changing_hand"): ("tender", "baby"),
    ("mother", "kneel_crib"): ("tender", "baby"),
    ("mother", "standing_basket"): ("smile", "ahead"),
    ("mother", "standing_shoulder"): ("tender", "baby_left"),
    # the child: calm in bed, reading at the desk, playing on the rug (eyes down to the floor in front of him)
    ("child", "bed_lying"): ("rest", "ahead"),
    ("child", "desk"): ("rest", "book"),
    ("child", "floor_cross"): ("smile", "down"),
    ("child", "floor_cross_sofa"): ("smile", "down"),
    ("child", "kneel_rug"): ("smile", "down"),
    ("child", "floor_sit"): ("smile", "tv"),
    # the baby: asleep in the crib, content on the mat, calm when held (looking up at the carer on her lap)
    ("baby", "crib"): ("asleep", "ahead"),
    ("baby", "mat"): ("content", "ahead"),
    ("baby", "mat_sitting"): ("content", "ahead"),
    ("baby", "changing"): ("content", "ahead"),
    ("baby", "lap"): ("rest", "mother"),
    ("baby", "glider_shoulder"): ("rest", "ahead"),
    ("baby", "glider_shoulder_rx"): ("rest", "ahead"),
    ("baby", "standing_shoulder"): ("rest", "ahead"),
    ("baby", "standing_shoulder_rx"): ("rest", "ahead"),
    ("baby", "standing_hip"): ("content", "ahead"),
    ("baby", "standing_hip_rx"): ("content", "ahead"),
}


def opening_look(role, opening):
    """(expression, gaze) of a member in an opening (OPENING_LOOKS; *_rx: attentive at the robot; otherwise the role's default)."""
    if (role, opening) in OPENING_LOOKS:
        return OPENING_LOOKS[(role, opening)]
    if (
        opening and opening.endswith("_rx") and role != "baby"
    ):  # the baby held in a *_rx opening is not the one receiving
        return ("attentive", "robot")
    return None


HEAD_STYLE = {
    # a tidy low bun; a fuller, crisper hairline (more strands, lower and sharper line), no flyaways, a soft lift over the
    # crown, a dark-brown cast in the highlights
    # after-v2: a soft, irregular hairline a little higher (fade, jitter and noise; fine short hairs at the front and temples), a side
    # parting on her left, the hair lying close to the scalp at varied heights (no shell), swept back into the bun
    # 60k strands of 1.5x the radius (same cover): 140k tightly clumped bun strands made her views 3-6x slower than the others';
    # an uneven hairline (jitter, noise) with fine short hairs and a few strays (the clean edge read as a helmet), but a short
    # density fade (0.9; 1.35-1.8 read as thinning, balding temples, 0.6 as a hard wig edge); no side parting (combed straight back into the bun:
    # the parting at x = 18 mm left a bare scalp stripe 4-10 mm wide, PEOPLEQA E-1); her scalp under the hair darkened towards the hair colour (SKIN_LOOKS scalp_mix) so no bright skin shows through
    "mother": dict(
        hair=dict(
            style="bun",
            n=60000,
            guides=1500,
            pts=22,
            front_el=23,
            line_fade=0.9,
            line_jitter=2.6,
            line_noise=2.2,
            temple_drop=9,
            baby=1500,
            tail=0.16,
            gather_back=0.10,
            gather_up=-0.065,
            bun_r=0.034,
            lift=0.0018,
            lift_var=0.6,
            fly=3.0e-4,
            clump=(0.85, 0.99),
            radius=(6.3e-5, 3.3e-5),
            mel=(0.7, 0.96),
        ),
        brow_mel=(0.7, 0.95),
        lash_mel=(0.9, 1.0),
        palette=_BROWN_BLACK,
    ),
    # a boy's short cut, denser (the scalp showed through), a hairline a little lower on the temples, a slight sweep to his right;
    # an uneven hairline edge, a few fine short hairs and strays (a crisp edge with no flyaways read as a moulded cap; many fine
    # hairs read as dirt on the forehead), a short density fade, the scalp under the hair darkened
    "child": dict(
        hair=dict(
            style="short",
            n=120000,
            guides=1100,
            front_el=18,
            line_fade=0.8,
            line_jitter=1.8,
            line_noise=1.8,
            baby=600,
            temple_drop=5,
            len_scale=1.12,
            side_sweep=0.25,
            radius=(4.6e-5, 2.0e-5),
            mel=(0.78, 0.98),
            curl=0.05,
            fly=3.0e-4,
            clump=(0.6, 0.9),
        ),
        brow_mel=(0.6, 0.85),
        lash_mel=(0.8, 1.0),
        palette=_BLACK,
    ),
    # denser (a sparser sheet showed scalp between the strands; an 8-month-old's hair is fine but covers the crown)
    "baby": dict(
        hair=dict(
            style="short",
            n=140000,
            guides=2200,
            front_el=22,
            line_fade=1.3,
            line_noise=1.2,
            len_scale=0.5,
            radius=(1.8e-5, 0.8e-5),
            mel=(0.22, 0.42),
            curl=0.08,
            fly=1.5e-4,
            clump=(0.0, 0.12),
        ),  # even, light, no clumps (mottled)
        brow_mel=(0.08, 0.28),
        brow=dict(n=220, radius=(2.0e-5, 0.7e-5)),
        lash_mel=(0.6, 0.9),
        palette=_BLACK,
    ),
}


DEFAULT_LOOK = {"mother": ("smile", "ahead"), "child": ("smile", "ahead"), "baby": ("content", "ahead")}
FOLD_SCALE = {"child": 0.8, "baby": 0.55}  # joint folds scale with the body (_joint_folds amplitude, period, reach)


def head_look(role, look=None):
    """(expression weights, gaze (yaw, pitch) deg) of a member for an opening: look = (expression name, gaze name or (yaw, pitch));
    the role's default otherwise. The lids follow the gaze a little (eyeLookDown / eyeLookUp)."""
    e, g = look or DEFAULT_LOOK.get(role, ("smile", "ahead"))
    expr = dict(EXPRESSIONS[e])
    yaw, pitch = GAZE[g] if isinstance(g, str) else tuple(g)
    if pitch < 0:
        expr["eyeLookDownLeft"] = expr["eyeLookDownRight"] = round(min(1.0, -pitch / 40.0) * 0.7, 3)
    elif pitch > 0:
        expr["eyeLookUpLeft"] = expr["eyeLookUpRight"] = round(min(1.0, pitch / 40.0) * 0.5, 3)
    return expr, (float(yaw), float(pitch))


def _gaze(h, yaw, pitch):
    """Turn both eyeballs in the head (rest pose: the person faces -y, her left is +x): yaw + to her left, pitch + up (degrees).
    Visual only (the eyes part is a look mesh; no collision shape)."""
    from scipy.spatial.transform import Rotation as R

    if not (yaw or pitch):
        return
    part = next((p for p in h.parts if p["name"] == "eyes"), None)
    if part is None:
        return
    V = np.asarray(part["V"], float).copy()
    rot = R.from_euler("z", yaw, degrees=True) * R.from_euler("x", -pitch, degrees=True)
    used = np.unique(part["F"])
    for side in (1.0, -1.0):
        m = np.zeros(len(V), bool)
        m[used] = np.sign(V[used, 0]) == side
        c = V[m].mean(0)
        V[m] = c + rot.apply(V[m] - c)
    part["V"] = V


def _joint_folds(h, amp=0.0028, period=0.024, reach=0.055):
    """Modest wrinkles of the garments at the elbows, the knees and the cuffs: outward-only ridges across the limb near
    each joint, irregular round the limb, fading out over `reach`; visual only (garment parts)."""
    from .garments import vertex_normals

    lab = h.labels
    # elbows soft (S06's still: a hard crease and bulge at the elbow made the upper arm look thicker than the forearm)
    joints = [
        ("lowerarm01.L", "sweater", 0.35),
        ("lowerarm01.R", "sweater", 0.35),
        ("lowerleg01.L", "pants", 1.2),
        ("lowerleg01.R", "pants", 1.2),
        ("wrist.L", "sweater", 0.4),
        ("wrist.R", "sweater", 0.4),
    ]
    rng = np.random.default_rng(17)
    for part in h.parts:
        if part["name"] not in ("sweater", "pants"):
            continue
        V = np.asarray(part["V"], float).copy()
        N = vertex_normals(V, part["F"])
        disp = np.zeros(len(V))
        for bone, garment, gain in joints:
            if garment != part["name"] or bone not in lab:
                continue
            i = lab.index(bone)
            head = np.asarray(h.heads[i], float)
            tail = np.asarray(h.tails[i], float)
            ax = (tail - head) / np.linalg.norm(tail - head)
            t = (V - head) @ ax
            r = V - head - np.outer(t, ax)
            rad = np.linalg.norm(r, axis=1)
            near = (np.abs(t) < reach) & (rad < 0.09)
            if not near.any():
                continue
            ref = np.cross(ax, [0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.cross(ax, [1.0, 0, 0])
            ref /= np.linalg.norm(ref)
            th = np.arctan2((r @ np.cross(ax, ref)), r @ ref)
            ph = rng.uniform(0, 2 * np.pi, 3)
            irr = 0.55 + 0.45 * np.cos(2 * th + ph[0]) * np.cos(3 * th + ph[1])
            wave = np.sin(np.pi * (t / period + 0.3 * np.sin(th + ph[2]))) ** 2
            env = np.clip(1 - np.abs(t) / reach, 0, 1) ** 1.5
            disp[near] = np.maximum(disp[near], (gain * amp * wave * env * irr)[near])
        part["V"] = V + disp[:, None] * N


def member_human(role, prefix, outfit=None, variant=None, look=None, **shape):
    """The member's Human (no contact shapes yet). shape: Anny phenotype values overriding the role's (a different body: its
    contact shapes come from `household fit`). variant: another outfit of the role (VARIANTS, e.g. "pyjamas")."""
    from .body_model import Human

    r = ROLES[role]
    ph = dict(r["shape"], **shape)
    morph = MORPHS.get(r.get("morph"))
    oc = outfit or (VARIANTS[(role, variant)] if variant else OUTFITS[role])
    # Resolving opening metadata must not read or generate clothing textures.
    if "motif" in oc:
        oc = oc.copy()
        oc["wear"] = _printed(oc["wear"], oc.pop("motif"))
    h = Human(prefix, outfit=oc, morph=morph, shape_targets=r.get("shape_targets"), **ph)
    if oc.get("one_piece"):
        _one_piece(h)
    if oc.get("socks"):
        _socks(h, oc["socks"])
    h.role = role
    if role in CLINICAL:  # the member's own range of motion (before the model is built)
        h.rom_override, h.tendon_override = member_rom(role)
    h.head_style = HEAD_STYLE.get(role)
    if h.head_style is not None and role in DEFAULT_LOOK:  # expression and gaze per opening (look), joint folds
        expr, (yaw, pitch) = head_look(role, look)
        h.head_style = dict(h.head_style, expression=expr)
        _gaze(h, yaw, pitch)
        k = FOLD_SCALE.get(role, 1.0)
        _joint_folds(h, amp=0.0028 * k, period=0.024 * k, reach=0.055 * k)
    if oc.get("apron"):  # last: it lies over the finished skin and clothes
        _apron(h, oc["apron"])
    h.member = dict(role=role, years=r["years"], sex=r["sex"], mass_kg=float(r["mass_kg"]), shape=ph)
    return h


def _one_piece(h):
    """A one-piece suit from a top and leggings of the same fabric: drop the top's ribbed hem band (the ribbing faces whose vertices all
    belong to the pelvis, lower trunk or thighs), so no band marks the waist. Look only (the drawn skin): no simulation number moves."""
    part = next((p for p in h.parts if p["name"] == "sweater_rib"), None)
    if part is None:
        return
    hem = [h.idx(n) for n in ("root", "spine05", "spine03", "upperleg01.L", "upperleg01.R")]
    dom = np.asarray(part["W"]).argmax(1)
    keep = ~np.isin(dom[part["F"]], hem).all(1)
    if len(part["UV"]) == len(part["F"]):  # per-face texture coordinates go with their faces
        part["UV"] = part["UV"][keep]
    part["F"] = part["F"][keep]
    _even_hem(h, "pants")


def _socks(h, tint, scan="cotton_jersey", top=0.035, off=0.001):
    """Thin knit socks under the slippers, using the foot faces left by garment layering. The knit covers these
    faces completely. Keep their bone weights and draw only the outer surface, as with the other fitted layers."""
    from .garments import vertex_normals

    sk = h.parts[0]
    V, F, W = np.asarray(sk["V"], float), np.asarray(sk["F"]), np.asarray(sk["W"], float)
    lab = h.labels
    footc = [i for i, n in enumerate(lab) if n.startswith(("foot.", "toe"))]
    ank = {s: np.asarray(h.heads[lab.index("foot." + s)], float) for s in ("L", "R")}
    wf = W[:, footc].sum(1)
    zt = np.where(V[:, 0] > 0, ank["L"][2], ank["R"][2]) + top
    sel = (wf > 0.5) | (
        (V[:, 2] < zt)
        & (W[:, [lab.index("lowerleg01.L"), lab.index("lowerleg01.R")]].sum(1) > 0.3)
        & (V[:, 2] < np.minimum(ank["L"][2], ank["R"][2]) + top)
    )
    fk = sel[F].all(1)
    Fs = F[fk]
    used = np.unique(Fs)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    N = vertex_normals(V, F)
    # Taper the knit over the instep. There is no room for extra thickness between toes under the rigid toe box.
    toe = {s: h.heads[lab.index("toe5-1." + s), 1] for s in ("L", "R")}
    left = V[used, 0] > 0
    end = np.where(left, toe["L"], toe["R"])
    start = np.where(left, ank["L"][1], ank["R"][1])
    taper = np.clip((V[used, 1] - end) / (0.4 * (start - end)), 0, 1)
    taper[np.isin(used, F[~fk])] = 0.0  # close the cuff where it meets uncovered skin
    P = V[used] + N[used] * (off * taper[:, None])
    Fl = remap[Fs]
    sk["F"], sk["UV"] = F[~fk], sk["UV"][~fk]
    tile, bright = FABRICS[scan]
    d_ = os.path.join(FABRIC, scan)
    ax = np.where(P[:, [0]] > 0, 1.0, -1.0)
    uv = np.stack(
        [
            (
                np.arctan2(
                    P[:, 1] - V[used][:, 1].mean(),
                    ax[:, 0] * (P[:, 0] - np.where(P[:, 0] > 0, ank["L"][0], ank["R"][0])),
                )
                * 0.04
            )
            / tile,
            (P[:, 2] + 0.6 * P[:, 1]) / tile,
        ],
        1,
    )
    look = dict(
        kind="cloth",
        diffuse=os.path.join(d_, "diff.jpg"),
        normal=os.path.join(d_, "nor.jpg"),
        rough_map=os.path.join(d_, "rough.jpg"),
        uv_scale=1.0,
        sat=0.0,
        gain=round(1.0 / bright, 3),
        tint=tuple(tint),
        rough_gain=(0.7, 0.2),
        sheen=0.4,
        sheen_rough=0.5,
        normal_strength=0.6,
    )
    h.parts.append(dict(name="socks", V=P, F=Fl, UV=uv[Fl], W=W[used], look=look))


def _ribbon(path, nrm, width, clear=None, c=0.003, up=False, closed=False):
    """The outer surface of a ribbon (vertices, faces) of `width` along `path`: its width across the surface it lies on (normals `nrm`), or
    vertical (up=True: a band round the waist, a bow loop); both edges kept `c` outside the obstacles by clear(q, c) if given."""
    n = len(path)
    sv = []
    for k, q in enumerate(path):
        if up:
            side = np.array([0, 0, 1.0])
        else:
            a, b = (k + 1) % n if closed else min(k + 1, n - 1), (k - 1) % n if closed else max(k - 1, 0)
            tng = path[a] - path[b]
            tng /= np.linalg.norm(tng) + 1e-9
            side = np.cross(tng, nrm[k])
            side /= np.linalg.norm(side) + 1e-9
        e0, e1 = q - side * width / 2, q + side * width / 2
        if clear is not None:
            e0, e1 = clear(e0, c), clear(e1, c)
        sv += [e0, e1]
    sf = []
    for k in range(n if closed else n - 1):
        a, b = 2 * k, 2 * ((k + 1) % n)
        sf += [(a, a + 1, b), (a + 1, b + 1, b)]
    return np.array(sv), np.array(sf)


def _apron(h, spec):
    """Carer: a soft linen apron over her top - bib from the upper chest, skirt to mid-thigh, a neck strap and waist tie -
    built from the envelope of her body and clothes (rest pose): in front of everything by spec["off"], falling straight down from the
    chest (a curtain) and convex across, so nothing of the body under it can show through. Skinned with the weights of the nearest
    skin (look only: no collision)."""
    from scipy.ndimage import gaussian_filter, minimum_filter1d
    from scipy.spatial import cKDTree

    sk = h.parts[0]
    Vs, Ws = np.asarray(sk["V"], float), np.asarray(sk["W"], float)
    lab = h.labels
    armc = [
        i for i, n in enumerate(lab) if n.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal", "thumb"))
    ]
    arm_s = Ws[:, armc].sum(1) > 0.3
    pts = [Vs[~arm_s]]
    for p in h.parts[1:]:
        if p["name"] in ("sweater", "sweater_rib", "pants"):
            W = np.asarray(p["W"], float)
            pts.append(np.asarray(p["V"], float)[~(W[:, armc].sum(1) > 0.3)])
    P = np.concatenate(pts)
    z0, z1 = Vs[:, 2].min(), Vs[:, 2].max()
    H = z1 - z0
    zt, zw, zb = z0 + spec["top"] * H, z0 + spec["waist"] * H, z0 + spec["bottom"] * H
    hx = spec["half_width"]
    dx = dz = 0.01
    xs = np.arange(-hx - 0.04, hx + 0.0401, dx)
    zs = np.arange(zb - 0.02, zt + 0.0201, dz)
    Y = np.full((len(zs), len(xs)), np.inf)
    ix = np.clip(np.round((P[:, 0] - xs[0]) / dx).astype(int), -1, len(xs))
    iz = np.clip(np.round((P[:, 2] - zs[0]) / dz).astype(int), -1, len(zs))
    ok = (ix >= 0) & (ix < len(xs)) & (iz >= 0) & (iz < len(zs))
    np.minimum.at(Y, (iz[ok], ix[ok]), P[ok, 1])
    Y = minimum_filter1d(minimum_filter1d(Y, 3, axis=0), 3, axis=1)
    for k in range(len(zs)):  # empty cells: interpolated along the row (not the most forward value)
        okk = np.isfinite(Y[k])
        if okk.any():
            Y[k] = np.interp(xs, xs[okk], Y[k][okk])
    for k in range(len(zs)):
        if not np.isfinite(Y[k]).all():
            Y[k] = Y[k - 1] if k else Y[k + 1]
    # the curtain: each column falls straight from the most forward point above it (a little taper back) - the bib from the chest
    # down to the waist, where the ties gather it; the skirt again from the waist and hips down
    kw = int(np.clip(np.round((zw - zs[0]) / dz), 0, len(zs) - 1))
    Y0 = Y.copy()
    for k in range(len(zs) - 2, -1, -1):
        Y[k] = np.minimum(Y[k], Y[k + 1] - spec.get("taper", 0.0) * dz)
    Ys = Y0.copy()
    for k in range(kw - 1, -1, -1):
        Ys[k] = np.minimum(Ys[k], Ys[k + 1] - spec.get("taper", 0.0) * dz)
    gath = int(round(spec.get("gather", 0.06) / dz))
    for k in range(0, min(kw + gath, len(zs))):
        t = np.clip((k - (kw - gath)) / max(2 * gath, 1), 0, 1)  # 0 below the waist band, 1 above it
        Y[k] = Ys[k] * (1 - t) + Y[k] * t
    # convex across each row (no hollow between the breasts or at the navel): the lower envelope of the row
    for k in range(len(zs)):
        y = Y[k]
        hull = []
        for i in range(len(xs)):
            while len(hull) >= 2:
                (x1, y1), (x2, y2) = hull[-2], hull[-1]
                if (x2 - x1) * (y[i] - y1) - (y2 - y1) * (xs[i] - x1) <= 0:
                    hull.pop()
                else:
                    break
            hull.append((xs[i], y[i]))
        hx_, hy_ = np.array(hull).T
        Y[k] = np.minimum(Y[k], np.interp(xs, hx_, hy_))
    Y = np.minimum(
        gaussian_filter(Y, (3, 3), mode="nearest"), Y
    )  # smooth, never behind the envelope (no peak pokes through)
    Y = gaussian_filter(Y, (1.5, 1.5), mode="nearest") - spec["off"]
    # outline: bib (narrower) above the waist, skirt below; rounded bottom corners
    nu, nv = 31, 2 + int(round((zt - zb) / 0.012))
    vv = np.linspace(0, 1, nv)
    zz = zb + vv * (zt - zb)
    halfw = np.where(
        zz > zw,
        spec["bib_half"] + (spec["half_width"] - spec["bib_half"]) * np.clip((zt - zz) / 0.12, 0, 1),
        spec["half_width"],
    )
    uu = np.linspace(-1, 1, nu)
    X = uu[None, :] * halfw[:, None]
    corner = np.clip((zz - zb) / 0.05, 0, 1)[:, None]
    X = X * (0.85 + 0.15 * np.sqrt(np.clip(1 - (1 - corner) ** 2, 0, 1)))
    Z = np.repeat(zz[:, None], nu, 1)
    from scipy.interpolate import RegularGridInterpolator

    fy = RegularGridInterpolator((zs, xs), Y, bounds_error=False, fill_value=None)
    Yg = fy(np.stack([Z.ravel(), X.ravel()], 1)).reshape(Z.shape)
    # the sides wrap a little back round the hips
    Yg = Yg + spec.get("wrap", 0.03) * np.abs(uu)[None, :] ** 2
    if spec.get("fold"):  # soft vertical folds, deeper below the waist ties; a little wavy hem
        frng = np.random.default_rng(3)
        below = np.clip((zw - zz) / max(zw - zb, 1e-6), 0, 1)[:, None]
        gat = 1.0 - 0.45 * np.clip((zw - Z) / 0.25, 0, 1) * (
            Z < zw
        )  # gathered under the tie: finer folds there, wider towards the hem
        fx = sum(
            a_
            * np.sin(
                2 * np.pi * X / (per * (2.0 - gat))
                + frng.uniform(0, 2 * np.pi)
                + 1.5 * np.sin(Z / 0.11 + frng.uniform(0, 6))
            )
            for a_, per in ((1.0, 0.075), (0.5, 0.043))
        )
        Yg = Yg - spec["fold"] * (0.25 + 0.75 * below) * (0.5 + 0.5 * fx / 1.5)
        Z = Z + 0.004 * np.sin(2 * np.pi * X / 0.075 + 1.0) * np.clip(1 - (zz[:, None] - zb) / 0.04, 0, 1)
    verts = np.stack([X, Yg, Z], -1).reshape(-1, 3)
    faces = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a, b_, c, d = j * nu + i, j * nu + i + 1, (j + 1) * nu + i, (j + 1) * nu + i + 1
            faces += [(a, b_, c), (b_, d, c)]  # wound to face forward (out of the body): MuJoCo culls back faces
    F = np.array(faces)
    if spec.get("thick"):  # real cloth: a back face behind the front one, joined round all edges
        from .garments import vertex_normals as _vn  # (the edge and the hem read with a little thickness)

        Nf = _vn(verts, F)
        tk = spec["thick"] + spec.get("hem_roll", 0.0) * (np.repeat(zz[:, None], nu, 1).ravel() < zb + 0.015)
        nV = len(verts)
        verts = np.concatenate([verts, verts - Nf * tk[:, None]])
        ring = (
            [i for i in range(nu)]
            + [j * nu + nu - 1 for j in range(1, nv)]
            + [(nv - 1) * nu + i for i in range(nu - 2, -1, -1)]
            + [j * nu for j in range(nv - 2, 0, -1)]
        )
        rim = []
        for a, b_ in zip(ring, ring[1:] + ring[:1]):
            rim += [(b_, a, b_ + nV), (a, a + nV, b_ + nV)]
        F = np.concatenate([F, F[:, ::-1] + nV, np.array(rim)])
    parts = [("apron", verts, F)]
    # neck strap: from the bib's top corners round the back of the neck, outside the skin and the collar (6 mm off them, along the
    # surface normal of the nearest skin / top / collar vertex: the nearest-vertex distance alone left it inside the neck)
    from .garments import vertex_normals

    ob_v, ob_n = [], []
    for p_ in h.parts:
        if p_["name"] in ("skin", "sweater", "sweater_rib", "pants") and p_.get("F") is not None:
            V_, F_ = np.asarray(p_["V"], float), np.asarray(p_["F"])
            used_ = np.unique(F_)
            ob_v.append(V_[used_])
            ob_n.append(vertex_normals(V_, F_)[used_])
    ob_v, ob_n = np.concatenate(ob_v), np.concatenate(ob_n)
    ob_tree = cKDTree(ob_v)

    def clear(q, c):  # q moved out along the normals until c in front of all of them
        for _ in range(8):
            _, js = ob_tree.query(q, k=6)
            h_ = ((q - ob_v[js]) * ob_n[js]).sum(1)
            k_ = int(np.argmin(h_))
            if h_[k_] >= c:
                break
            q = q + ob_n[js[k_]] * (c - h_[k_])
        return q

    neck = Vs[(np.abs(Vs[:, 2] - (zt + 0.10)) < 0.015) & ~arm_s]
    if len(neck):
        cn = neck.mean(0)
        path = []
        for t in np.linspace(0, 1, 24):
            ang = np.pi * t  # front-left corner -> back -> front-right corner
            sx = np.cos(ang)
            q = np.array(
                [
                    sx * spec["bib_half"] * (1 - 0.45 * np.sin(ang)),
                    cn[1] + (-1 + 2 * np.sin(ang) ** 0.5) * 0.02 - 0.02 * (1 - np.sin(ang)),
                    zt + (zt + 0.10 - zt) * np.sin(ang) ** 0.6,
                ]
            )
            path.append(clear(q, 0.004))
        path = np.array(path)
        _, jn = ob_tree.query(path)
        parts.append(("apron_strap", *_ribbon(path, ob_n[jn], 0.022, clear, 0.003)))
    # waist tie: from the apron's sides at the waist round the back (outside the top and the trousers), tied in a bow at the back
    if spec.get("tie"):
        zwi = int(np.argmin(np.abs(zz - zw)))
        band = ob_v[np.abs(ob_v[:, 2] - zw) < 0.012]
        c2 = band[:, :2].mean(0)
        ends = [verts[zwi * nu], verts[zwi * nu + nu - 1]]  # left and right edge of the apron at the tie line
        a0, a1 = (np.arctan2(e[1] - c2[1], e[0] - c2[0]) for e in ends)
        ang_b = np.arctan2(band[:, 1] - c2[1], band[:, 0] - c2[0])
        rb = np.linalg.norm(band[:, :2] - c2, axis=1)
        a1 = a1 if a1 < a0 else a1 - 2 * np.pi  # the long way round, through the back (+y)
        if np.sin((a0 + a1) / 2) < 0:
            a1 += 2 * np.pi
        tie = []
        for ang in np.linspace(a0, a1, 48):
            dif = np.abs((ang_b - ang + np.pi) % (2 * np.pi) - np.pi) < np.radians(6)
            r_ = rb[dif].max() if dif.any() else rb.max()
            tie.append(
                clear(np.array([c2[0] + (r_ + 0.004) * np.cos(ang), c2[1] + (r_ + 0.004) * np.sin(ang), zw]), 0.004)
            )
        tie = np.array(tie)
        parts.append(("apron_tie", *_ribbon(tie, None, spec["tie"], clear, 0.003, up=True)))
        k_ = int(np.argmax(tie[:, 1]))  # the bow at the middle of the back
        K, o = tie[k_], np.r_[tie[k_, :2] - c2, 0.0]
        o /= np.linalg.norm(o)
        e = np.cross([0, 0, 1.0], o)
        bow = []
        for sg in (1.0, -1.0):  # two loops lying out from the back
            t_ = np.linspace(0, 2 * np.pi, 25)[:-1]
            loop = (
                K[None]
                + sg * e[None] * (0.034 * (1 - np.cos(t_)))[:, None]
                + o[None] * (0.009 * np.sin(t_) + 0.008)[:, None]
                + np.array([0, 0, 1.0])[None] * (0.008 * (1 - np.cos(t_)))[:, None]
            )
            bow.append(_ribbon(loop, None, 0.9 * spec["tie"], None, 0.0, up=True, closed=True))
            u_ = np.linspace(0, 1, 14)  # and two tails hanging over the trousers
            tail = (
                K[None]
                + sg * e[None] * (0.006 + 0.028 * u_)[:, None]
                + o[None] * (0.006 + 0.004 * np.sin(np.pi * u_))[:, None]
                - np.array([0, 0, 1.0])[None] * ((0.21 if sg > 0 else 0.18) * u_)[:, None]
            )
            tail = np.array([clear(q, 0.004) for q in tail])
            bow.append(_ribbon(tail, np.repeat(o[None], len(tail), 0), 0.9 * spec["tie"], clear, 0.003))
        t_ = np.linspace(0, 2 * np.pi, 17)[:-1]  # the knot
        knot = K[None] + e[None] * (0.011 * np.cos(t_))[:, None] + o[None] * (0.008 + 0.006 * np.sin(t_))[:, None]
        bow.append(_ribbon(knot, None, 1.1 * spec["tie"], None, 0.0, up=True, closed=True))
        bv, bf, off_ = [], [], 0
        for v_, f_ in bow:
            bv.append(v_)
            bf.append(f_ + off_)
            off_ += len(v_)
        parts.append(("apron_bow", np.concatenate(bv), np.concatenate(bf)))
    tile, bright = FABRICS[spec["scan"]]
    d_ = os.path.join(FABRIC, spec["scan"])
    from .garment_surface import _body_triangles, _Surface
    from .garments import _neighbours

    Fb = _body_triangles()
    support = _Surface(np.round(Vs, 9), Fb[~arm_s[Fb].any(1)], compiled=False)
    for name, V_, F_ in parts:
        # Transfer weights from the closest skin triangle, excluding arms. Smooth across the cloth to
        # avoid seams where the closest point switches between the belly and the thigh.
        # The centreline is often exactly between thighs. Resolve the support at nanometre
        # precision and average ties so tensor reduction noise cannot switch a vertex to the other leg.
        tri, bc, _, sq = support.candidates(np.round(V_, 9))
        i, j = np.nonzero(sq <= (np.sqrt(sq.min(1))[:, None] + 1e-9) ** 2)
        Wn = np.zeros((len(V_), Ws.shape[1]))
        np.add.at(Wn, i, (Ws[tri[i, j]] * bc[i, j, :, None]).sum(1))
        Wn /= np.bincount(i)[:, None]
        neighbourhood = _neighbours(F_, len(V_))
        for _ in range(spec.get("w_smooth", 0)):
            Wn = 0.5 * (Wn + neighbourhood @ Wn)
        Wn[:, armc] = 0.0
        keep = np.zeros(Wn.shape[1], bool)
        keep[list(h.kept)] = True
        Wn[:, ~keep] = 0.0  # only the bones the skin is bound to (Human.kept)
        Wn[Wn < 1e-3] = 0.0
        empty = Wn.sum(1) <= 0
        Wn[empty, lab.index("spine03")] = 1.0
        Wn /= np.maximum(Wn.sum(1, keepdims=True), 1e-9)
        uv = np.stack([V_[:, 0], V_[:, 2]], 1) / tile
        if name != "apron":
            # Joined sides instead of coincident flipped faces, whose normals cancel in smooth shading.
            size = len(V_)
            norm = vertex_normals(V_, F_)
            V_ = np.concatenate([V_ + 0.0006 * norm, V_ - 0.0006 * norm])
            edges = np.concatenate([F_[:, [0, 1]], F_[:, [1, 2]], F_[:, [2, 0]]])
            _, first, counts = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
            a, b = edges[first[counts == 1]].T
            F_ = np.vstack([F_, F_[:, ::-1] + size, np.c_[b, a, b + size], np.c_[a, a + size, b + size]])
            Wn = np.tile(Wn, (2, 1))
            u = np.arange(size) // 2 * 0.012
            uv = np.tile(np.c_[u, np.arange(size) % 2 * 0.022] / tile, (2, 1))
        tint = spec["tint"]
        look = dict(
            kind="cloth",
            diffuse=os.path.join(d_, "diff.jpg"),
            normal=os.path.join(d_, "nor.jpg"),
            rough_map=os.path.join(d_, "rough.jpg"),
            uv_scale=1.0,
            sat=0.0,
            gain=round(1.0 / bright, 3),
            tint=tuple(tint),
            rough_gain=(0.7, 0.25),
            sheen=0.35,
            sheen_rough=0.45,
            normal_strength=0.9,
        )
        h.parts.append(dict(name=name, V=V_, F=F_, UV=uv[F_], W=Wn, look=look))


def _even_hem(h, name, band=0.03, depth=0.05, bins=24):
    """An even hem on the legs of the baby's suit. The trouser hem scaled down to the baby hung a 2.5 cm tongue at the
    back of each ankle (a ragged edge in the close-up). Per leg, the hem's fold line (the lowest point of the leg in each of `bins`
    directions round it) is brought to a plane fitted to its upper two thirds; the cloth above moves with it, fading out over `band`
    (the turned-up facing inside moves with the fold). Look only."""
    part = next((p for p in h.parts if p["name"] == name), None)
    if part is None:
        return
    V = np.asarray(part["V"], float).copy()
    used = np.unique(np.asarray(part["F"]))
    zmin = V[used, 2].min()
    for side in (1.0, -1.0):
        leg = used[(np.sign(V[used, 0]) == side) & (V[used, 2] < zmin + depth + band)]
        bot = leg[V[leg, 2] < zmin + depth]
        if len(bot) < 3 * bins:
            continue
        c = V[bot, :2].mean(0)
        b_of = lambda idx: (
            (((np.arctan2(V[idx, 1] - c[1], V[idx, 0] - c[0]) + np.pi) / (2 * np.pi) * bins).astype(int)) % bins
        )
        bb = b_of(bot)
        fold = np.full(bins, np.nan)
        for k in range(bins):
            if (bb == k).any():
                fold[k] = V[bot[bb == k], 2].min()
        ok = ~np.isnan(fold)
        ang = (np.arange(bins) + 0.5) / bins * 2 * np.pi - np.pi
        xy = np.c_[np.cos(ang), np.sin(ang)]
        top = ok & (fold >= np.nanquantile(fold, 0.33))
        A = np.c_[np.ones(top.sum()), xy[top]]
        coef = np.linalg.lstsq(A, fold[top], rcond=None)[0]
        dz = np.where(ok, coef[0] + xy @ coef[1:] - fold, 0.0)
        dz = np.maximum(dz, 0.0)  # only raise what hangs below the line
        bl = b_of(leg)
        above = V[leg, 2] - np.where(ok[bl], fold[bl], V[leg, 2])
        w = np.clip(1.0 - above / band, 0.0, 1.0)
        V[leg, 2] += dz[bl] * w
        # the turned-up facing inside the hem (normals towards the leg's axis) showed as a small flap at the edge: 1.5 mm further in
        from .garments import vertex_normals

        N = vertex_normals(V, np.asarray(part["F"]))[bot]
        rad = np.c_[V[bot, :2] - c, np.zeros(len(bot))]
        rad /= np.linalg.norm(rad, axis=1, keepdims=True) + 1e-9
        inner = bot[(N * rad).sum(1) < -0.3]
        V[inner] -= rad[(N * rad).sum(1) < -0.3] * 0.0015
    part["V"] = V


SELF_VERSION = 5  # version of the member self-collision table (self_contact_table); 2: one block of each overlapping pair dropped, by class
#                       priority; 5: the block is cut face by face until it clears (dropped only when it cannot be cut clear)


def make_member(role, prefix, outfit=None, variant=None, look=None, opening=None, *, fit=False, **shape):
    """A household member ready for the model builder: Human with its contact shapes installed (fitted shapes from
    src/robocare/resident/data/contact_shapes_bodies.json (row <quantized hash>); a body without published shapes raises UnpublishedBody:
    `python -m robocare.resident.household fit <role>` fits it with the S01 method and publishes the row). Pass it with the other humans to robocare.physics.model.build, then member_stepper / member_body."""
    from . import contact_body

    if not prefix or prefix == "p_":
        raise ValueError("a member needs its own prefix (p_ is the room's main resident)")
    if look is None and opening:  # the look of the opening (expression and gaze)
        look = opening_look(role, opening)
    h = member_human(role, prefix, outfit=outfit, variant=variant, look=look, **shape)
    h.allow_contact_fit = fit  # fit only when explicitly requested for this body
    h._rest_finger_k = (
        MEMBER_FINGER_K  # a new opening settles with the resting-hand finger tone (a record replaces it with its own)
    )
    tab = contact_body._stored(h, "self_contact", SELF_VERSION)
    if tab is None and not fit:
        tab = _legacy_self_table(h)
    contact_body.PREFIX_CONTACT[prefix] = member_contact_cfg(tab)
    contact_body.install(h)
    if tab is None:
        contact_body._may_fit(h, "self_contact")  # a body without a published table: only `household fit` makes one
        tab = self_contact_table(h)
        contact_body._store(h, "self_contact", tab)
        contact_body.PREFIX_CONTACT[prefix] = member_contact_cfg(tab)  # proxies are written when the model is built
    h.self_contact = tab
    from . import handover

    handover.install_sites(h)  # hand sites palm / grasp / receive on the hand bodies (no mass, no contact)
    return h


SELF_LEGACY = (
    4  # published tables of this version (a drop list only) are used until the body is refitted (`household fit`)
)


def _legacy_self_table(h):
    """A published self-collision table of version SELF_LEGACY as a current one: every block on its drop list dropped, no cuts."""
    from . import contact_body

    old = contact_body._stored(h, "self_contact", SELF_LEGACY)
    if old is None:
        return None
    return dict(old, proxy={k: "drop" for k in old.get("drop", ())}, exclude={})


def member_contact_cfg(tab):
    """The member's "contact" table: body.yaml's contact parameters (solref, solimp), no internal blocks of the S01 fit, and the
    member's own self-collision table (self_contact_table; None: none): proxies {block: cut list | "drop"} (blocks overlapping a class
    they would meet in the rest pose or the seated pose, cut until they clear it) and exclusions {block: [classes it does not meet]}."""
    from .body import config

    c = copy.deepcopy(config().get("contact") or {})
    c["internal"] = []
    c["exclude"] = {k: list(v) for k, v in ((tab or {}).get("exclude") or {}).items()}
    c["proxy"] = {
        k: (v if isinstance(v, str) else [float(x) for x in v]) for k, v in ((tab or {}).get("proxy") or {}).items()
    }
    return c


SELF_CUT_MARGIN = (
    0.002  # a cut block clears the block it overlapped by this much (m), in both poses (the S01 table's 2 mm)
)
SELF_OVERLAP = 0.0005  # an overlap deeper than this (m) is resolved
SELF_CUT_ROUNDS = 400  # at most this many single-face cuts per body
SELF_CUT_KEEP = (
    0.5  # a cut leaving less than this share of a semi-axis (radius) prefers not meeting that class (a variant bit)
)


def _self_candidates(pairs, body_id, capsule, state):
    """Screen distances using centres and extents from the same pose.

    A rest sphere can expand into a full-sized seated surface and vice versa. All cuts stay in the
    original oriented box. A capsule can only shorten and shrink.
    """
    i = np.asarray([a for a, _, _ in pairs], dtype=int)
    j = np.asarray([b for _, b, _ in pairs], dtype=int)
    centres = state["xpos"][body_id] + np.einsum("gij,gj->gi", state["xmat"][body_id], state["pos"])
    size = state["size"]
    radius = np.where(capsule, size[:, 0] + size[:, 1], np.linalg.norm(size, axis=1))
    close = np.linalg.norm(centres[i] - centres[j], axis=1) <= radius[i] + radius[j] + SELF_CUT_MARGIN
    return [pairs[k] for k in np.flatnonzero(close)]


def self_contact_table(h):
    """Self-collision proxies of this body: blocks that already overlap a block of a class they would collide with (contact_body
    self-collision rules) in the rest pose or in the seated fitting pose (contact_body.SIT_FIT_POSES[0], seated set blended in).
    For each overlapping pair one block (the lower class in KEEP; on the hand layer of a two-layer class always the hand side) is cut
    face by face (the face whose cut clears the pair best, as contact_body.cut_prim / proxies) until the pair is SELF_CUT_MARGIN apart in
    both poses. Deep cuts may instead exclude a specific contact class, or drop just the proxy when no variant bit is free.
    The table records proxy cuts, exclusions, dropped proxy names and each initial maximum overlap in mm. Measured on the
    collision shapes with mj_geomDistance in a model holding only this body."""
    from scipy.spatial.transform import Rotation as _R

    from robocare.physics.model import build

    from . import contact_body
    from .body import Body

    prev = contact_body.PREFIX_CONTACT.get(h.prefix)
    contact_body.PREFIX_CONTACT[h.prefix] = member_contact_cfg(None)
    keep = dict(_bodies())
    try:
        model, data = build(dict(assets="", world=""), [h])
        mujoco.mj_forward(model, data)
        h.bind(model, data)
        b = Body(model, data, human=h, posture="rest")
        gs = contact_body.geoms_of(model, h.prefix)
        tag = h.prefix + "col_"
        names = {g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)[len(tag) :] for g in gs}
        cls = {g: contact_body.self3_class(bone) for g, bone in gs.items()}
        cap = model.geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE)
        # the seated fitting pose for the trunk and legs only (its arm angles put an adult's hands on the thighs; on other bodies the
        # hands would sink into thighs and belly and be cut for the wrong reason)
        sit = {
            k: v
            for k, v in contact_body.SIT_FIT_POSES[0][1].items()
            if not k.startswith(("upperarm", "lowerarm", "wrist"))
        }
        states = []
        for pose in ({}, sit):
            h.reset_pose()
            if pose:
                h.set_pose(pose)
            b.update_shape(force=True)
            mujoco.mj_forward(model, data)
            states.append(
                dict(
                    pos=model.geom_pos.copy(),
                    quat=model.geom_quat.copy(),
                    size=model.geom_size.copy(),
                    xpos=data.xpos.copy(),
                    xmat=data.xmat.copy().reshape(-1, 3, 3),
                )
            )
        h.reset_pose()
        G = sorted(gs)
        pairs = []
        for i, a in enumerate(G):
            for c in G[i + 1 :]:
                layer = contact_body.self3_layer(cls[a], cls[c])
                ba, bc = model.geom_bodyid[a], model.geom_bodyid[c]
                if layer is None or ba == bc or model.body_parentid[ba] == bc or model.body_parentid[bc] == ba:
                    continue
                pairs.append((a, c, layer))
        two = {g: (cls[g] or "").split(".")[0] in contact_body.TWO_LAYER for g in G}
        cut, drop, worst = {}, set(), {}
        ft = np.zeros(6)

        def uses_proxy(g, layer):
            return not (
                layer == "orig" and two[g]
            )  # on the hand layer the two-layer side meets with its original block

        def place(g, st, proxy):
            pos, size = st["pos"][g], st["size"][g]
            if proxy and g in cut:
                p2, s2 = contact_body.cut_geom(pos, st["quat"][g], size, cap[g], cut[g])
                pos, size = p2[0], s2[0]
            model.geom_pos[g], model.geom_size[g] = pos, size
            model.geom_rbound[g] = size[0] + size[1] if cap[g] else size.max()
            bd = model.geom_bodyid[g]
            data.geom_xpos[g] = st["xpos"][bd] + st["xmat"][bd] @ pos
            data.geom_xmat[g] = (st["xmat"][bd] @ _R.from_quat(st["quat"][g], scalar_first=True).as_matrix()).ravel()

        def dist(a, c, layer, st):
            place(a, st, uses_proxy(a, layer))
            place(c, st, uses_proxy(c, layer))
            return mujoco.mj_geomDistance(model, data, a, c, 0.05, ft)

        excl = {}  # block -> base classes it does not meet (contact "exclude", a variant bit)

        def live(a, c, layer):
            if any(g in drop and uses_proxy(g, layer) for g in (a, c)):
                return False
            return layer == "orig" or not (cls[c] in excl.get(a, ()) or cls[a] in excl.get(c, ()))

        def mirror(k):
            return k[:-1] + {"L": "R", "R": "L"}[k[-1]] if k[-2:] in (".L", ".R") else k

        def combos():
            """The (class key, excluded classes) variants in use, each counted with its mirror image (the two sides stay alike)."""
            out = set()
            for g, e in excl.items():
                k = contact_body.self3_keys(cls[g])[1]
                out |= {(k, frozenset(e)), (mirror(k), frozenset(mirror(x) for x in e))}
            return out

        for st in states:
            st["pairs"] = _self_candidates(pairs, model.geom_bodyid, cap, st)
            st["distances"] = {}

        need = {}  # pair -> victim (fixed when the pair is first found overlapping)
        at_rest = set()  # pairs that overlap in the rest pose
        for _ in range(SELF_CUT_ROUNDS):
            worst_pair = None
            for st in states:
                for a, c, layer in st["pairs"]:
                    if not live(a, c, layer):
                        continue
                    key = (a, c, layer)
                    # Only one face of one block changes per round. Reuse a
                    # distance while both blocks retain the same cuts.
                    pair = (key, tuple(cut.get(a, ())), tuple(cut.get(c, ())))
                    if pair not in st["distances"]:
                        st["distances"][pair] = dist(a, c, layer, st)
                    dd = st["distances"][pair]
                    if key not in need:
                        if dd >= -SELF_OVERLAP:
                            continue
                        if st is states[0]:
                            at_rest.add(key)
                        if layer == "orig":
                            v = c if two[a] else a
                        else:
                            ka, kc = _keep_rank(names[a]), _keep_rank(names[c])
                            v = (
                                a
                                if (ka, names[a].endswith(".R"), names[a]) > (kc, names[c].endswith(".R"), names[c])
                                else c
                            )
                        need[key] = v
                        worst[names[v]] = min(worst.get(names[v], 0.0), dd)
                    if dd < SELF_CUT_MARGIN and (worst_pair is None or dd < worst_pair[0]):
                        worst_pair = (dd, key, st)
            if worst_pair is None:
                break
            dd, (a, c, layer), st = worst_pair
            v = need[(a, c, layer)]
            step = SELF_CUT_MARGIN - dd + 1e-4
            base_cut = cut.get(v, np.zeros(6))
            best = None
            for f in range(3 if cap[v] else 6):
                trial = base_cut.copy()
                trial[f] += step
                cut[v] = trial
                d2 = dist(a, c, layer, st)
                if best is None or d2 > best[0]:
                    best = (d2, trial)
            cut[v] = best[1]
            _, s2 = contact_body.cut_geom(st["pos"][v], st["quat"][v], st["size"][v], cap[v], cut[v])
            n_ax = 1 if cap[v] else 3
            # a cut that takes away more than half of a semi-axis (radius) leaves a stick: rather not meet that class, when possible,
            # if the two only overlap in the seated pose (flexion contacts next to a joint, which the joint limits hold: the thighs
            # against the belly). Blocks that overlap standing (the upper arm against the side of the chest) keep a cut proxy.
            deep = (s2[0][:n_ax] < SELF_CUT_KEEP * st["size"][v][:n_ax]).any() and (a, c, layer) not in at_rest
            if best[0] < dd + 2e-4 or deep or (s2[0][:n_ax] <= contact_body.PROXY_MIN + 1e-9).any():
                # cut down to nothing, or no face clears it: the block stops meeting the other block's class (as the S01 table's
                # exclusions: a variant bit, two in all), or, with no variant bit left, takes no part in proxy-layer self-collision
                cut[v] = base_cut
                other = c if v == a else a
                excl.setdefault(v, set()).add(cls[other])
                if layer == "orig" or len(combos()) > len(contact_body.SELF3_VARIANT_BITS):
                    excl[v].discard(cls[other])
                    if not excl[v]:
                        excl.pop(v)
                    if deep and best[0] >= dd + 2e-4 and not (s2[0][:n_ax] <= contact_body.PROXY_MIN + 1e-9).any():
                        cut[v] = best[1]  # no variant bit: the deep cut it is
                        continue
                    drop.add(v)
                    cut.pop(v, None)
                    excl.pop(v, None)
                elif not base_cut.any():
                    cut.pop(v, None)
        else:
            raise RuntimeError(f"self_contact_table: overlaps left after {SELF_CUT_ROUNDS} cuts")
    finally:
        _bodies().clear()
        _bodies().update(keep)
        if prev is None:
            contact_body.PREFIX_CONTACT.pop(h.prefix, None)
        else:
            contact_body.PREFIX_CONTACT[h.prefix] = prev
    # Five decimal places can turn a resolved 2 mm gap back into an overlap with the clearance margin.
    proxy = {names[g]: [round(float(x), 8) for x in (cut[g][:3] if cap[g] else cut[g])] for g in cut}
    proxy.update({names[g]: "drop" for g in drop})
    exclude = {names[g]: sorted(e) for g, e in sorted(excl.items(), key=lambda kv: names[kv[0]])}
    return dict(
        version=SELF_VERSION,
        proxy=dict(sorted(proxy.items())),
        exclude=exclude,
        drop=sorted(names[g] for g in drop),
        worst_mm={k: round(v * 1000, 1) for k, v in sorted(worst.items())},
    )


KEEP = ("chest", "pelvis", "head", "leg", "uarm", "hand", "f5", "f4", "f3", "f2", "f1")


def _keep_rank(block):
    from . import contact_body

    bone = block.rsplit("_", 1)[0]
    c = (contact_body.self3_class(bone) or "chest").split(".")[0]
    return KEEP.index(c) if c in KEEP else len(KEEP)


def _bodies():
    from . import body as _b

    return _b._BODIES


# ---------------------------------------------------------------------------------------------------------------------------------
# The physical body of a member
S01_MASS_KG, S01_STATURE_M = 70.0, 1.676  # the S01 resident, whose body.yaml tone values are per person of this size
G = 9.81
STAND_TONE_MARGIN = (
    4.0  # standing and upright kneeling: each joint of the stance chain this many times its own toppling
)
#                               stiffness m*g*h (Winter et al. 1998, J Neurophysiol 80:1211: quiet standing needs an ankle stiffness above m*g*h; a
#                               passive chain of ankle, knee and hip buckled at the knee in the small scene with 1.5 and 3, held with 4)


def stature(h):
    V = [p["V"] for p in h.parts if p["name"] == "skin"][0][: len(h.V)]
    return float(V[:, 2].max() - V[:, 2].min())


def tone_scale(h):
    """Joint tone relative to the S01 resident: passive stiffness that holds a posture against gravity scales as mass x length
    (the gravitational torque of a segment m*g*l per radian), so body.yaml's tone is scaled by (m / 70 kg) x (stature / 1.676 m)."""
    return float(h.member["mass_kg"] / S01_MASS_KG * stature(h) / S01_STATURE_M)


def posture_tone(h, posture):
    """{bone: N*m/rad before tone_scale} for joints the posture holds actively (body.yaml posture_tone, by posture name).
    Sitting (on a chair, a sofa, a lap): the hips at body.yaml's sitting value. Standing and upright kneeling: each joint of the
    stance leg STAND_TONE_MARGIN x the toppling stiffness of the mass above it (mass x g x height of that mass's centre above the
    joint, shared by two legs; segment shares and heights from de Leva 1996: whole body centre at 0.55 x stature, above the knee
    0.85 of the mass with its centre 0.30 x stature above the knee, above the hip 0.62 of the mass 0.20 x stature above the hip)."""
    from .body import config

    ts = tone_scale(h)
    m, H = h.member["mass_kg"], stature(h)
    sit = (config().get("posture_tone") or {}).get("edge") or {"upperleg01": 400}
    if posture in ("m_sit", "m_lap", "m_sit_sofa"):
        return dict(sit)
    if posture == "m_stand":
        k = {
            "foot": m * G * 0.55 * H / 2,
            "lowerleg01": 0.85 * m * G * 0.30 * H / 2,
            "upperleg01": 0.62 * m * G * 0.20 * H / 2,
        }
        return {b: max(STAND_TONE_MARGIN * v / ts, float(sit.get(b, 0))) for b, v in k.items()}
    if posture == "m_kneel":
        k = {"lowerleg01": 0.85 * m * G * 0.33 * H / 2, "upperleg01": 0.62 * m * G * 0.20 * H / 2}
        return {b: max(STAND_TONE_MARGIN * v / ts, float(sit.get(b, 0))) for b, v in k.items()}
    legs = getattr(h, "_hold_legs", None)
    if posture == "m_lie" and legs and legs is not True and "upperleg01" in legs:
        # a supine infant holding its legs up and flexed (household_poses.INFANT_LEGS): the hip and knee STAND_TONE_MARGIN x the
        # gravitational torque of the leg held out horizontally (de Leva 1996 segment masses and centres: thigh 0.1416 of the mass
        # at 0.105 x stature from the hip, shank 0.0433 at 0.353, foot 0.0137 at 0.52; below the knee 0.0433 at 0.108, 0.0137 at 0.27)
        k = {
            "upperleg01": m * G * (0.1416 * 0.105 + 0.0433 * 0.353 + 0.0137 * 0.52) * H,
            "lowerleg01": m * G * (0.0433 * 0.108 + 0.0137 * 0.27) * H,
        }
        return {b: STAND_TONE_MARGIN * v / ts for b, v in k.items()}
    return {}


def member_cfg(model, h, posture):
    """body.yaml with this member's mass, segment split and posture tone."""
    from . import contact_body
    from .body import _geom_volume_samples, _match, bone_seed, config

    r = ROLES[h.role]
    cfg = copy.deepcopy(config())
    cfg["mass_kg"] = float(h.member["mass_kg"])
    cfg["posture_offsets"] = {}
    cfg["posture_tone"] = dict(cfg.get("posture_tone") or {}, **{posture: posture_tone(h, posture)})
    segs = cfg["segments"]
    for s in segs.values():  # body.yaml's limb centres of mass are adult male data: not for these bodies
        s.pop("com", None)
    if r["segments"] in DE_LEVA:
        for k, v in DE_LEVA[r["segments"]].items():
            segs[k]["fraction"] = v
    else:
        # head-neck share from the volume of the body's own collision shapes (uniform density: it carries the child's or infant's own
        # head size), every other segment from de Leva 1996 (by sex), scaled to fill the rest
        P = h.prefix
        by_body = {}
        for g in contact_body.geoms_of(model, P):
            by_body.setdefault(int(model.geom_bodyid[g]), []).append(g)
        vol = {
            model.body(b).name[len(P) :]: _geom_volume_samples(model, gs, seed=bone_seed(model.body(b).name[len(P) :]))[
                1
            ]
            for b, gs in by_body.items()
        }
        total = sum(vol.values())
        head = sum(v for n, v in vol.items() if _match(n, segs["head_neck"]["bones"])) / total
        base = DE_LEVA[ROLES[h.role]["sex"]]
        rest = sum(v * (2 if segs[k].get("per_side") else 1) for k, v in base.items() if k != "head_neck")
        for k, v in base.items():
            segs[k]["fraction"] = head if k == "head_neck" else v * (1.0 - head) / rest
    h.segment_fractions = {k: s["fraction"] for k, s in segs.items()}
    return cfg


# collision bits between people (see person_bits): bit 0 is the room's default bit; bit 31 is free in the room and in the self-collision
# tables (contact_body.SELF3_BITS uses 4-22 and 24-30, the room 0-3 and 23)
PERSON_BIT = 31


def _int32(x):
    return int(np.array(x & 0xFFFFFFFF, np.uint32).astype(np.int32))


def person_bits(model, prefix, slot):
    """Let this member's body collide with the other people. The main resident's blocks meet everything through conaffinity bit 0
    (contype 0 + self-collision class bits). Member slot 0 takes contype bit 0 (it meets the resident and the room through its own
    contype) and drops bit 0 from conaffinity (so its own blocks do not meet each other through it), plus contype PERSON_BIT; slot
    1 does the same with conaffinity PERSON_BIT instead, which pairs it with slot 0. Self-collision bits are unchanged.
    Returns the number of blocks changed."""
    from . import contact_body

    n = 0
    for g in contact_body.geoms_of(model, prefix):
        if not (int(model.geom_conaffinity[g]) & 1):
            continue  # internal blocks meet nothing
        ct = (int(model.geom_contype[g]) & 0xFFFFFFFF) | 1 | ((1 << PERSON_BIT) if slot == 0 else 0)
        ca = (int(model.geom_conaffinity[g]) & 0xFFFFFFFF & ~1) | ((1 << PERSON_BIT) if slot == 1 else 0)
        model.geom_contype[g] = _int32(ct)  # bit 31 is the sign bit of MuJoCo's int masks
        model.geom_conaffinity[g] = _int32(ca)
        n += 1
    return n


FINGER_ARMATURE_FLOOR = (
    2e-4  # kg m^2: body.yaml's finger armature (0.0002), as a floor on every finger and metacarpal joint of a member
)
MEMBER_FINGER_K = (
    1.0  # N*m/rad at the old person's size (x tone_scale): finger and metacarpal tone floor of every member hand (S05)
)


def member_body(model, data, h, posture, slot=0):
    """The member as a dynamic body (robocare.resident.body.Body) in a built model: mass, segment split, tone scaled to the member,
    posture tone, the member's own contact table, collision with the other people (person_bits, slot 0 or 1). posture names the
    opening (m_stand, m_sit, m_sit_sofa, m_kneel, m_lie, m_lap). The S01 resident's registration (body.body_of) is left as it was."""
    from . import contact_body
    from .body import Body

    if h.prefix not in contact_body.PREFIX_CONTACT:
        contact_body.PREFIX_CONTACT[h.prefix] = member_contact_cfg(getattr(h, "self_contact", None))
    if not hasattr(h, "model") or h.model is not model:
        h.bind(model, data)
    cfg = member_cfg(model, h, posture)
    keep = dict(_bodies())
    try:
        b = Body(model, data, human=h, posture=posture, tone_scale=tone_scale(h), cfg=cfg)
    finally:
        _bodies().clear()
        _bodies().update(keep)
    # light bodies get armature floors: a child's phalanges weigh 1-3 g, an infant's 0.3-0.6 g; with the S01 armature of the
    # finger joints the hand resting on a thigh diverged (BADQACC in the finger joints)
    for name, qi, di, k in b.hinges:
        if name.startswith(("finger", "metacarpal")):
            model.dof_armature[di] = np.maximum(model.dof_armature[di], FINGER_ARMATURE_FLOOR)
    # S05: a resting hand holds its finger pose under light contact - every finger and metacarpal joint gets a tone floor
    # towards its posed angle (a hand on a soft mattress or on the member's own thigh crept 1.3 deg over 5 s at the passive tone).
    # Openings settled with it record it ("rest_finger_k"); records without that key replay without it
    rfk = getattr(h, "_rest_finger_k", None)
    if rfk:
        new = []
        for name, qi, di, k in b.hinges:
            if name.startswith(("finger", "metacarpal")):
                k = np.maximum(np.asarray(k, float), rfk * tone_scale(h))
                model.jnt_stiffness[model.dof_jntid[di]] = k
            new.append((name, qi, di, k))
        b.hinges = new
    # a receiving member (household_poses.RECEIVE, record "receive"): active tone on the receiving arm, its joints keep their posed
    # spring zero while the opening settles (household_poses.rezero_names reads extra_hold)
    sides = getattr(h, "_hold", None) or ([h._receive] if getattr(h, "_receive", None) else [])
    carry = getattr(h, "_carry_arms", None) or []
    if sides or carry:
        from . import handover
        from .household_poses import CARRY_FINGER_K, CARRY_K

        b.extra_hold = []
        for side in sides:
            handover.hold_arm(model, data, b, side, scale=tone_scale(h), finger_k=getattr(h, "_finger_k", None))
            b.extra_hold += handover.hold_bones(side)
        for side in carry:  # an arm carrying a person (household_poses.CARRY_K x the holding tone)
            handover.hold_arm(model, data, b, side, scale=CARRY_K * tone_scale(h), finger_k=CARRY_FINGER_K)
            b.extra_hold += handover.hold_bones(side)
        if carry:
            # standing with a load held high (an 8 kg infant at her chest) is a taller, heavier inverted pendulum: her ankles, knees,
            # hips and trunk take CARRY_LEG_K x their tone (at 1x she toppled forwards over her toes with the baby once released)
            from .household_poses import CARRY_LEG_K

            new = []
            for name, qi, di, k in b.hinges:
                if name.startswith(("foot", "lowerleg01", "upperleg01", "spine", "neck01")):
                    k = np.asarray(k, float) * CARRY_LEG_K
                    model.jnt_stiffness[model.dof_jntid[di]] = k
                new.append((name, qi, di, k))
            b.hinges = new
            mujoco.mj_forward(model, data)
            b._damping()
    legs = getattr(
        h, "_hold_legs", None
    )  # crossed legs keep their posed knee and ankle zeros (floor_cross_sofa: a shin slid
    if legs:  # out); a supine infant its hips too (household_poses.INFANT_LEGS)
        b.extra_hold = list(getattr(b, "extra_hold", [])) + (["lowerleg01", "foot"] if legs is True else list(legs))
    # every collision block follows its own geom_pos / geom_quat (the seated blend moves them at run time); the compiler's "same frame
    # as the body" shortcut on some of them made a rebuilt opening place those blocks differently from the scene it was settled in
    if hasattr(model, "geom_sameframe"):
        for g in contact_body.geoms_of(model, h.prefix):
            model.geom_sameframe[g] = 0
    mujoco.mj_forward(model, data)  # the mass matrix with the new armature, for the damping
    b._damping()
    b.member, b.slot = h.member, slot
    # slot None: this member is the room's graded main resident (S06's infant, S05's child): its blocks keep the resident's
    # collision bits, which already meet both member slots
    b.n_person_bits = person_bits(model, h.prefix, slot) if slot is not None else 0
    q, v = data.qpos.copy(), data.qvel.copy()
    # mj_setConst recomputes the compiler's "same frame" shortcut from the current geom poses; blocks moved at run time (the seated
    # blends of every person in the model, set to 0 by Body) must keep 0, or a changed geom_quat / geom_pos is ignored
    sf = model.geom_sameframe.copy() if hasattr(model, "geom_sameframe") else None
    from robocare.physics import drag  # re-masks the air-drag rows setConst recomputes

    drag.set_const(model, data)  # collision masks changed after Body's own setConst
    if sf is not None:
        model.geom_sameframe[:] = np.where(sf == 0, 0, model.geom_sameframe)
    data.qpos[:], data.qvel[:] = q, v
    mujoco.mj_forward(model, data)
    return b


def member_stepper(model, data, members):
    """members: [(human, posture), ...] (at most two). Builds each member's Body (slots in order) and returns fn(): call it after
    every physics step (as resident_stepper's function); fn.bodies = {prefix: Body}. The physics step itself is the room's
    (robocare.physics.step.step); the members add nothing before it: they do not act."""
    if len(members) > 2:
        raise ValueError("at most two household members besides the main resident")
    bodies = {}
    for slot, (h, posture) in enumerate(members):
        bodies[h.prefix] = member_body(model, data, h, posture, slot=slot)
    order = list(bodies.values())

    def fn():
        for b in order:
            b.step()

    fn.bodies = bodies
    return fn


class MemberPort:
    """Physical state and draw geometry for one household member."""

    def __init__(self, name, model, data, human, body, posture):
        from .person import Resident

        self.name, self.prefix, self.role = name, human.prefix, human.role
        self.R = Resident(model, data, human, body, posture)

    def after_physics(self):
        self.R.after_physics()

    def capture_state(self):
        return dict(self.R.body._w)

    def restore_state(self, state):
        self.R.body.update_shape(force=True, saved=state)

    def state(self):
        return dict(self.R.state(), role=self.role)

    @property
    def human(self):
        return self.R.h


def refit_feet(role, more=4, verbose=True):
    """Improve the published foot blocks of a member (the adult man's feet fitted to 10.8 mm p98, over the 10 mm limit of
    contact_body.LIMIT_M): start from the published foot.L blocks, add up to `more` ellipsoids on the largest uncovered patch (the
    S01 fit's own extra step, contact_body.fit) while the foot's p98 is above 0.8 x the limit, optimise again with the neighbours'
    skin (its second pass), mirror to foot.R and store the trial rest set in the user cache. The blocks of every other bone, the
    seated set, the palm pads and the self-collision table are unchanged (the new blocks are appended after the old indices).
    The member's openings must be made again afterwards (its feet changed)."""
    from . import contact_body

    h = member_human(role, "m_")
    h.allow_contact_fit = True
    stored = contact_body._stored(h, "rest", contact_body.VERSION)["bones"]

    def absolute(name, ps):
        hd = h.heads[h.idx(name)]
        return [
            contact_body._as_np(dict(q, **{k: (np.asarray(q[k]) + hd).tolist() for k in ("a", "b", "c") if k in q}))
            for q in ps
        ]

    absb = {n: absolute(n, ps) for n, ps in stored.items()}
    skin = contact_body.skin_surface(h)
    tree = contact_body._SkinTree(skin["V"], skin["F"], skin["N"])
    dom, used, V, N = skin["W"].argmax(1), skin["used"], skin["V"], skin["N"]
    name = "foot.L"
    sel = np.intersect1d(np.nonzero(dom == h.idx(name))[0], used)
    Vb = V[sel]
    lo, hi = Vb.min(0) - 0.08, Vb.max(0) + 0.08
    fixed = [p for n, ps in absb.items() if not n.startswith("foot.") for p in ps if contact_body._near(p, lo, hi)]
    prims = absb[name]
    kinds = ["c" if q["type"] == "capsule" else "e" for q in prims]
    prims, sd = contact_body._optimize(prims, kinds, Vb, tree, fixed)
    limit = contact_body.LIMIT_M["feet"]
    log = [round(float(np.percentile(np.abs(sd), 98)) * 1000, 2)]
    for _ in range(more):
        if np.percentile(np.abs(sd), 98) <= 0.8 * limit:
            break
        worst = int(np.argmax(sd))
        dist = np.linalg.norm(Vb - Vb[worst], axis=1)
        patch = (dist < 0.05) & (sd > 0.4 * limit)
        if patch.sum() < 12:
            patch = dist <= np.sort(dist)[min(11, len(dist) - 1)]
        prims.append(contact_body._patch_init(Vb[patch], N[sel][patch]))
        kinds.append("e")
        prims, sd = contact_body._optimize(prims, kinds, Vb, tree, fixed)
        log.append(round(float(np.percentile(np.abs(sd), 98)) * 1000, 2))
    lo2, hi2 = Vb.min(0) - 0.04, Vb.max(0) + 0.04
    box = used[((V[used] >= lo2) & (V[used] <= hi2)).all(1)]
    fixed2 = [
        p
        for n, ps in absb.items()
        if not n.startswith("foot.")
        for p in ps
        if contact_body._near(p, lo2 - 0.04, hi2 + 0.04)
    ]
    prims, sd2 = contact_body._optimize(prims, kinds, V[box], tree, fixed2, rounds=2)
    log.append(round(float(np.percentile(np.abs(sd2[np.isin(box, sel)]), 98)) * 1000, 2))
    out = dict(stored)
    for nm, ps in (("foot.L", prims), ("foot.R", [contact_body._mirror(q) for q in prims])):
        hd = h.heads[h.idx(nm)]
        rel = []
        for q in ps:
            q = contact_body._tolist(q)
            for k in ("a", "b", "c"):
                if k in q:
                    q[k] = (np.asarray(q[k]) - hd).tolist()
            rel.append(q)
        out[nm] = rel
    contact_body._store(h, "rest", dict(version=contact_body.VERSION, bones=out))
    if verbose:
        print("foot.L p98 (mm) by round:", log, "blocks", len(prims), flush=True)
    # The published row still wins on every normal build. Measure the trial blocks directly.
    rep, _ = contact_body.measure(h, bones=out)
    return {
        g: {
            k: (round(v * 1000, 1) if isinstance(v, float) and not k.endswith("frac_over") else v) for k, v in r.items()
        }
        for g, r in rep.items()
    }


def _main(argv=None):
    """python -m robocare.resident.household fit <role> ...: build each member, fitting and publishing its contact shapes where
    they are missing (src/robocare/resident/data/contact_shapes_bodies.json (row <quantized hash>)); prints the fit report."""
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["fit", "fitfeet"])
    ap.add_argument("roles", nargs="*")
    a = ap.parse_args(argv)
    from . import contact_body

    if a.cmd == "fitfeet":
        for role in a.roles:
            print(role, json.dumps(refit_feet(role)), flush=True)
        return
    for role in a.roles or list(ROLES):
        t0 = time.time()
        h = make_member(role, "m_", fit=True)
        print("  published row:", contact_body.publish_row(h), flush=True)
        rep, _ = contact_body.measure(h)
        print(
            role,
            contact_body._skin_qhash(h),
            f"{time.time() - t0:.0f} s",
            json.dumps(
                {
                    g: {
                        k: round(v * 1000, 1)
                        if isinstance(v, float) and k != "inside_frac_over" and k != "outside_frac_over"
                        else v
                        for k, v in r.items()
                    }
                    for g, r in rep.items()
                }
            ),
            flush=True,
        )
        print("  self-collision drops:", h.self_contact["drop"], flush=True)


if __name__ == "__main__":
    _main()
