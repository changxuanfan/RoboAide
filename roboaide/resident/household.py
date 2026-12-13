"""Household members: up to two more people in an opening besides the room's main resident.

Each member is a passive, fully physical body built exactly the S01 way (roboaide/resident/body_model.py, contact_body.py, body.py):
an Anny body with single-axis joints, tissue contact shapes fitted to the skin with the S01 method, muscle tone and joint limits from
body.yaml, scaled to the member's size. Members do not act; the framework reads their state and the contact forces on them.

    make_member(role, prefix, outfit=None, **shape)   -> Human with its published contact shapes installed (before building the model)
    member_body(model, data, human, posture)         -> roboaide.resident.body.Body for one member (mass, tone, segment split by age)
    member_stepper(model, data, members)             -> one callable stepping every member's Body after each physics step

Roles (body shape: Anny phenotype; age in years mapped with Anny's own morphological age table, data/shape_calibration):
    mother          woman, 45 y, 1.60 m, 56 kg       the mother (home cast: nursery S06 with the baby; kids' room S05 when a task needs her)
    child           boy, 8 y, 1.28 m, 25.5 kg
    baby            girl, 8 months, 0.69 m, 8.0 kg
Sources of the targets: WHO Child Growth Standards (length/height-for-age, weight-for-age and head circumference-for-age medians:
girls 8 months 68.7 cm, 7.9 kg, 43.0 cm; WHO 2007 reference boys 8 years 127.3 cm, 25.4 kg); adults: Report on Chinese residents'
chronic diseases and nutrition 2020 (mean height of adults 18-44: men 169.7 cm, women 158.0 cm), rounded to a plausible individual.
The measured values of the built bodies are in ROSTER (tests/unit/resident/test_household.py measures them again).
"""
import copy
import json
import os

import mujoco
import numpy as np

from roboaide import paths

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
# BABY_HEAD_SCALE and BABY_FAT were set so the morphed mesh measures 42.8 cm and 7.9 L (household.measure, tests).
BABY_HEAD_SCALE = 1.125
BABY_FAT = {"upperleg01": 0.276, "lowerleg01": 0.239, "foot": 0.092, "upperarm01": 0.258, "lowerarm01": 0.202, "wrist": 0.092,
              "root": 0.147, "spine05": 0.166, "spine03": 0.184, "spine01": 0.129, "neck01": 0.166, "clavicle": 0.092, "shoulder01": 0.129}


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
    V += (head_scale - 1.0) * Wf[:, hi:hi + 1] * (Vf - p0)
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
        D += f * Wf[:, i:i + 1] * r
    return V + D, heads, tails


# ---------------------------------------------------------------------------------------------------------------------------------
# Segment mass fractions. Adults: de Leva 1996 Table 4 (male and female columns, cut at joint centres, the same source as body.yaml,
# here without body.yaml's correction for men over 75): head-neck, upper / middle / lower trunk, upper arm, forearm, hand, thigh,
# shank, foot. Children and infants differ from adults mainly in the head (an 8-month-old's head is about 17% of body mass, an
# 8-year-old's about 10%: Schneider & Zernicke 1992 J Biomech 25:145 for infant limbs; Jensen 1989 J Biomech 22:529 for 4-20 years);
# for them (VOLUME) the head-neck share is the volume share of their own head and neck collision shapes (uniform density) and the
# other segments keep de Leva's proportions among themselves (member_cfg; h.segment_fractions records the result).
DE_LEVA = {
    "m": dict(head_neck=0.0694, upper_trunk=0.1596, middle_trunk=0.1633, lower_trunk=0.1117, upper_arm=0.0271, forearm=0.0162,
              hand=0.0061, thigh=0.1416, shank=0.0433, foot=0.0137),
    "f": dict(head_neck=0.0668, upper_trunk=0.1545, middle_trunk=0.2050, lower_trunk=0.1247, upper_arm=0.0255, forearm=0.0138,
              hand=0.0056, thigh=0.1478, shank=0.0481, foot=0.0129),
}
VOLUME = "volume"

# Role table. shape: Anny phenotype; years: for the record; mass_kg: the body's mass (Body); segments: DE_LEVA key or VOLUME;
# height_m, mass_kg: targets (the built body's measured stature is in ROSTER).
ROLES = {
    "mother": dict(years=45, sex="f", shape=dict(age=anny_age(45), gender=1.0, muscle=0.5, weight=1.0, height=0.436),
                          mass_kg=56.0, segments="f", rom="mother"),
    "child": dict(years=8, sex="m", shape=dict(age=anny_age(8), gender=0.0, muscle=0.5, weight=0.06, height=0.352),
                    mass_kg=25.5, segments=VOLUME, rom="child"),
    "baby": dict(years=0.667, sex="f", shape=dict(age=anny_age(0.667), gender=1.0, muscle=0.5, weight=1.0, height=0.365),
                       mass_kg=8.0, segments=VOLUME, morph="baby"),
}
MORPHS = {"baby": baby_morph}

# A child's own range of motion: joints.yaml holds the S01 resident's older-adult ranges and is never changed; a member's
# override (Human.rom_override / tendon_override, read by joints.bone_defs / extra_xml) widens the hips and knees to a healthy
# 8-year-old's. Reference values (approximate, healthy children): hip external rotation about 45 deg and internal rotation about
# 45-50 deg at ages 5-10 (Staheli et al. 1985, J Bone Joint Surg Am 67:39, lateral / medial hip rotation); hip abduction about 45-50 deg
# and hip flexion about 130 deg in children (Boone & Azen 1979, J Bone Joint Surg Am 61:756, male subjects 1-19 years); knee flexion
# about 145 deg at ages 2-8 (Soucie et al. 2011, Haemophilia 17:500). External rotation still narrows with hip flexion (hip_er,
# 80% at 90 deg as in joints.yaml), and the passive external / internal rotation resistance starts at 25 deg instead of 10.
CHILD_ROM = {"upperleg01": {"flex": [-16.8, 130.0], "abd": [-25.0, 48.0], "rot": [-45.0, 42.0]},
             "lowerleg01": {"flex": [-2.0, 145.0]}}
CHILD_TENDONS = {"hip_er{side}": {"joints": {"upperleg01{side}_rot": 1, "upperleg01{side}_flex": -0.1}, "range_deg": [-45.0, 3000]},
                 "hip_rot_er{side}": {"springlength_deg": [-3000, 25]},
                 "hip_rot_ir{side}": {"springlength_deg": [-3000, 25]}}
# The mother's knee: joints.yaml's 127.6 deg is older-adult flexion; healthy adults reach about 140 (Soucie et al. 2011, mean of
# 674 healthy subjects aged 2-69) and women kneeling back on their heels use the end of it: 145 deg
MOTHER_ROM = {"lowerleg01": {"flex": [-2.0, 145.0]}}
ROM = {"child": (CHILD_ROM, CHILD_TENDONS), "mother": (MOTHER_ROM, {})}


# ---------------------------------------------------------------------------------------------------------------------------------
# Outfits: the existing outfit system (Human(outfit=...): skin, eyes, worn assets with look parameters) with
#   - the built garments (crew-neck top, its ribbing, elastic-waist trousers; thickness, ribbed openings and folds from the S01
#     cloth simulation) re-derived for each body by roboaide/resident/garments.py ("tailor" look parameter): fitted, no lumps, no
#     ballooning hem, the cloth bridging hollows; children and infants scaled to their size;
#   - real fabric scans for the cloth (Poly Haven, CC0: cotton jersey, jersey melange, jogging melange, knitted fleece, stretch
#     poplin, rough linen, gingham), tiled at their real size (uv_scale), desaturated and recoloured (gain normalises the scan's
#     brightness so the tint is the garment's colour); the ribbing keeps the procedural rib knit, tinted to match;
#   - each member's own skin tone (skin_look: hue / saturation / value of the skin texture, resident_detail.bl_skin_material),
#     set so the cheek albedo of the MakeHuman texture becomes a realistic East Asian tone for the age and sex (the
#     light texture rendered with the S01 resident's value 1.257 comes out near white, cheek about sRGB 252/216/187). Measured
#     texture cheeks and targets (sRGB): carer 228/180/150 -> 214/160/130, man 213/168/144 -> 206/150/120, woman 231/184/152 ->
#     220/168/140, boy 212/166/142 -> 222/170/142, infant 218/167/140 -> 228/176/152 (the S01 resident renders about 219/167/139).
# Head hair, brows and lashes are rendered as strands (render/resident_detail.py, HEAD_STYLE below); the textured hair shells are only
# MuJoCo's own view. Skins are MakeHuman system skins (CC0, released September 2020).
FABRIC = os.path.join(paths.LIBRARY, "polyhaven", "textures")
# fabric scans: physical size of one texture tile (m, estimated from the stitch, thread and check sizes) and the median linear
# brightness of the scan (gain = 1 / brightness)
FABRICS = {"cotton_jersey": (0.15, 0.540), "jersey_melange": (0.14, 0.456), "jogging_melange": (0.18, 0.451), "knitted_fleece": (0.22, 0.0953),
           "stretch_poplin": (0.15, 0.658), "rough_linen": (0.14, 0.611), "gingham_check": (0.18, 1.0), "polar_fleece": (0.12, 0.5),
           "terry_cloth": (0.10, 0.6)}
RIB_BRIGHT = 0.133              # median linear brightness of the procedural rib knit (assets/resident/clothes/rib_color.png)
UV_PER_M = {"sweater": 21.1, "sweater_rib": 37.7, "pants": 49.1}       # garment texture units per metre on the S01 resident (median edge ratio)
S01_STATURE = 1.676


def _fabric(garment, scan, tint, height_m, sheen=0.3, rough=(0.6, 0.35), normal=0.7, sat=0.0):
    tile, bright = FABRICS[scan]
    d = os.path.join(FABRIC, scan)
    return dict(diffuse=os.path.join(d, "diff.jpg"), normal=os.path.join(d, "nor.jpg"), rough_map=os.path.join(d, "rough.jpg"),
                uv_scale=round(height_m / S01_STATURE / (tile * UV_PER_M[garment]), 5), sat=sat, gain=round(1.0 / bright, 3), tint=tint,
                rough_gain=rough, sheen=sheen, sheen_rough=0.5, normal_strength=normal)


# tailoring per body size (tailor.tailor params): gap from the skin, how much of the S01 resident's ease is kept, the most ease,
# how much of the fold detail, smoothing passes, size (distance scale for small bodies)
_TAILOR = {
    "adult": {"sweater": dict(gap=0.004, scale=0.85, max_ease=0.045, fold=0.85, smooth=4, size=1.0, over=("pants",),
                              chest_folds=(0.0035, 0.032, 0.60, 0.69)),
              "sweater_rib": dict(follow="sweater", size=1.0, over=("pants",)),
              "pants": dict(gap=0.003, scale=0.7, max_ease=0.034, fold=0.45, smooth=6, size=1.0, tight_top=(0.10, 0.006))},
    "child": {"sweater": dict(gap=0.004, scale=0.8, max_ease=0.036, fold=0.7, smooth=4, size=0.8, over=("pants",)),
              "sweater_rib": dict(follow="sweater", size=0.8, over=("pants",)),
              "pants": dict(gap=0.003, scale=0.6, max_ease=0.026, fold=0.35, smooth=6, size=0.8, tight_top=(0.10, 0.006))},
    "baby": {"sweater": dict(gap=0.003, scale=0.75, max_ease=0.022, fold=0.5, smooth=6, size=0.5, over=("pants",)),
               "sweater_rib": dict(follow="sweater", size=0.5, over=("pants",)),
               "pants": dict(gap=0.0025, scale=0.6, max_ease=0.018, fold=0.3, smooth=8, size=0.5, tight_top=(0.10, 0.006))},
}


def _top(scan, tint, rib_tint, height_m, size="adult", exposed=None, tailor=None, **kw):
    """exposed: keep the covered skin this near exposed skin drawn (layer_fix's last pass; default 3.5 cm). The collar stands off the
    neck at the back, and seen from behind and above the hidden band under it showed as a black patch at the nape."""
    rib_x = dict(hide_margin_exposed=exposed) if exposed else {}
    return [("sweater", dict(kind="cloth", built=True, layer=2, hide_margin=0.035, hide_margin_cloth=-1,
                             tailor=dict(_TAILOR[size]["sweater"], **(tailor or {})),
                             **_fabric("sweater", scan, tint, height_m, **kw))),
            ("sweater_rib", dict(kind="cloth", built=True, layer=2, hide_margin=0.07, hide_margin_cloth=-1, tailor=_TAILOR[size]["sweater_rib"],
                                 **rib_x,
                                 sat=0.0, gain=round(1.0 / RIB_BRIGHT, 3), tint=rib_tint, rough=0.9, sheen=0.3, sheen_rough=0.5, normal_strength=1.2))]


KNIT_BRIGHT = 0.162             # median linear brightness of the procedural knit (assets/resident/clothes/knit_color.png)


def _bottom(scan, tint, height_m, size="adult", tailor=None, **kw):
    """tailor: tailoring parameters over the size's (e.g. hang, for ease)."""
    return [("pants", dict(kind="cloth", built=True, layer=1, tailor=dict(_TAILOR[size]["pants"], **(tailor or {})),
                           **_fabric("pants", scan, tint, height_m, **kw)))]


def _shoes(tint):
    return ("toigo_mj_cloth_shoes", dict(kind="cloth", sat=0.0, tint=tint, gain=1.0, rough=0.9, layer=0.5, rigid=True))


def _slippers(tint, scan="polar_fleece", uv=4.0):
    """Closed-back plush house slippers: the cloth shoe mesh with a fleece fabric (slippers at home, not outdoor
    shoes)."""
    tile, bright = FABRICS[scan]
    d = os.path.join(FABRIC, scan)
    return ("toigo_mj_cloth_shoes", dict(kind="cloth", diffuse=os.path.join(d, "diff.jpg"), normal=os.path.join(d, "nor.jpg"),
                                         rough_map=os.path.join(d, "rough.jpg"), uv_scale=uv, sat=0.0, gain=round(1.0 / bright, 3),
                                         tint=tint, rough_gain=(0.9, 0.1), sheen=0.6, sheen_rough=0.4, normal_strength=0.8, layer=0.5, rigid=True))


PRINT_VERSION = 1


def _print_diffuse(scan, tint, motif_rgb, per_tile=5, star_r=0.042):
    """A small star print on a fabric scan (the baby's printed sleepsuit). Made on first use from the scan's own diffuse
    texture (its grain kept as grey) and stored by content (published in assets/resident/prints/, otherwise made once into the user cache; deterministic). Stars of
    radius star_r (in tile units: 0.042 x the scan's tile) on a half-drop grid of per_tile x per_tile per tile, each turned a little;
    their colour is motif_rgb (sRGB 0-1) after the garment's tint and gain, so the material is used with sat=1."""
    import hashlib

    from PIL import Image, ImageDraw

    from .body_model import _cached
    src = os.path.join(FABRIC, scan, "diff.jpg")
    key = hashlib.sha256(json.dumps([PRINT_VERSION, scan, list(tint), list(motif_rgb), per_tile, star_r]).encode()).hexdigest()[:24]
    out = _cached(os.path.join("prints", f"{scan}_{key}.png"))           # the pack's copy, or this machine's own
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
SKIN_TONES = {"mother": (0.503, 1.10, 0.867),
              "child": (0.503, 1.069, 1.109), "baby": (0.498, 0.951, 1.107)}


def _outfit(role, skin, wear):
    # the trousers are tailored first: the top and its ribbing are then kept outside them (tailor.over)
    wear = [w for w in wear if w[0] == "pants"] + [w for w in wear if w[0] != "pants"]
    return dict(skin=skin, eyes="brown", skin_look=dict(skin_tone=SKIN_TONES[role], **SKIN_LOOKS.get(role, {})), wear=wear + [_BROWS, _LASHES])


# less waxy skin (less subsurface weight and radius, stronger pores and fine lines, more roughness variation) and a subtle own
# lip tint (resident_detail.bl_skin_material; the S01 resident keeps the defaults)
SKIN_LOOKS = {"mother": dict(sss=0.15, sss_scale=0.0021, pore=0.6, fine_lines=0.3, skin_rough=0.5, rough_var=0.18,
                                    lip_sat=0.95, lip_val=0.92, lip_mix=0.7, lip_tint=(232, 190, 184)),
              "child": dict(sss=0.18, sss_scale=0.0022, pore=0.45, fine_lines=0.15, skin_rough=0.52, rough_var=0.16,
                              lip_sat=0.9, lip_val=0.95, lip_mix=0.65, lip_tint=(236, 200, 192)),
              "baby": dict(scalp_mix=0.97, scalp_tint=(92, 74, 60), sss=0.2, sss_scale=0.0022, pore=0.3, fine_lines=0.08, skin_rough=0.54, rough_var=0.14,
                                 lip_sat=0.95, lip_val=0.96, lip_mix=0.65, lip_tint=(240, 198, 192))}


# the carer's clothes with ease (tailor.hang): the top falls straight from the bust over the waist and the navel, a little
# looser overall, no chest folds; the trouser legs fall from the seat and thighs
MOTHER_TOP_EASE = dict(gap=0.006, scale=0.85, max_ease=0.045, fold=0.3, chest_folds=None,
                      hang=dict(kind="top", top=0.90, fade=0.06, drop=0.30, taper=0.15, ease=0.006, smooth=24, keep=True, hull=70, radial_smooth=40,
                                max_push=0.05, relax=24,       # relax: no edge where the cloth leaves the bust
                                close=dict(lo=0.66, hi=0.86, rings=6, smooth=12, ease=0.003, relax=8)))   # bust to upper chest (surface smoothing on top bulged the waist: smooth_pos 0)   # no point through the jersey
# a soft warm-grey linen apron over the sage top (bib from the upper chest, skirt to mid-thigh, a patch pocket): falls straight
# from the chest, so neither the bust nor the navel shows through the jersey under it
MOTHER_APRON = dict(scan="rough_linen", tint=(0.66, 0.60, 0.52), top=0.80, waist=0.615, bottom=0.40, half_width=0.185, bib_half=0.105,
                   pocket_half=0.10, off=0.02, taper=0.04, wrap=0.0, gather=0.05)
MOTHER_PANTS_EASE = dict(gap=0.0035, scale=0.7, max_ease=0.03, hang=dict(kind="legs", top=0.46, drop=0.12, taper=0.25, ease=0.0, max_push=0.015))   # slimmer at the thighs (S06 still: bulky)


OUTFITS = {
    # carer (soft home wear): a muted sage smooth cotton jersey long-sleeve top (the melange read as felt), oatmeal melange
    # lounge trousers, dove-grey
    # plush house slippers (no knit: its stitch pattern stretched over the bust; no outdoor shoes indoors)
    "mother": _outfit("mother", "middleage_asian_female",
                             _top("cotton_jersey", (0.60, 0.66, 0.58), (0.54, 0.60, 0.52), 1.60, exposed=0.06, tailor=MOTHER_TOP_EASE,
                                  sheen=0.12, rough=(0.6, 0.3), normal=0.45)
                             + _bottom("jogging_melange", (0.66, 0.61, 0.54), 1.60, tailor=MOTHER_PANTS_EASE, sheen=0.3, rough=(0.55, 0.4), normal=0.7)
                             + [_slippers((0.62, 0.60, 0.58))]) | dict(apron=MOTHER_APRON),
    # boy at home: mustard cotton jersey long-sleeve top, grey-navy melange jogging trousers, navy fleece slippers over soft grey
    # socks (no outdoor shoes indoors; the slipper mesh alone showed his instep and toes: _socks covers the feet; the
    # slipper mesh stays, it sets the sole height the openings stand on)
    "child": dict(_outfit("child", "young_asian_male",
                       _top("cotton_jersey", (0.86, 0.66, 0.30), (0.80, 0.60, 0.27), 1.28, size="child", exposed=0.05, sheen=0.3, normal=0.8)
                       + _bottom("jogging_melange", (0.26, 0.30, 0.42), 1.28, size="child", sheen=0.35, normal=0.8)
                       + [_slippers((0.22, 0.28, 0.44))]), socks=(0.58, 0.58, 0.60)),
    # infant: a one-piece cream-yellow cotton sleepsuit (top and leggings of one fabric, ribbed cuffs and neckline, no
    # waist band: one_piece drops the hem ribbing), barefoot
    # printed - small soft-blue stars on warm white, soft-blue ribbed cuffs and neckline; the legs' hem evened (_even_hem)
    "baby": dict(_outfit("baby", "young_asian_female",
                               _printed(_top("cotton_jersey", (0.95, 0.92, 0.84), (0.66, 0.76, 0.88), 0.69, size="baby", sheen=0.35, normal=0.6)
                                        + _bottom("cotton_jersey", (0.95, 0.92, 0.84), 0.69, size="baby", sheen=0.35, normal=0.6),
                                        (0.56, 0.68, 0.86))), one_piece=True),
}
# variants (make_member(..., variant=...)): the child in pyjamas (light blue gingham cotton, top and trousers), barefoot
VARIANTS = {
    ("child", "pyjamas"): _outfit("child", "young_asian_male",
                                    _top("gingham_check", (0.66, 0.78, 0.95), (0.60, 0.72, 0.90), 1.28, size="child", sheen=0.2, rough=(0.4, 0.5), normal=0.6)
                                    + _bottom("gingham_check", (0.66, 0.78, 0.95), 1.28, size="child", sheen=0.2, rough=(0.4, 0.5), normal=0.6)),
}


# Head hair, brows and lashes as strands (render/resident_detail.py _hair_member): style, lengths (len_scale on the S01 short-hair
# length table; length / tail in metres for long styles), hairline elevation, strand count and radius, colour (melanin -> palette,
# linear RGB: East Asian hair is near-black with a dark-brown cast; an infant's hair is finer and a little lighter).
_BLACK = [(0.0, (0.16, 0.11, 0.075)), (0.5, (0.045, 0.032, 0.024)), (1.0, (0.018, 0.015, 0.013))]
_BROWN_BLACK = [(0.0, (0.22, 0.14, 0.085)), (0.35, (0.085, 0.055, 0.035)), (0.7, (0.035, 0.026, 0.02)), (1.0, (0.016, 0.013, 0.011))]
# expressions (Anny's ARKit face units, 0-1): per opening, through make_member(look=...)
EXPRESSIONS = {
    "smile": dict(mouthSmileLeft=0.34, mouthSmileRight=0.34, cheekSquintLeft=0.16, cheekSquintRight=0.16, eyeSquintLeft=0.04,
                  eyeSquintRight=0.04, mouthFrownLeft=-0.15, mouthFrownRight=-0.15, mouthPressLeft=0.18, mouthPressRight=0.18,
                  mouthClose=0.12),
    "attentive": dict(mouthSmileLeft=0.18, mouthSmileRight=0.18, browInnerUp=0.18, browOuterUpLeft=0.08, browOuterUpRight=0.08,
                      eyeWideLeft=0.08, eyeWideRight=0.08, mouthFrownLeft=-0.12, mouthFrownRight=-0.12, mouthPressLeft=0.15,
                      mouthPressRight=0.15, mouthClose=0.1),
    "tender": dict(mouthSmileLeft=0.40, mouthSmileRight=0.40, cheekSquintLeft=0.26, cheekSquintRight=0.26, eyeSquintLeft=0.22,
                   eyeSquintRight=0.22, browInnerUp=0.12, mouthFrownLeft=-0.15, mouthFrownRight=-0.15, mouthPressLeft=0.16,
                   mouthPressRight=0.16, mouthClose=0.12),
    "rest": dict(mouthSmileLeft=0.10, mouthSmileRight=0.10, mouthFrownLeft=-0.12, mouthFrownRight=-0.12, mouthPressLeft=0.12,
                 mouthPressRight=0.12, mouthClose=0.1),
    # asleep: lids closed as resident_detail.BLINK (0.72 just closes), the face slack, lips closed
    "asleep": dict(eyeBlinkLeft=0.72, eyeBlinkRight=0.72, eyeSquintLeft=0.1, eyeSquintRight=0.1, mouthSmileLeft=0.05,
                   mouthSmileRight=0.05, mouthPressLeft=0.1, mouthPressRight=0.1, mouthClose=0.12),
    # content (the baby awake): a small smile, the cheeks a little raised
    "content": dict(mouthSmileLeft=0.22, mouthSmileRight=0.22, cheekSquintLeft=0.12, cheekSquintRight=0.12, mouthClose=0.04),
}
# gaze: eyes turned in the head (yaw to her left +, pitch up +, degrees), by what the opening looks at
GAZE = {"ahead": (0.0, -3.0), "robot": (0.0, 2.0), "baby": (0.0, -28.0), "baby_left": (22.0, -26.0), "down": (0.0, -22.0),
        "book": (0.0, -30.0), "tv": (0.0, 0.0), "robot_seated": (-8.0, 4.0), "mother": (0.0, 6.0)}
# looks per opening (expression, gaze); a carer's *_rx opening: attentive, at the robot; the rest: the role's default
OPENING_LOOKS = {("mother", "glider_shoulder"): ("tender", "baby_left"),
                 ("mother", "glider_shoulder_rx"): ("attentive", "robot_seated"),
                 ("mother", "lap"): ("tender", "baby"), ("mother", "glider"): ("rest", "ahead"),
                 ("mother", "changing_hand"): ("tender", "baby"), ("mother", "kneel_crib"): ("tender", "baby"),
                 ("mother", "standing_basket"): ("smile", "ahead"), ("mother", "standing_shoulder"): ("tender", "baby_left"),
                 # the child: calm in bed, reading at the desk, playing on the rug (eyes down to the floor in front of him)
                 ("child", "bed_lying"): ("rest", "ahead"), ("child", "desk"): ("rest", "book"),
                 ("child", "floor_cross"): ("smile", "down"), ("child", "floor_cross_sofa"): ("smile", "down"),
                 ("child", "kneel_rug"): ("smile", "down"), ("child", "floor_sit"): ("smile", "tv"),
                 # the baby: asleep in the crib, content on the mat, calm when held (looking up at the carer on her lap)
                 ("baby", "crib"): ("asleep", "ahead"), ("baby", "mat"): ("content", "ahead"),
                 ("baby", "mat_sitting"): ("content", "ahead"), ("baby", "changing"): ("content", "ahead"),
                 ("baby", "lap"): ("rest", "mother"), ("baby", "glider_shoulder"): ("rest", "ahead"),
                 ("baby", "glider_shoulder_rx"): ("rest", "ahead"), ("baby", "standing_shoulder"): ("rest", "ahead"),
                 ("baby", "standing_shoulder_rx"): ("rest", "ahead"), ("baby", "standing_hip"): ("content", "ahead"),
                 ("baby", "standing_hip_rx"): ("content", "ahead")}


def opening_look(role, opening):
    """(expression, gaze) of a member in an opening (OPENING_LOOKS; *_rx: attentive at the robot; otherwise the role's default)."""
    if (role, opening) in OPENING_LOOKS:
        return OPENING_LOOKS[(role, opening)]
    if opening and opening.endswith("_rx") and role != "baby":     # the baby held in a *_rx opening is not the one receiving
        return ("attentive", "robot")
    return None
HEAD_STYLE = {
    # a tidy low bun; a fuller, crisper hairline (more strands, lower and sharper line), no flyaways, a soft lift over the
    # crown, a dark-brown cast in the highlights
    # after-v2: a soft, irregular hairline a little higher (fade, jitter and noise; fine short hairs at the front and temples), a side
    # parting on her left, the hair lying close to the scalp at varied heights (no shell), swept back into the bun
    "mother": dict(hair=dict(style="bun", n=140000, guides=1500, pts=22, front_el=23, line_fade=1.35, line_jitter=1.5, line_noise=1.0,
                                    temple_drop=9, part=0.03, baby=1100, tail=0.16, gather_back=0.10, gather_up=-0.065, bun_r=0.034,
                                    lift=0.0018, lift_var=0.6, fly=1.0e-4, clump=(0.85, 0.99), radius=(4.2e-5, 2.2e-5), mel=(0.7, 0.96)),
                          brow_mel=(0.7, 0.95), lash_mel=(0.9, 1.0), palette=_BROWN_BLACK),
    # a boy's short cut, denser (the scalp showed through), a crisp hairline a little lower on the temples, no flyaways, a
    # slight sweep to his right
    "child": dict(hair=dict(style="short", n=120000, guides=1100, front_el=18, line_fade=1.15, line_jitter=1.2, line_noise=1.2,
                              baby=1200, temple_drop=5,
                              len_scale=1.12, side_sweep=0.25, radius=(4.6e-5, 2.0e-5), mel=(0.78, 0.98), curl=0.05, fly=1.0e-4,
                              clump=(0.6, 0.9)), brow_mel=(0.6, 0.85), lash_mel=(0.8, 1.0), palette=_BLACK),
    # denser (a sparser sheet showed scalp between the strands; an 8-month-old's hair is fine but covers the crown)
    "baby": dict(hair=dict(style="short", n=140000, guides=2200, front_el=22, line_fade=1.3, line_noise=1.2, len_scale=0.5,
                                 radius=(1.8e-5, 0.8e-5), mel=(0.22, 0.42), curl=0.08, fly=1.5e-4, clump=(0.0, 0.12)),   # even, light, no clumps (mottled) brow_mel=(0.08, 0.28),
                       brow=dict(n=220, radius=(2.0e-5, 0.7e-5)), lash_mel=(0.6, 0.9),
                       palette=_BLACK),
}


DEFAULT_LOOK = {"mother": ("smile", "ahead"), "child": ("smile", "ahead"), "baby": ("content", "ahead")}
FOLD_SCALE = {"child": 0.8, "baby": 0.55}             # joint folds scale with the body (_joint_folds amplitude, period, reach)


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
    joints = [("lowerarm01.L", "sweater", 0.35), ("lowerarm01.R", "sweater", 0.35), ("lowerleg01.L", "pants", 1.2),
              ("lowerleg01.R", "pants", 1.2), ("wrist.L", "sweater", 0.4), ("wrist.R", "sweater", 0.4)]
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
    contact shapes are fitted and published on first use). variant: another outfit of the role (VARIANTS, e.g. "pyjamas")."""
    from .body_model import Human
    r = ROLES[role]
    ph = dict(r["shape"], **shape)
    morph = MORPHS.get(r.get("morph"))
    oc = outfit or (VARIANTS[(role, variant)] if variant else OUTFITS[role])
    h = Human(prefix, outfit=oc, morph=morph, **ph)
    if oc.get("one_piece"):
        _one_piece(h)
    if oc.get("socks"):
        _socks(h, oc["socks"])
    if oc.get("apron"):
        _apron(h, oc["apron"])
    h.role = role
    if r.get("rom"):                           # the member's own range of motion (before the model is built)
        h.rom_override, h.tendon_override = ROM[r["rom"]]
    h.head_style = HEAD_STYLE.get(role)
    if h.head_style is not None and role in DEFAULT_LOOK:   # expression and gaze per opening (look), joint folds
        expr, (yaw, pitch) = head_look(role, look)
        h.head_style = dict(h.head_style, expression=expr)
        _gaze(h, yaw, pitch)
        k = FOLD_SCALE.get(role, 1.0)
        _joint_folds(h, amp=0.0028 * k, period=0.024 * k, reach=0.055 * k)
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
    if len(part["UV"]) == len(part["F"]):          # per-face texture coordinates go with their faces
        part["UV"] = part["UV"][keep]
    part["F"] = part["F"][keep]
    _even_hem(h, "pants")


def _socks(h, tint, scan="cotton_jersey", top=0.035, off=0.0025):
    """Socks made from the member's own feet (no shoe mesh: on the child it showed his toes). The skin of each foot up to `top`
    above the ankle joint, offset `off` along the normal, smoothed so the toes merge into one rounded front (pushed back out to at
    least `off` over the skin), skinned with the skin's own weights; a knit texture in metres. Look only."""
    from scipy.spatial import cKDTree

    from .garments import vertex_normals
    sk = h.parts[0]
    V, F, W = np.asarray(sk["V"], float), np.asarray(sk["F"]), np.asarray(sk["W"], float)
    lab = h.labels
    footc = [i for i, n in enumerate(lab) if n.startswith(("foot.", "toe"))]
    ank = {s: np.asarray(h.heads[lab.index("foot." + s)], float) for s in ("L", "R")}
    wf = W[:, footc].sum(1)
    zt = np.where(V[:, 0] > 0, ank["L"][2], ank["R"][2]) + top
    sel = (wf > 0.5) | ((V[:, 2] < zt) & (W[:, [lab.index("lowerleg01.L"), lab.index("lowerleg01.R")]].sum(1) > 0.3)
                        & (V[:, 2] < np.minimum(ank["L"][2], ank["R"][2]) + top))
    fk = sel[F].all(1)
    Fs = F[fk]
    used = np.unique(Fs)
    remap = -np.ones(len(V), int)
    remap[used] = np.arange(len(used))
    N = vertex_normals(V, F)
    P = V[used] + N[used] * off
    Fl = remap[Fs]
    nb = [[] for _ in range(len(P))]
    for a, b, c in Fl:
        nb[a] += [b, c]; nb[b] += [a, c]; nb[c] += [a, b]
    bnd = np.zeros(len(P), bool)                                  # the opening at the top stays put
    E = np.sort(np.concatenate([Fl[:, [0, 1]], Fl[:, [1, 2]], Fl[:, [2, 0]]]), 1)
    u, cnt = np.unique(E, axis=0, return_counts=True)
    bnd[np.unique(u[cnt == 1])] = True
    tree = cKDTree(V[used])
    for _ in range(14):
        Q = np.array([P[n].mean(0) if n else P[i] for i, n in enumerate(nb)])
        P = np.where(bnd[:, None], P, 0.5 * P + 0.5 * Q)
        d, j = tree.query(P)
        g = ((P - V[used][j]) * N[used][j]).sum(1)
        P = P + N[used][j] * np.maximum(off - g, 0)[:, None]
    tile, bright = FABRICS[scan]
    d_ = os.path.join(FABRIC, scan)
    ax = np.where(P[:, [0]] > 0, 1.0, -1.0)
    uv = np.stack([(np.arctan2(P[:, 1] - V[used][:, 1].mean(), ax[:, 0] * (P[:, 0] - np.where(P[:, 0] > 0, ank["L"][0], ank["R"][0])))
                    * 0.04) / tile, (P[:, 2] + 0.6 * P[:, 1]) / tile], 1)
    look = dict(kind="cloth", diffuse=os.path.join(d_, "diff.jpg"), normal=os.path.join(d_, "nor.jpg"), rough_map=os.path.join(d_, "rough.jpg"),
                uv_scale=1.0, sat=0.0, gain=round(1.0 / bright, 3), tint=tuple(tint), rough_gain=(0.7, 0.2), sheen=0.4, sheen_rough=0.5,
                normal_strength=0.6)
    h.parts.append(dict(name="socks", V=P, F=Fl, UV=uv[Fl], W=W[used], look=look))


def _apron(h, spec):
    """Carer: a soft linen apron over her top - bib from the upper chest, skirt to mid-thigh, a patch pocket, a neck strap -
    built from the envelope of her body and clothes (rest pose): in front of everything by spec["off"], falling straight down from the
    chest (a curtain) and convex across, so nothing of the body under it can show through. Skinned with the weights of the nearest
    skin (look only: no collision)."""
    from scipy.ndimage import gaussian_filter, minimum_filter1d
    from scipy.spatial import cKDTree
    sk = h.parts[0]
    Vs, Ws = np.asarray(sk["V"], float), np.asarray(sk["W"], float)
    lab = h.labels
    armc = [i for i, n in enumerate(lab) if n.startswith(("upperarm", "lowerarm", "wrist", "finger", "metacarpal", "thumb"))]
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
    for k in range(len(zs)):                                   # empty cells: interpolated along the row (not the most forward value)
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
        t = np.clip((k - (kw - gath)) / max(2 * gath, 1), 0, 1)       # 0 below the waist band, 1 above it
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
    Y = np.minimum(gaussian_filter(Y, (3, 3), mode="nearest"), Y)          # smooth, never behind the envelope (no peak pokes through)
    Y = gaussian_filter(Y, (1.5, 1.5), mode="nearest") - spec["off"]
    # outline: bib (narrower) above the waist, skirt below; rounded bottom corners
    nu, nv = 31, 2 + int(round((zt - zb) / 0.012))
    vv = np.linspace(0, 1, nv)
    zz = zb + vv * (zt - zb)
    halfw = np.where(zz > zw, spec["bib_half"] + (spec["half_width"] - spec["bib_half"]) * np.clip((zt - zz) / 0.12, 0, 1),
                     spec["half_width"])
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
    verts = np.stack([X, Yg, Z], -1).reshape(-1, 3)
    faces = []
    for j in range(nv - 1):
        for i in range(nu - 1):
            a, b_, c, d = j * nu + i, j * nu + i + 1, (j + 1) * nu + i, (j + 1) * nu + i + 1
            faces += [(a, c, b_), (b_, c, d)]
    F = np.array(faces)
    parts = [("apron", verts, F)]
    # patch pocket on the skirt
    pz0, pz1, px = zb + 0.42 * (zw - zb), zb + 0.72 * (zw - zb), spec["pocket_half"]
    m = (verts[:, 2] >= pz0) & (verts[:, 2] <= pz1) & (np.abs(verts[:, 0]) <= px)
    if m.any():
        pu, pv = np.linspace(-px, px, 12), np.linspace(pz0, pz1, 8)
        PX, PZ = np.meshgrid(pu, pv)
        PY = fy(np.stack([PZ.ravel(), PX.ravel()], 1)).reshape(PX.shape) + spec.get("wrap", 0.03) * (np.abs(PX) / halfw.max()) ** 2 - 0.003
        pv_ = np.stack([PX, PY, PZ], -1).reshape(-1, 3)
        pf = []
        for j in range(7):
            for i in range(11):
                a, b_, c, d = j * 12 + i, j * 12 + i + 1, (j + 1) * 12 + i, (j + 1) * 12 + i + 1
                pf += [(a, c, b_), (b_, c, d)]
        parts.append(("apron_pocket", pv_, np.array(pf)))
    # neck strap: from the bib's top corners round the back of the neck, 5 mm off the skin
    tree = cKDTree(Vs)
    neck = Vs[(np.abs(Vs[:, 2] - (zt + 0.10)) < 0.015) & ~arm_s]
    if len(neck):
        cn = neck.mean(0)
        path = []
        for t in np.linspace(0, 1, 24):
            ang = np.pi * t                                     # front-left corner -> back -> front-right corner
            sx = np.cos(ang)
            q = np.array([sx * spec["bib_half"] * (1 - 0.45 * np.sin(ang)), cn[1] + (-1 + 2 * np.sin(ang) ** 0.5) * 0.02 - 0.02 * (1 - np.sin(ang)),
                          zt + (zt + 0.10 - zt) * np.sin(ang) ** 0.6])
            d_, j_ = tree.query(q)
            nrm = q - Vs[j_]
            nrm /= np.linalg.norm(nrm) + 1e-9
            if d_ < 0.006:
                q = Vs[j_] + nrm * 0.006
            path.append(q)
        path = np.array(path)
        sv, sf = [], []
        for k, q in enumerate(path):
            tng = path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)]
            tng /= np.linalg.norm(tng) + 1e-9
            side = np.cross(tng, q - cn)
            side /= np.linalg.norm(side) + 1e-9
            sv += [q - side * 0.011, q + side * 0.011]
            if k:
                a = 2 * (k - 1)
                sf += [(a, a + 2, a + 1), (a + 1, a + 2, a + 3)]
        parts.append(("apron_strap", np.array(sv), np.array(sf)))
    tile, bright = FABRICS[spec["scan"]]
    d_ = os.path.join(FABRIC, spec["scan"])
    for name, V_, F_ in parts:
        dd, jj = tree.query(V_, k=8)
        w = 1.0 / np.maximum(dd, 1e-4)
        Wn = (Ws[jj] * w[:, :, None]).sum(1) / w.sum(1, keepdims=True)
        Wn[:, armc] = 0.0
        keep = np.zeros(Wn.shape[1], bool)
        keep[list(h.kept)] = True
        Wn[:, ~keep] = 0.0                                   # only the bones the skin is bound to (Human.kept)
        Wn[Wn < 1e-3] = 0.0
        empty = Wn.sum(1) <= 0
        Wn[empty, lab.index("spine03")] = 1.0
        Wn /= np.maximum(Wn.sum(1, keepdims=True), 1e-9)
        uv = np.stack([V_[:, 0], V_[:, 2]], 1) / tile
        tint = spec["tint"] if name != "apron_pocket" else tuple(np.asarray(spec["tint"]) * 0.94)
        look = dict(kind="cloth", diffuse=os.path.join(d_, "diff.jpg"), normal=os.path.join(d_, "nor.jpg"),
                    rough_map=os.path.join(d_, "rough.jpg"), uv_scale=1.0, sat=0.0, gain=round(1.0 / bright, 3), tint=tuple(tint),
                    rough_gain=(0.7, 0.25), sheen=0.25, sheen_rough=0.5, normal_strength=0.5)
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
        b_of = lambda idx: (((np.arctan2(V[idx, 1] - c[1], V[idx, 0] - c[0]) + np.pi) / (2 * np.pi) * bins).astype(int)) % bins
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
        dz = np.maximum(dz, 0.0)                                        # only raise what hangs below the line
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


SELF_VERSION = 4      # version of the member self-collision table (self_contact_table); 2: one block of each overlapping pair dropped, by class priority


def make_member(role, prefix, outfit=None, variant=None, look=None, opening=None, **shape):
    """A household member ready for the model builder: Human with its contact shapes installed (fitted shapes from
    roboaide/resident/data/contact_shapes_bodies.json (row <quantized hash>); a body without published shapes is fitted with the S01 method and
    published there). Pass it with the other humans to roboaide.physics.model.build, then member_stepper / member_body."""
    from . import contact_body
    if not prefix or prefix == "p_":
        raise ValueError("a member needs its own prefix (p_ is the room's main resident)")
    if look is None and opening:                 # the look of the opening (expression and gaze)
        look = opening_look(role, opening)
    h = member_human(role, prefix, outfit=outfit, variant=variant, look=look, **shape)
    h.allow_contact_fit = True                 # a new body: the engine may fit it (never the S01 resident's published file)
    h._rest_finger_k = MEMBER_FINGER_K         # a new opening settles with the resting-hand finger tone (a record replaces it with its own)
    tab = contact_body._stored(h, "self_contact", SELF_VERSION)
    contact_body.PREFIX_CONTACT[prefix] = member_contact_cfg(tab["drop"] if tab else ())
    contact_body.install(h)
    if tab is None:
        tab = self_contact_table(h)
        contact_body._store(h, "self_contact", tab)
        contact_body.PREFIX_CONTACT[prefix] = member_contact_cfg(tab["drop"])
    h.self_contact = tab
    from . import handover
    handover.install_sites(h)                  # hand sites palm / grasp / receive on the hand bodies (no mass, no contact)
    return h


def member_contact_cfg(drop):
    """The member's "contact" table: body.yaml's contact parameters (solref, solimp), no internal blocks or exclusions of
    the S01 fit, and the member's own self-collision drops (blocks overlapping a class they would meet already in the rest pose or
    the seated pose: they take no part in self-collision, as the S01 table drops such blocks)."""
    from .body import config
    c = copy.deepcopy(config().get("contact") or {})
    c["internal"], c["exclude"] = [], {}
    c["proxy"] = {k: "drop" for k in drop}
    return c


def self_contact_table(h):
    """Blocks of this body that already overlap a block of a class they would collide with (contact_body self-collision rules) in
    the rest pose or in the seated fitting pose (contact_body.SIT_FIT_POSES[0], seated set blended in): {"version", "drop": [names],
    "worst_mm": {name: deepest overlap}}. Measured on the collision shapes with mj_geomDistance in a model holding only this body."""
    from roboaide.physics.model import build

    from . import contact_body
    from .body import Body
    prev = contact_body.PREFIX_CONTACT.get(h.prefix)
    contact_body.PREFIX_CONTACT[h.prefix] = member_contact_cfg(())
    keep = dict(_bodies())
    try:
        model, data = build(dict(assets="", world=""), [h])
        mujoco.mj_forward(model, data)
        h.bind(model, data)
        b = Body(model, data, human=h, posture="rest", record_forces=False)
        gs = contact_body.geoms_of(model, h.prefix)
        tag = h.prefix + "col_"
        names = {g: mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g)[len(tag):] for g in gs}
        cls = {g: contact_body.self3_class(bone) for g, bone in gs.items()}
        worst, pairs = {}, []
        # the seated fitting pose for the trunk and legs only (its arm angles put an adult's hands on the thighs; on other bodies the
        # hands would sink into thighs and belly and be dropped for the wrong reason)
        sit = {k: v for k, v in contact_body.SIT_FIT_POSES[0][1].items() if not k.startswith(("upperarm", "lowerarm", "wrist"))}
        poses = [("rest", {}), ("sit", sit)]
        for _, pose in poses:
            h.reset_pose()
            if pose:
                h.set_pose(pose)
            b.update_shape(force=True)
            mujoco.mj_forward(model, data)
            ft = np.zeros(6)
            G = sorted(gs)
            for i, a in enumerate(G):
                for c in G[i + 1:]:
                    if cls[a] is None or cls[c] is None or not contact_body.self3_partner(cls[a], cls[c]):
                        continue
                    if model.body_parentid[model.geom_bodyid[a]] == model.geom_bodyid[c] or model.body_parentid[model.geom_bodyid[c]] == model.geom_bodyid[a] \
                            or model.geom_bodyid[a] == model.geom_bodyid[c]:
                        continue
                    dd = mujoco.mj_geomDistance(model, data, a, c, 0.01, ft)
                    if dd < -0.0005:
                        pairs.append((names[a], names[c], dd))
        h.reset_pose()
        # resolve every overlapping pair by dropping one block: the one whose class is lower in KEEP (trunk and head are kept, then
        # legs, upper arms, hands, fingers); between the two legs the right one; between fingers of one hand the thumb or the outer
        # finger. Two-layer classes (head, upper arm, leg) keep their original layer against hands and fingers.
        for a_, c_, dd in sorted(pairs, key=lambda x: x[2]):
            if a_ in worst or c_ in worst:
                continue
            ka, kc = _keep_rank(a_), _keep_rank(c_)
            victim = a_ if (ka, a_.endswith(".R"), a_) > (kc, c_.endswith(".R"), c_) else c_
            worst[victim] = dd
    finally:
        _bodies().clear()
        _bodies().update(keep)
        if prev is None:
            contact_body.PREFIX_CONTACT.pop(h.prefix, None)
        else:
            contact_body.PREFIX_CONTACT[h.prefix] = prev
    return dict(version=SELF_VERSION, drop=sorted(worst), worst_mm={k: round(v * 1000, 1) for k, v in sorted(worst.items())})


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
S01_MASS_KG, S01_STATURE_M = 70.0, 1.676      # the S01 resident, whose body.yaml tone values are per person of this size
G = 9.81
STAND_TONE_MARGIN = 4.0         # standing and upright kneeling: each joint of the stance chain this many times its own toppling
#                               stiffness m*g*h (Winter et al. 1998, J Neurophysiol 80:1211: quiet standing needs an ankle stiffness above m*g*h; a
#                               passive chain of ankle, knee and hip buckled at the knee in the small scene with 1.5 and 3, held with 4)


def stature(h):
    V = [p["V"] for p in h.parts if p["name"] == "skin"][0][:len(h.V)]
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
        k = {"foot": m * G * 0.55 * H / 2, "lowerleg01": 0.85 * m * G * 0.30 * H / 2, "upperleg01": 0.62 * m * G * 0.20 * H / 2}
        return {b: max(STAND_TONE_MARGIN * v / ts, float(sit.get(b, 0))) for b, v in k.items()}
    if posture == "m_kneel":
        k = {"lowerleg01": 0.85 * m * G * 0.33 * H / 2, "upperleg01": 0.62 * m * G * 0.20 * H / 2}
        return {b: max(STAND_TONE_MARGIN * v / ts, float(sit.get(b, 0))) for b, v in k.items()}
    return {}


def member_cfg(model, h, posture):
    """body.yaml with this member's mass, segment split and posture tone."""
    from . import contact_body
    from .body import _geom_volume_samples, _match, config
    r = ROLES[h.role]
    cfg = copy.deepcopy(config())
    cfg["mass_kg"] = float(h.member["mass_kg"])
    cfg["posture_offsets"] = {}
    cfg["posture_tone"] = dict(cfg.get("posture_tone") or {}, **{posture: posture_tone(h, posture)})
    segs = cfg["segments"]
    for s in segs.values():                    # body.yaml's limb centres of mass are adult male data: not for these bodies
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
        vol = {model.body(b).name[len(P):]: _geom_volume_samples(model, gs, seed=b)[1] for b, gs in by_body.items()}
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
            continue                                          # internal blocks meet nothing
        ct = (int(model.geom_contype[g]) & 0xFFFFFFFF) | 1 | ((1 << PERSON_BIT) if slot == 0 else 0)
        ca = (int(model.geom_conaffinity[g]) & 0xFFFFFFFF & ~1) | ((1 << PERSON_BIT) if slot == 1 else 0)
        model.geom_contype[g] = _int32(ct)                   # bit 31 is the sign bit of MuJoCo's int masks
        model.geom_conaffinity[g] = _int32(ca)
        n += 1
    return n


FINGER_ARMATURE_FLOOR = 2e-4     # kg m^2: body.yaml's finger armature (0.0002), as a floor on every finger and metacarpal joint of a member
MEMBER_FINGER_K = 1.0           # N*m/rad at the old person's size (x tone_scale): finger and metacarpal tone floor of every member hand (S05)


def member_body(model, data, h, posture, slot=0, record_forces=True):
    """The member as a dynamic body (roboaide.resident.body.Body) in a built model: mass, segment split, tone scaled to the member,
    posture tone, the member's own contact table, collision with the other people (person_bits, slot 0 or 1). posture names the
    opening (m_stand, m_sit, m_sit_sofa, m_kneel, m_lie, m_lap). The S01 resident's registration (body.body_of) is left as it was."""
    from . import contact_body
    from .body import Body
    if h.prefix not in contact_body.PREFIX_CONTACT:
        contact_body.PREFIX_CONTACT[h.prefix] = member_contact_cfg((getattr(h, "self_contact", None) or {}).get("drop", ()))
    if not hasattr(h, "model") or h.model is not model:
        h.bind(model, data)
    cfg = member_cfg(model, h, posture)
    keep = dict(_bodies())
    try:
        b = Body(model, data, human=h, posture=posture, tone_scale=tone_scale(h), record_forces=record_forces, cfg=cfg)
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
        for side in carry:                     # an arm carrying a person (household_poses.CARRY_K x the holding tone)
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
    if getattr(h, "_hold_legs", False):        # crossed legs keep their posed knee and ankle zeros (floor_cross_sofa: a shin slid out)
        b.extra_hold = list(getattr(b, "extra_hold", [])) + ["lowerleg01", "foot"]
    # every collision block follows its own geom_pos / geom_quat (the seated blend moves them at run time); the compiler's "same frame
    # as the body" shortcut on some of them made a rebuilt opening place those blocks differently from the scene it was settled in
    if hasattr(model, "geom_sameframe"):
        for g in contact_body.geoms_of(model, h.prefix):
            model.geom_sameframe[g] = 0
    mujoco.mj_forward(model, data)                            # the mass matrix with the new armature, for the damping
    b._damping()
    b.member, b.slot = h.member, slot
    # slot None: this member is the room's graded main resident (S06's infant, S05's child): its blocks keep the resident's
    # collision bits, which already meet both member slots
    b.n_person_bits = person_bits(model, h.prefix, slot) if slot is not None else 0
    q, v = data.qpos.copy(), data.qvel.copy()
    # mj_setConst recomputes the compiler's "same frame" shortcut from the current geom poses; blocks moved at run time (the seated
    # blends of every person in the model, set to 0 by Body) must keep 0, or a changed geom_quat / geom_pos is ignored
    sf = model.geom_sameframe.copy() if hasattr(model, "geom_sameframe") else None
    from roboaide.physics import drag  # re-masks the air-drag rows setConst recomputes
    drag.set_const(model, data)                              # collision masks changed after Body's own setConst
    if sf is not None:
        model.geom_sameframe[:] = np.where(sf == 0, 0, model.geom_sameframe)
    data.qpos[:], data.qvel[:] = q, v
    mujoco.mj_forward(model, data)
    return b


def member_stepper(model, data, members):
    """members: [(human, posture), ...] (at most two). Builds each member's Body (slots in order) and returns fn(): call it after
    every physics step (as resident_stepper's function); fn.bodies = {prefix: Body}. The physics step itself is the room's
    (roboaide.physics.step.step); the members add nothing before it: they do not act."""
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
    """The framework's view of one household member (MujocoBackend(members=[...])): read-outs only, like the resident's port.
    name: how graders and logs call this person (e.g. "carer", "infant"); support: body name of what the member rests on (chair,
    crib ...): moved_m and tilt_deg are measured in its frame (pushing the crib with the baby in it does not move the baby)."""
    body_contact = True

    def __init__(self, name, model, data, human, body, posture, support=None):
        from .person import Resident
        self.name, self.prefix, self.role = name, human.prefix, human.role
        self.R = Resident(model, data, human, body, posture)
        if support:
            self.R._sup = model.body(support).id
            self.R.mark_start()

    def after_physics(self):
        self.R.after_physics()

    def state(self):
        return dict(self.R.state(), role=self.role)

    def proximity(self):
        return self.R.proximity()

    def set_robot_geoms(self, ids):
        self.R.set_robot_geoms(ids)

    def contact_parts(self):
        return dict(self.R.parts)

    @property
    def human(self):
        return self.R.h


def refit_feet(role, more=4, verbose=True):
    """Improve the published foot blocks of a member (the adult man's feet fitted to 10.8 mm p98, over the 10 mm limit of
    contact_body.LIMIT_M): start from the published foot.L blocks, add up to `more` ellipsoids on the largest uncovered patch (the
    S01 fit's own extra step, contact_body.fit) while the foot's p98 is above 0.8 x the limit, optimise again with the neighbours'
    skin (its second pass), mirror to foot.R and publish the rest set with the new feet. The blocks of every other bone, the
    seated set, the palm pads and the self-collision table are unchanged (the new blocks are appended after the old indices).
    The member's openings must be made again afterwards (its feet changed)."""
    from . import contact_body
    h = member_human(role, "m_")
    h.allow_contact_fit = True
    stored = contact_body._stored(h, "rest", contact_body.VERSION)["bones"]

    def absolute(name, ps):
        hd = h.heads[h.idx(name)]
        return [contact_body._as_np(dict(q, **{k: (np.asarray(q[k]) + hd).tolist() for k in ("a", "b", "c") if k in q})) for q in ps]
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
    fixed2 = [p for n, ps in absb.items() if not n.startswith("foot.") for p in ps if contact_body._near(p, lo2 - 0.04, hi2 + 0.04)]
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
    h2 = make_member(role, "m_")
    rep, _ = contact_body.measure(h2)
    return {g: {k: (round(v * 1000, 1) if isinstance(v, float) and not k.endswith("frac_over") else v) for k, v in r.items()} for g, r in rep.items()}


def _main(argv=None):
    """python -m roboaide.resident.household fit <role> ...: build each member, fitting and publishing its contact shapes where
    they are missing (roboaide/resident/data/contact_shapes_bodies.json (row <quantized hash>)); prints the fit report."""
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
        h = make_member(role, "m_")
        rep, _ = contact_body.measure(h)
        print(role, contact_body._skin_qhash(h), f"{time.time() - t0:.0f} s", json.dumps({g: {k: round(v * 1000, 1) if isinstance(v, float) and k != "inside_frac_over" and k != "outside_frac_over" else v
                                                                                                  for k, v in r.items()} for g, r in rep.items()}), flush=True)
        print("  self-collision drops:", h.self_contact["drop"], flush=True)


if __name__ == "__main__":
    _main()
