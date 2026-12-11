"""Comfortable joint ranges of the household members (so that no arm looks turned inward as if broken). The anatomical
limits in data/joints.yaml are how far a joint *can* go; an opening at rest should stay well inside them. COMFORT gives, per joint
axis (bone without its side, axis name as in the records' joints_deg), the range in degrees an opening may use; axes not listed may
use FRACTION of their anatomical range (each side of zero). Fingers and toes are not judged (their curl is set by the hand poses).

check(joints_deg) -> [(bone, axis, value, (lo, hi))] for every axis outside its comfortable range."""
import os

import yaml

FRACTION = 0.9
# the axes that read as unnatural first, with comfortable ranges (deg): forearm rotation (pron, + supination on both sides in the
# records), wrist flexion and deviation, elbow hyperextension, shoulder rotation, knee rotation and flexion, ankle
COMFORT = {
    ("lowerarm01", "pron"): (-72.0, 72.0),        # a hand held out palm up to take something turns about 70 deg; the 87 deg stop read as broken
    ("lowerarm01", "flex"): (-1.0, 145.0),       # an infant's arms rest well flexed; not at the stop (148)
    ("wrist", "flex"): (-50.0, 50.0),
    ("wrist", "dev"): (-15.0, 25.0),
    ("upperarm01", "rot"): (-55.0, 70.0),
    ("lowerleg01", "flex"): (-3.0, 150.0),        # standing: the knee straight (-2 deg is a relaxed lock); kneeling folds it past the
                                                  # free range (the thigh rests on the calf)
    # the model's knee rotation (+-25) and subtalar (+-20) ranges are themselves well inside the comfortable ranges of a flexed knee
    # (about +-35) and of the hind foot (about +-25): a seated foot turning the shank to them is natural; only beyond them fails
    ("lowerleg01", "rot"): (-25.5, 25.5),
    ("foot", "tc"): (-60.0, 13.0),                # kneeling: the instep flat on the floor
    ("foot", "st"): (-20.5, 20.5),
    ("upperleg01", "abd"): (-18.0, 50.0),         # sitting cross-legged opens the hips wide
    ("upperleg01", "rot"): (-40.0, 38.0),
    ("spine01", "flex"): (-12.0, 30.0),           # lying with the head on a pillow curls the upper back
}
# per role: an 8-month-old rests with its elbows fully bent and the hands up by the face or chest (the baby's physiological flexion
# posture), so its elbow may reach the model's stop; a child's and an infant's elbow normally extends 5-10 deg past straight (lying
# with the arms by the sides it rests at the model's -4)
ROLE_COMFORT = {"baby": {("lowerarm01", "flex"): (-5.0, 148.5)},
                # a child's forearm turns further than an adult's (about 90 deg supination); at the adult +-72 his settled receiving
                # palm stayed tilted ~22 deg sideways and the wash cloth slid off it
                "child": {("lowerarm01", "flex"): (-5.0, 145.0), ("lowerarm01", "pron"): (-80.0, 80.0)}}
SKIP = ("finger", "metacarpal", "toe")


def _ranges():
    here = os.path.dirname(os.path.abspath(__file__))
    j = yaml.safe_load(open(os.path.join(here, "data", "joints.yaml")))
    out = {}
    for sec in ("arm", "leg", "trunk", "hand"):
        for b, spec in (j.get(sec) or {}).get("bones", {}).items():
            for ax in spec.get("axes", []):
                if "range_deg" in ax:
                    out[(b, ax["name"])] = tuple(float(x) for x in ax["range_deg"])
    return out


_RANGES = None


def comfort_range(bone, axis, role=None):
    global _RANGES
    if (bone, axis) in ROLE_COMFORT.get(role, {}):
        return ROLE_COMFORT[role][(bone, axis)]
    if (bone, axis) in COMFORT:
        return COMFORT[(bone, axis)]
    if _RANGES is None:
        _RANGES = _ranges()
    r = _RANGES.get((bone, axis))
    if r is None:
        return None
    return (min(0.0, r[0] * FRACTION), max(0.0, r[1] * FRACTION))


def clamp(h, margin=4.0):
    """Every hinge of member h inside its comfortable range, `margin` deg in from its ends (posing: inverse kinematics and the hand
    orientation may otherwise end at a stop; settling moves a joint a degree or two)."""
    import numpy as np
    io = h.jio
    for bone in io.hinge_bones():
        base = bone.rsplit(".", 1)[0] if bone.endswith((".L", ".R")) else bone
        if base.startswith(SKIP):
            continue
        q = io.get_angles(bone).copy()
        for i, axis in enumerate(io.dof_names(bone)):
            role = getattr(h, "role", None)
            r = comfort_range(base, axis, role)
            if r is not None:
                # the margin on the named axes only (the arm, wrist, knee, ankle and hip ranges above); the trunk and the rest just
                # inside their range (a margin there straightened the carer leaning over the changing table and she fell)
                m_ = margin if ((base, axis) in COMFORT or (base, axis) in ROLE_COMFORT.get(role, {})) else 0.0
                lo, hi = r[0] + m_, r[1] - m_
                if lo < hi:
                    q[i] = np.clip(q[i], np.radians(lo), np.radians(hi))
        io.set_angles(bone, q)


def check(joints_deg, role=None):
    bad = []
    for bone, axes in joints_deg.items():
        base = bone.rsplit(".", 1)[0] if bone.endswith((".L", ".R")) else bone
        if base.startswith(SKIP):
            continue
        for axis, v in axes.items():
            r = comfort_range(base, axis, role)
            if r is not None and not (r[0] <= v <= r[1]):
                bad.append((bone, axis, round(float(v), 1), r))
    return bad
