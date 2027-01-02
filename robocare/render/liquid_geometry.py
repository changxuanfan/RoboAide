"""Shared geometry of filled vessels for both rendering backends."""

import numpy as np

# Minimum inside radius at each fill level, in mm above the field bottom.
# Sampled horizontally around the liquid axis in the opaque tea set's look
# meshes. These are surface dimensions, independent of the volume model.
_TEA_PROFILES = {
    ("ct_cup_a_body", "teacup_old_2"): (
        (0.16, 0.32, 0.48, 0.88, 1.36, 2.07, 3.43, 5.26, 7.02, 9.25, 15.15, 39.95, 55.98),
        (19.9, 22.4, 24.1, 26.6, 28.4, 30.0, 32.1, 34.1, 35.4, 36.5, 38.1, 41.1, 44.1),
    ),
    ("ct_cup_b_body", "cup_tea_small"): (
        (0.13, 0.2, 1.13, 4.24, 9.67, 17.23, 26.17, 42.2, 47.1, 51.48),
        (16.8, 17.2, 20.6, 27.1, 32.6, 36.8, 40.2, 45.7, 47.9, 50.4),
    ),
    ("teapot_body", "teapot_celadon"): (
        (
            0.1,
            0.19,
            0.39,
            0.48,
            0.58,
            0.87,
            1.45,
            2.03,
            3.09,
            4.05,
            5.4,
            7.04,
            9.07,
            11.58,
            14.48,
            20.75,
            27.12,
            33.58,
            40.34,
            46.8,
            52.69,
            57.32,
            64.17,
            67.94,
            74.5,
            75.85,
            77.2,
        ),
        (
            24.8,
            28.1,
            32.0,
            33.3,
            34.3,
            36.6,
            39.4,
            41.3,
            43.9,
            45.5,
            47.3,
            49.2,
            51.1,
            52.9,
            54.7,
            57.4,
            59.1,
            59.9,
            59.8,
            58.9,
            57.2,
            55.1,
            50.9,
            48.3,
            42.3,
            41.4,
            41.0,
        ),
    ),
}


# Only these mounts use the calibrated bottom and axis. Keep the room
# prefix on the lookup key so HOME and standalone scenes agree.
def profiles(assets):
    return {
        a["body"].removesuffix("_body"): profile
        for a in assets
        if (profile := _TEA_PROFILES.get((a["body"].removeprefix("s03/"), a.get("object"))))
    }


def liquid_body(s, assets, profiles):
    c, a = np.asarray(s["center"], float), np.asarray(s["axis"], float)
    level = float(s["height"])
    # Only the mounted filter jug. Its volume-equivalent cylinders are wider
    # than its rounded body, especially at the foot (inside radius 41.5 mm).
    # Draw an inscribed core with the field's top level, not a second volume model.
    name = s.get("name") or ""
    if name.rsplit("/", 1)[-1] in ("fjug_res", "fjug_water"):
        jug = name.rsplit("_", 1)[0] + "_jug"
        if any(o.get("body") == jug and o.get("object") == "filter_jug" for o in assets):
            radius = 0.042 if name.endswith("_res") else 0.041
            height = max(level - 0.0002, 0.0001)
            return c + a * (0.00015 + (height - level) / 2), a, min(radius, float(s["radius"])), height
    profile = profiles.get(s.get("name"))
    if profile is None:
        return c - a * 0.0005, a, float(s["radius"]) * 0.97, max(level - 0.0015, 0.0005)
    # A full cylinder cuts through the rounded foot. Draw only the exposed
    # face, following the field axis and top, with a minimum visible film.
    # Allow for 0.1 mm pose rounding on both sides and for the pot's neck.
    top = max(level * 1000.0, 0.4)
    radius = min(np.interp([top - 0.2, top + 0.1], *profile)) - 0.35
    return c + a * ((top - 0.05) * 0.001 - level / 2), a, radius * 0.001, 0.0001
