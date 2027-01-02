"""S01's decor:
  - bed wall (W, x = -1.8): a wall-to-wall wallcovering, the ink-wash landscape decor_s01_crich (Qwen-Image 2.1, CC BY-NC 4.0,
    "Built with Qwen"; library/materials/decor_s01_crich/material.json), y -2.70..1.33, z 0.93..2.57, 1.5-3 mm on the wall face;
    tile 4.10 m from y -2.70, art bottom at z 0.92; 30 mm oak trims at its top, at the bathroom-opening edge and in the SW corner;
  - an oak wainscot 0..0.88 m on all four walls (a 0.5-2 mm veneer layer) and an oak dado rail 0.88..0.93 m, 18 mm proud. The rail
    stops at the openings and behind furniture that stands against the wall at its height (RAIL_GAPS);
  - a linen pinboard (kit linen_natural; the preview's drawn cards are replaced by the real notices) on the north wall between the
    mirror and the door: x -0.64..-0.14, z 1.00..1.55, 12 mm, 15 mm oak frame. The four notices (daily schedule, bed card, fall
    notice, clipboard) are pinned on it (their layout is fixed in the code below);
  - a framed bird-and-flower painting where the scroll used to hang on the south wall: x 1.55..1.95, z 1.13..1.71, 22 mm walnut frame.
The thin layers (wallcovering, wainscot) are look only. The rail, the trims, the pinboard and the frames are look and collision
(group 3 boxes of the same size): things can rest against them as against the real ones.
Textures are bound by material name through look["textures"] (world-space box projection, the shells' rule)."""

import json
import os

X0, X1, Y0, Y1 = -1.8, 2.0, -2.7, 2.7
MURAL = dict(art="decor_s01_crich", y=(-2.70, 1.33), z=(0.93, 2.57), tile_y=(-2.70, 1.40), z0=0.92, tile=4.10)
PINBOARD = dict(x=(-0.64, -0.14), z=(1.00, 1.55), depth=0.012, frame=0.015, frame_depth=0.018)
PAINTING = dict(x=(1.55, 1.95), z=(1.13, 1.71), depth=0.012, frame=0.022, frame_depth=0.025)
RAIL = dict(z=(0.88, 0.93), depth=0.018)
# wall runs of the wainscot and the rail: (wall, wall coordinate, from, to); the bathroom opening (W, y > 1.33), the door's architraves
# (N, x 0.53..1.67) and the window (S, x -0.965..0.965: the rail only, the sill is at 0.90) stay clear
RUNS = (("W", X0, Y0, 1.33), ("E", X1, Y0, Y1), ("S", Y0, X0, X1), ("N", Y1, X0, 0.53), ("N", Y1, 1.67, X1))
# the rail stops where something stands or hangs against the wall at its height (measured in the built room): the nurse-call
# panel's pull (W y -1.12..-1.08), the desk with its socket plate (E y -2.58..-1.52), the TV socket plate (E y -0.82..-0.74) and the
# wardrobe (E y 0.45..1.25); each gap 1-2 cm wider than the thing
RAIL_GAPS = {"W": [(-1.14, -1.06)], "E": [(-2.70, -1.50), (-0.84, -0.72), (0.43, 1.27)]}


def _box(wall, wc, h0, h1, z0, z1, d0, d1):
    if wall == "W":
        return (wc + d0, h0, z0), (wc + d1, h1, z1)
    if wall == "E":
        return (wc - d1, h0, z0), (wc - d0, h1, z1)
    if wall == "S":
        return (h0, wc + d0, z0), (h1, wc + d1, z1)
    return (h0, wc - d1, z0), (h1, wc - d0, z1)


def _cut(a, b, gaps):
    out, p = [], a
    for g0, g1 in sorted(gaps):
        if g1 <= p or g0 >= b:
            continue
        if g0 > p:
            out.append((p, g0))
        p = max(p, g1)
    if p < b:
        out.append((p, b))
    return [(p, q) for p, q in out if q - p > 0.02]


def parts():
    """[(name, lo, hi, material, collides)]"""
    P = []

    def add(name, wall, wc, h0, h1, z0, z1, d0, d1, mat, col):
        lo, hi = _box(wall, wc, h0, h1, z0, z1, d0, d1)
        P.append((name, lo, hi, mat, col))

    def frame(name, wall, wc, h0, h1, z0, z1, w, d, mat):
        add(f"{name}_top", wall, wc, h0 - w, h1 + w, z1, z1 + w, 0.0, d, mat, True)
        add(f"{name}_bottom", wall, wc, h0 - w, h1 + w, z0 - w, z0, 0.0, d, mat, True)
        add(f"{name}_left", wall, wc, h0 - w, h0, z0, z1, 0.0, d, mat, True)
        add(f"{name}_right", wall, wc, h1, h1 + w, z0, z1, 0.0, d, mat, True)

    for i, (wall, wc, a, b) in enumerate(RUNS):
        add(f"s01_decor_wainscot{i}", wall, wc, a, b, 0.0, 0.88, 0.0005, 0.0020, "decor_s01_wainscot", False)
        spans = ((a, -0.965), (0.965, b)) if wall == "S" else ((a, b),)  # the window frame and sill: x -0.95..0.95
        k = 0
        for p, q in spans:
            for r0, r1 in _cut(p, q, RAIL_GAPS.get(wall, ())):
                add(
                    f"s01_decor_rail{i}_{k}",
                    wall,
                    wc,
                    r0,
                    r1,
                    RAIL["z"][0],
                    RAIL["z"][1],
                    0.0,
                    RAIL["depth"],
                    "decor_s01_oak",
                    True,
                )
                k += 1
    (y0, y1), (z0, z1) = MURAL["y"], MURAL["z"]
    add("s01_decor_mural", "W", X0, y0, y1, z0, z1, 0.0015, 0.0030, "decor_s01_mural", False)
    add("s01_decor_trim_top", "W", X0, y0, y1, z1, z1 + 0.03, 0.0, 0.012, "decor_s01_oak", True)
    add("s01_decor_trim_bath", "W", X0, y1 - 0.03, y1, z0, z1, 0.0, 0.012, "decor_s01_oak", True)
    add("s01_decor_trim_corner", "W", X0, y0, y0 + 0.02, z0, z1, 0.0, 0.012, "decor_s01_oak", True)
    (a, b), (z0, z1) = PINBOARD["x"], PINBOARD["z"]
    add("s01_decor_pinboard", "N", Y1, a, b, z0, z1, 0.0, PINBOARD["depth"], "decor_s01_pinboard", True)
    frame(
        "s01_decor_pinboard_frame", "N", Y1, a, b, z0, z1, PINBOARD["frame"], PINBOARD["frame_depth"], "decor_s01_oak"
    )
    (a, b), (z0, z1) = PAINTING["x"], PAINTING["z"]
    add("s01_decor_painting", "S", Y0, a, b, z0, z1, 0.004, PAINTING["depth"], "decor_s01_birdflower", True)
    frame(
        "s01_decor_painting_frame",
        "S",
        Y0,
        a,
        b,
        z0,
        z1,
        PAINTING["frame"],
        PAINTING["frame_depth"],
        "decor_s01_walnut",
    )
    return P


MATERIALS = {
    "decor_s01_wainscot": "0.72 0.58 0.42 1",
    "decor_s01_oak": "0.70 0.55 0.38 1",
    "decor_s01_walnut": "0.36 0.25 0.18 1",
    "decor_s01_mural": "0.82 0.80 0.74 1",
    "decor_s01_pinboard": "0.80 0.76 0.66 1",
    "decor_s01_birdflower": "0.86 0.84 0.78 1",
}


def xml():
    """(assets, world): the materials, one static body with the look boxes (group 1, no contact) and one small static body per
    collision box (group 3, s01_decor_c<i>). One body per box keeps each box's bounding box tight: a single body spanning all four walls
    overlapped every awake body in the broadphase (all-awake step +1.7 ms of collision)."""
    assets = "".join(f'<material name="{k}" rgba="{v}"/>' for k, v in MATERIALS.items())
    g, cb = [], []
    for name, lo, hi, mat, col in parts():
        c = [(p + q) / 2 for p, q in zip(lo, hi)]
        h = [abs(q - p) / 2 for p, q in zip(lo, hi)]
        pos, size = " ".join(f"{v:.5f}" for v in c), " ".join(f"{v:.5f}" for v in h)
        g.append(
            f'<geom name="{name}" type="box" pos="{pos}" size="{size}" material="{mat}" group="1" contype="0" conaffinity="0"/>'
        )
        if col:
            cb.append(
                f'<body name="s01_decor_c{len(cb)}" pos="{pos}"><geom name="{name}_col" type="box" size="{size}" group="3" '
                f'rgba="0.5 0.5 0.5 0"/></body>'
            )
    return assets, '<body name="s01_decor">' + "".join(g) + "</body>" + "".join(cb)


def _assets_root():
    from robocare import paths

    return paths.ASSETS


def _material(kid):
    root = _assets_root()
    m = json.load(open(os.path.join(root, "library", "materials", kid, "material.json")))
    t = dict(m["look_textures"])
    for k in ("diff", "rough", "nor"):
        t[k] = os.path.join(root, t[k])
    t["space"] = "world"
    return t


def _panel(kid, wall, lo_h, hi_h, z0, tile, normal):
    """A picture or mural on a wall face: the art's tile (side `tile` m) centred on [lo_h, hi_h], its bottom at z0 (box projection in
    world space: upright and unmirrored to a viewer facing the wall; the decor preview's measured rule)."""
    t = _material(kid)
    s = 1.0 / tile
    loc = [0.0, 0.0, -s * z0]
    loc[1 if wall in "WE" else 0] = 0.5 - s * 0.5 * (lo_h + hi_h)
    t.update(scale=s, loc=loc, normal=normal)
    return t


def textures():
    return {
        "decor_s01_oak": _material("oak_rift_oiled"),
        "decor_s01_wainscot": _material("oak_rift_oiled"),
        "decor_s01_walnut": _material("walnut_matte"),
        "decor_s01_mural": _panel(
            MURAL["art"], "W", MURAL["tile_y"][0], MURAL["tile_y"][1], MURAL["z0"], MURAL["tile"], 0.25
        ),
        "decor_s01_pinboard": _material("linen_natural"),
        "decor_s01_birdflower": _panel(
            "decor_s01_birdflower", "S", PAINTING["x"][0], PAINTING["x"][1], PAINTING["z"][0], 0.58, 0.2
        ),
    }
