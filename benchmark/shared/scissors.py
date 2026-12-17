"""Collision surfaces for the two articulated handle loops that have only inertia.

The thin contact centre lines follow cross sections of the corresponding look
meshes, in local millimetres after conversion from glTF Y up to Z up. The
interior of each loop stays open. Explicit inertials remain authoritative.
"""
import re

# Body suffix, section centre Z, radius and ordered loop samples (millimetres).
_LOOPS = {
    "b01_right": (3.0, 1.65, (
        (7, -69), (9, -75), (15, -78.5), (21, -77), (26, -72),
        (29, -61), (28, -50), (24, -40), (18, -34), (10, -34),
        (8, -42), (8, -55),
    )),
    "e01_left": (6.1, 2.5, (
        (-9, -77), (-10, -84), (-15, -90), (-23, -92), (-31, -89),
        (-35, -82), (-35, -70), (-33, -58), (-28, -47), (-23, -41),
        (-17, -39), (-11, -44), (-10, -56),
    )),
}
_HANDLE = re.compile(
    r'<body name="([^"]*_sm_utensils_scissors_(b01_right|e01_left)_handle_obj_00)"[^>]*>'
    r'([^<]*(?:<(?:joint|inertial)\b[^>]*/>\s*)+)</body>'
)


def add_grips(world):
    """Fill only bare handle bodies, skipping any already equipped with geometry."""
    def augment(match):
        name, key, elements = match.groups()
        if "<inertial " not in elements or "<joint " not in elements:
            return match[0]
        z, radius, xy = _LOOPS[key]
        pieces = []
        for index, (a, b) in enumerate(zip(xy, xy[1:] + xy[:1])):
            line = " ".join(f"{v * .001:.6f}" for v in (*a, z, *b, z))
            pieces.append(
                f'<geom name="{name}_loop_{index}" type="capsule" fromto="{line}" '
                f'size="{radius * .001:.6f}" group="3" mass="0" friction="0.25 0.003 0.0001"/>'
            )
        return match[0][:-7] + "".join(pieces) + "</body>"
    return _HANDLE.sub(augment, world)
