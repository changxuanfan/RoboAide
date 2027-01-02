"""Physical twist-stop for the sliding head on the nursery lotion bottle."""

import math
from xml.etree import ElementTree


def install(fragment, key):
    """Keep the head on its stop until it clears the 72 degree unlock position."""
    root = ElementTree.fromstring(f"<root>{fragment}</root>")
    # Finite contact compliance at the 72 degree shoulder allows
    # inward slip under combined twist and press. Extend the ledge 0.2 mm.
    angle = math.radians(72.0)
    edge = 0.00125
    radius = 0.014
    left = (radius + edge) * math.cos(angle) + edge * math.sin(angle) - 0.0002
    right = 0.017
    for part, name, pos, size in (
        ("bottle", "camstop", ((left + right) / 2, -0.007, 0.175), ((right - left) / 2, 0.010, 0.011)),
        ("head", "lug", (radius, 0, 0.1886), (edge, edge, 0.002)),
    ):
        body = root.find(f".//body[@name='{key}_{part}']")
        ElementTree.SubElement(
            body,
            "geom",
            name=f"{key}_{name}",
            type="box",
            group="3",
            mass="0",
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            contype="0",
            conaffinity="0",
            rgba="0 0 0 0",
        )
    # Only this internal pair collides. Leave 0.6 mm play when locked,
    # below the 1.8 mm start of pump delivery.
    pair = f'<pair geom1="{key}_camstop" geom2="{key}_lug" condim="1" solref=".002 1" solimp=".95 .99 .00025 .5 2"/>'
    return "".join(ElementTree.tostring(child, encoding="unicode") for child in root), pair
