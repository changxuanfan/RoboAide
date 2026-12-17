"""Split the four coarse tea-cup wall sectors that catch the lid rim."""

import math
from xml.etree import ElementTree


def split_wall(fragment, key):
    """Cover each 45° sector with two copies of the adjacent 22.5° hull.

    A single convex chord spans the mouth just below the rim and wedges
    the loose lid. Keep the old sectors only as inertia contributors.
    """
    root = ElementTree.fromstring(f"<root>{fragment}</root>")
    cup = root.find(f".//body[@name='{key}_cup']")
    segment = cup.find(f"geom[@name='{key}_cup_lvA_0']")
    for sector, angle in ((3, 22.5), (6, 112.5), (9, 202.5), (10, 292.5)):
        coarse = cup.find(f"geom[@name='{key}_cup_lvA_{sector}']")
        coarse.attrib.update(contype="0", conaffinity="0", rgba="0 0 0 0")
        for index in range(2):
            a = math.radians(angle + 22.5 * index) / 2
            fine = ElementTree.SubElement(cup, "geom", segment.attrib.copy())
            fine.attrib.pop("density")
            fine.attrib.update(name=f"{key}_wall_{sector}_{index}", mass="0",
                               quat=f"{math.cos(a)} 0 0 {math.sin(a)}")
    return "".join(ElementTree.tostring(child, encoding="unicode") for child in root)
