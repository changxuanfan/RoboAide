"""A container's inside comes from its asset (bounds across, bottom of the bounds up to the opening frame) and turns with the
container: `inside` holds for a thing stacked on another in a bag, and not for a thing beside a bag turned askew."""
import math
import os

import numpy as np
import pytest

from roboaide import paths
from roboaide.harness.backend import container_regions
from roboaide.harness.predicates import in_region


@pytest.mark.skipif(not os.path.isdir(os.path.join(paths.OBJECTS, "tote_bag_2")), reason="asset pack not fetched")
def test_bag_inside_from_its_asset():
    from roboaide.physics.asset import description
    meta = description("tote_bag_2")
    r = container_regions([{"object": "tote_bag_2", "name": "bag"}, {"object": "tote_bag_2", "name": "x", "fixed": True},
                           {"note": "a row with no object"}])["bag/inside"]
    assert r["body"] == "bag_" + meta["frames"]["opening"]["body"] and r["turns"]
    assert r["hi"][2] == meta["frames"]["opening"]["pos"][2] < meta["bounds"][1][2]      # up to the opening, not the handles


def test_turned_region():
    a = math.radians(45.0)
    R = np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
    p = np.array([1.0, 2.0, 0.5])
    r = dict(frame=(p, R), box=([-0.15, -0.05, 0.0], [0.15, 0.05, 0.17]))
    assert in_region(r, p + R @ [0.12, 0.0, 0.1])            # along the bag, inside
    assert not in_region(r, p + R @ [0.0, 0.12, 0.1])        # beside it: inside its world box, outside the bag
    assert not in_region(r, p + R @ [0.0, 0.0, 0.2])         # above the opening
    assert in_region(dict(lo=[0, 0, 0], hi=[1, 1, 1]), [0.5, 0.5, 0.5])
