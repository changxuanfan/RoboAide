"""Foyer, living room and balcony requests."""

from benchmark.scene import world_pose
from robocare.harness.service import OpeningSpec

OPENINGS = {
    "S03-01": OpeningSpec(".foyer.mail"),
    "S03-02": OpeningSpec(),
    "S03-03": OpeningSpec(".balcony.washer", calibrate_hand=True),
    "S03-04": OpeningSpec(".balcony.detergent", calibrate_hand=True),
    "S03-05": OpeningSpec(".balcony.rail"),
    "S03-06": OpeningSpec(".foyer.walker"),
    "S03-07": OpeningSpec(".foyer.ramp"),
    "S03-08": OpeningSpec(".living.call"),
    "S03-09": OpeningSpec(".living.photo"),
    "S03-10": OpeningSpec(".living.tiles", calibrate_hand=True),
    "S03-11": OpeningSpec(".living.writing"),
    "S03-12": OpeningSpec(".living.filter_check"),
    "S03-13": OpeningSpec(".foyer.keys", calibrate_hand=True),
    "S03-14": OpeningSpec(".living.television"),
    "S03-15": OpeningSpec(".balcony.cane", calibrate_hand=True),
}


def place(b, body, position, quat=None):
    """Set a free root before the gravity settle, retaining orientation unless specified."""
    q = b.data.joint(body + "_free").qpos
    q[:3] = world_pose(b, position)
    if quat is not None:
        q[3:] = quat
