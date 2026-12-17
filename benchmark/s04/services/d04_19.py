"""Controlled transfer to the palm, not contact on the fingertips alone."""

from .care import guarded
from .handcare import Offer
from .storage import BRUSH, RACK

SCENE_STATE = "shower_seat_rx"
SETUP = {"settle_s": 0.8}


class Brush(Offer):
    items = (BRUSH,)
    shelf = RACK


@guarded
def begin(b, setup):
    return Brush(b, setup)
