"""Count the row through blue."""

from .critical import Counting
from .local import prepare_case

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 28)


def begin(backend, setup):
    return Counting(backend, 28)
