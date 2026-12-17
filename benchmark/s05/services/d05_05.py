"""One ball ready to call."""

from .critical import Draw
from .local import prepare_case

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 5)


def begin(backend, setup):
    return Draw(backend, 5)
