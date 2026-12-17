"""Place the notebook before offering the lens."""

from .local import begin_case, prepare_case

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True, "s05_open_hand": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 8)


def begin(backend, setup):
    return begin_case(backend, 8)
