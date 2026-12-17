"""Set the empty reading stand at its second notch."""

from .local import begin_case, prepare_case

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 26)


def begin(backend, setup):
    return begin_case(backend, 26)
