"""Protect the chess piece and leave the die ready."""

from .local import begin_case, prepare_case

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 6)


def begin(backend, setup):
    return begin_case(backend, 6)
