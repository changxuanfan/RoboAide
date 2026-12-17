"""Secure both objects in the drawer before tucking the stool."""

from .local import prepare_case
from .stool import StoolService

SCENE_STATE = "standing"
OPTIONS = {"s05_child": True}
SETUP = {"settle_s": 2.2}


def prepare(backend, setup):
    prepare_case(backend, 30)


def begin(backend, setup):
    return StoolService(backend, 30)
