"""Prepare a cold lemon and honey station."""
from ._d02_table import Table
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(9)


class Request(Table, History):
    pass


def begin(backend, setup):
    return Request(9, backend, setup)
