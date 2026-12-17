"""Pair fruit and biscuits for two."""
from ._d02_table import Table
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(12)


class Request(Table, History):
    pass


def begin(backend, setup):
    return Request(12, backend, setup)
