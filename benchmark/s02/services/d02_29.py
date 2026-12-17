"""Restore bilateral parking restraint."""
from ._d02_controls import Controls
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(29)


class Request(Controls, History):
    pass


def begin(backend, setup):
    return Request(29, backend, setup)
