"""Make the running sink safe."""
from ._d02_controls import Controls
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(26)


class ShutCupboard(History):
    def check(self, b):
        ok, bad = super().check(b)
        other = "north_sink_door_r"
        return (ok and abs(b.data.joint(other).qpos[0]) < .02
                and b.sim.behaviors[other + "_catch"].s["latched"]), bad


class Request(Controls, ShutCupboard):
    pass


def begin(backend, setup):
    return Request(26, backend, setup)
