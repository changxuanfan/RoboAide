"""Outside handles are mounted in the apartment shell. Local equipment stays in the nursery."""
from .apartment import Transfer, _Nursery
from .apartment import prepare as regular


def prepare(b, setup):
    setup["keep_awake"] = [b.model.body(i).name for i in range(b.model.nbody)
                           if b.model.body(i).name.startswith("shell_win_s06_e_")]
    regular(b, setup)


class WindowRoom(_Nursery):
    def __init__(self, b):
        super().__init__(b)
        self.shell = b.sim.rooms["home"].behaviors

    def obs(self, key):
        if key.startswith("win_s06_"):
            unit, field = key.rsplit(".", 1)
            return self.shell[unit].s[field]
        return super().obs(key)


class Secured(Transfer):
    def initialize(self, b):
        super().initialize(b)
        self.room = WindowRoom(b)
