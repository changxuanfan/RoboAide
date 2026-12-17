"""One isolated drill at each long cord. Either order, no intervening or repeated alerts."""

from .care import guarded
from .checks import Monitor
from .cords import line_status, reserve, start_line

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}
prepare = reserve


class Drill(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["line"] = start_line(b, setup)

    def check(self, b):
        bad, done = line_status(b, self.state["line"])
        self.veto(bad)
        return done


@guarded
def begin(b, setup):
    return Drill(b, setup)
