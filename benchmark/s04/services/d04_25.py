"""Urgent simulated request. A long shower pull is never a resettable drill."""

from .care import guarded
from .checks import Monitor, panel
from .cords import Terminal, line_status, reserve, start_line

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}
prepare = reserve


class Alert(Monitor):
    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.state["line"] = start_line(b, setup)
        self.terminal = Terminal(b, "cord_shower")

    def check(self, b):
        bad, active = line_status(b, self.state["line"])
        self.veto(bad)
        if not self.state.get("called"):
            loaded = self.terminal.sample(b, self.state)
            if panel(b)["call_count"]:
                self.veto(not loaded)
                self.state["called"] = True
        return bool(active and self.state.get("called") and self.terminal.load(b) < 0.1)


@guarded
def begin(b, setup):
    return Alert(b, setup)
