"""Check both displays while the forehead thermometer stays in its dock."""
import math
import re

from .routine import Routine, prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider', 'nursery_service': 'D06-24', 'robot_pose': 'door'}
SETUP = {'outcomes': ['display'], 'hold': 0.5}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1


class DockedDisplay(Routine):
    def initialize(self, b):
        super().initialize(b)
        self.readings_at_start = b.obs("thermo.reading_count")
        self.state.update(pulls=b.obs("thermo.pull_count"), misses=b.obs("thermo.miss_count"))

    def device(self, b, name):
        if name != "display":
            return super().device(b, name)
        state = self.state
        mode = b.obs("thermo.mode")
        measuring = b.obs("thermo.measuring")
        unsafe = (not b.obs("thermo.docked") or bool(b.obs("thermo.aim_target"))
                  or b.obs("thermo.reading_count") > self.readings_at_start)
        pulls = b.obs("thermo.pull_count")
        misses = b.obs("thermo.miss_count")
        if pulls > state["pulls"] and not state.get("busy") and measuring:
            state["pending"] = mode
            state.pop("result", None)
        if state.get("pending") != mode:
            state.pop("pending", None)
        if state.get("result") != mode:
            state.pop("result", None)
        if misses > state["misses"]:
            # The numeric ambient fallback is a display test, never a successful reading.
            state["result"] = state.pop("pending", None)
        state.update(pulls=pulls, misses=misses, busy=bool(measuring))

        text = b.obs("thermo.text")
        shown = (not measuring and b.obs("thermo.on") and state.get("result") == mode
                 and b.obs("thermo.last_mode") == mode and b.obs("thermo.last_error") == "no_target"
                 and not b.obs("thermo.last_target"))
        number = shown and mode == "object" and re.fullmatch(r"[0-9]+\.[0-9]", text)
        if self.held(b, "number_since", bool(number), 0.25):
            state["number_shown"] = True
        # A selector change alone can put a body icon beside the previous number.
        # Require a fresh completed body-mode trigger and its own low indicator.
        released = b.data.joint("forehead_thermometer_trigger").qpos[0] < math.radians(3.6)
        return (state.get("number_shown", False) and shown and mode == "body" and text == "Lo" and released,
                unsafe)


begin = DockedDisplay
