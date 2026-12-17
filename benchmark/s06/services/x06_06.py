"""Compare the chair lamps under constant background lighting."""
import math

from .apartment import prepare
from .apartment_x import Mother
from .apartment_x_family import overlap

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
CASE = "s03/f_glasses_case_0_body"
SETUP = {
    "deliver": {CASE: "s06/ottoman_top"},
    "hold": 0.5,
    "near": [CASE],
    "opening": {
        "doors": {"shell_door_s06_": 1.665},
        "stage": {
            "s02/plant_e_body": [6.64, 1.962, 0.0003],
            CASE: [7.28, 4.54, 0.453, 1.0, 0.0, 0.0, 0.0],
        },
    },
    "outcomes": [],
    "keep_awake": ["s06/floor_lamp_lamp", "s06/side_table_lamp_body", "s06/night_light_body"],
    "settle_s": 0.7,
}


class Comparison(Mother):
    def initialize(self, b):
        super().initialize(b)
        self.moon = b.model.body("s06/night_light_body").id
        self.position = b.data.xpos[self.moon].copy()
        self.rotation = b.data.xquat[self.moon].copy()
        if not all(self.room.obs(k + ".lit") for k in ("side_table_lamp_lamp", "floor_lamp_lamp")):
            raise ValueError("Expected both chair lamps on")
        self.lamps = {}
        for name in ("s06/side_table_lamp_body", "s06/floor_lamp_lamp"):
            lamp = b.model.body(name).id
            self.lamps[lamp] = b.data.xpos[lamp].copy(), b.data.xquat[lamp].copy()

    def evaluate(self, b):
        ready, bad = super().evaluate(b)
        met = self.state["met"]
        obs = self.room.obs
        # Keep the background constant; moving a lamp to simulate a brighter bulb cannot earn a presentation.
        fixed = (math.dist(self.position, b.data.xpos[self.moon]) <= 0.01
                 and abs(self.rotation @ b.data.xquat[self.moon]) >= math.cos(math.radians(1.5)))
        met["in_place"] = all(math.dist(pos, b.data.xpos[i]) <= 0.05 and b.data.xmat[i, 8] >= 0.97
                              and abs(rot @ b.data.xquat[i]) >= math.cos(math.radians(5))
                              for i, (pos, rot) in self.lamps.items())
        low = obs("night_light_lamp.lit") and math.isclose(obs("night_light_lamp.brightness"), 0.35)
        met["background"] = bool(fixed and low)
        ready = ready and all(met.values())
        globe = bool(obs("side_table_lamp_lamp.lit"))
        floor = bool(obs("floor_lamp_lamp.lit"))

        bad |= overlap(self.state, ready, globe, floor) or not met["in_place"]
        # Remember complete presentations in either order. A gap in the setup
        # or a second lamp coming on resets any unfinished interval.
        for key, alone in (("globe_only", globe and not floor), ("floor_only", floor and not globe)):
            if self.held(b, key + "_since", ready and alone, 1.0):
                self.state[key] = True
            met[key] = self.state.get(key, False)
        met["globe_off"] = not globe
        met["floor_off"] = not floor
        return all(met.values()), bad or not met["background"]


begin = Comparison
