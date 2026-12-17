"""Hang an actual flexible towel under isolated rail power."""

import numpy as np

from .care import guarded
from .checks import Monitor, device

SCENE_STATE = "towel_rail"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": 2.4}


class Towelling(Monitor):
    def check(self, b):
        towel = b.towel.observables()
        points = b.data.xpos[b.towel.bodies]
        if "vertices" not in self.state:
            self.state["vertices"] = points.tolist()
        moved = np.max(np.linalg.norm(points - self.state["vertices"], axis=1)) > .015
        lowest = float(points[:, 2].min())
        powered = device(b, "rail_heat_switch")["on"]
        if not powered:
            self.state["isolated"] = True
        hung = (towel["@s04.towel_on_rail"] and towel["@s04.towel_at_rest"]
                and towel["@s04.towel_rail_share"] >= .8 and towel["@s04.towel_rail_coverage"] > .90)
        # The main towel report is filtered. In addition inspect every
        # physical sample, including a touch with no measurable lift.
        current = b.towel.support(b._towel_actors())
        clear = not current["touched"]
        stable = hung and clear and current["share"] >= .8 and current["coverage"] > .90
        last_off = self.state.get("isolated") and not self.state.get("powered", True)
        self.veto(lowest < .03 or (powered and (not clear or (moved and not stable)))
                  or (powered and last_off and not self.state.get("hung_before")))
        self.state.update(powered=bool(powered), hung_before=bool(not powered and stable))
        fan = device(b, "bath_fan")
        self.readings["draped"] = bool(hung)
        return bool(self.state.get("isolated") and powered and stable and fan["running"])


@guarded
def begin(backend, setup):
    return Towelling(backend, setup)
