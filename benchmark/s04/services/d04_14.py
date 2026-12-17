"""Dry two-stream sorting, including the independently opening lid pair."""
import mujoco
import numpy as np

from benchmark.services.measure import joint, local

from .care import guarded
from .grooming import DRY, LOW
from .storage import BASKET, CLEAN, JAR, PACK, SPONGE, USED, Places, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}
TWIN = "f_floor_14_"


def prepare(b, setup):
    # Only the two clean supports need uninterrupted reaction measurements
    # throughout handling of both lids. Keep the relevant bodies in the live
    # solve rather than switching to the sleeping contact cache mid-sample.
    for n in (PACK, CLEAN):
        tree = b.model.body_treeid[b.model.body(n).id]
        if tree < 0:
            raise ValueError("Expected two movable clean items")
        b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    lay(b, {CLEAN: (3.302, 1.005, .471), PACK: (3.307, .795, .471), USED: (.225, 1.72, .451),
            JAR: (3.032, 1.13, 0), SPONGE: (3.025, .809, 0)})


class Sorting(Places):
    slots = {PACK: DRY, CLEAN: LOW, USED: (BASKET, ([2.10, 1.81, .01], [2.59, 2.27, .23])),
             JAR: (TWIN + "bk_l_bucket", ([2.96, .78, .05], [3.55, 1.26, .43])),
             SPONGE: (TWIN + "bk_r_bucket", ([2.96, .55, .05], [3.55, 1.11, .43]))}

    def check(self, b):
        # Keep both clean pieces away from either bucket, including if
        # recovered. Require both of them on dry supports before use.
        done = super().check(b)
        for side in "lr":
            bucket=TWIN+"bk_"+side+"_bucket"
            for n in (PACK,CLEAN,JAR,SPONGE):
                v=local(b,bucket,b.data.body(n).xipos)
                inside=np.linalg.norm(v[:2])<.12 and v[2]<.365
                if n in (PACK,CLEAN):
                    self.veto(inside)
                elif inside:
                    self.veto(not self.state.get("dry") or (side=="l")!=(n==JAR))
            self.veto(abs(joint(b,TWIN+"lid_"+side))>.09 and not self.state.get("dry"))
        self.state["dry"]=all(n in self.readings["placed"] for n in (PACK,CLEAN))
        if not done:
            return False
        for side, n in zip("lr", (JAR, SPONGE)):
            bucket = TWIN + "bk_" + side + "_bucket"
            gap = local(b, bucket, b.data.body(n).xipos)
            if np.linalg.norm(gap[:2]) > .12 or abs(joint(b, TWIN + "lid_" + side)) > .045:
                return False
        return True


@guarded
def begin(b, setup):
    return Sorting(b, setup)
