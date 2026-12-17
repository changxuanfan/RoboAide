"""Seat the filled pot for cooking later."""
import mujoco
from scipy.spatial.transform import Rotation

from ._d02_water import Water
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
arrange, _ = service(8)


def prepare(backend, setup):
    arrange(backend, setup)
    # Center both protruding tabs between adjacent wall seams. Set this
    # orientation in the sink before settling, keeping both rim tabs clear.
    q = backend.data.joint("rc_pot_pot_free").qpos
    fixed = backend.data.body("rice_cooker_housing").xquat
    align = Rotation.from_quat(fixed, scalar_first=True) * Rotation.from_euler("z", -33.75, degrees=True)
    q[3:] = align.as_quat(scalar_first=True)
    mujoco.mj_forward(backend.model, backend.data)


class Seated(History):
    def check(self, b):
        dev = b.sim.behaviors
        cooker = dev['rice_cooker'].s
        ok = (cooker['pot_seated'] and cooker['lid_closed'] and dev['rice_cooker_lid_latch'].s['latched']
              and .26 <= dev['rc_pot'].s['volume_l'] <= .34 and not dev['tap'].s['flowing']
              and b.data.body('rc_pot_pot').xmat[8] > .98)
        bad = b.sim.fields['liquid'].s['spilled_l'] > .002 or cooker['mode'] != 'off'
        if not ok:
            return ok, bad
        pot = b.data.body("rc_pot_pot")
        housing = b.data.body("rice_cooker_housing")
        x, y, z = housing.xmat.reshape(3, 3).T @ (pot.xpos - housing.xpos)
        # A depressed sensor alone does not identify the object that touched it.
        return (x*x + y*y < .008**2 and .039 < z < .054 and
                self.supported(b, "rc_pot_pot", ["rice_cooker_housing", "rice_cooker_sensor"])), bad


class Request(Water, Seated):
    pass


def begin(backend, setup):
    return Request(8, backend, setup)
