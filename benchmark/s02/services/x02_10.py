"""Load the top deck before rolling; no replacement credit after loss of cargo."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import held, joint, load, local, upright

from .apartment_x_visit import Cargo
from .visits import COFFEE_TRAY, LID, LOADED, LOUNGE, MAT, POT, TABLE, TCUPS, TIN_LID, TOP, TROLLEY

SCENE_STATE = 'x02'
SETUP = {'settle_s': .6}
WHEELS = ('s02/trolley_wheel_fr', 's02/trolley_wheel_fl')


def prepare(b, setup):
    # The opposite mat is the receiving area. Do not stage the old book or
    # magnifier task there, or ask the resident to clear it for the tray.
    configure(b, setup, {'keep': [MAT, TROLLEY, *LOADED, TIN_LID, *TCUPS, POT, LID, COFFEE_TRAY, LOUNGE]})


def moved(s, distance, loaded):
    if distance > .005:
        s['rolling'] = True
    bad = s.get('rolling', False) and not (s.get('loaded', False) and loaded)
    s['loaded'] = bool(loaded)
    return bool(bad)


class Serve(Cargo):
    items = (COFFEE_TRAY, LID, POT, *TCUPS)

    def start(self, b):
        self.anchor(b, TABLE, MAT, LOUNGE)
        self.cart = b.data.body(TROLLEY).xpos.copy()
        self.loaded = {k: local(b, TROLLEY, b.data.body(k).xipos) for k in [*LOADED, TIN_LID]}
        self.wheels = np.array([joint(b, k) for k in WHEELS])
        self.ground = np.array([i == 0 or n.startswith('world__cell') for i, n in enumerate(self.names)])
        self.tires = np.array([n.startswith('s02/trolley_wheel') for n in self.names])
        self.lid_home = local(b, POT, b.data.body(LID).xipos)

    def check(self, b):
        cart = b.data.body(TROLLEY)
        delta = cart.xpos - self.cart
        point = lambda k: local(b, TROLLEY, b.data.body(k).xipos)
        support = all(point(k)[2] > .735 and upright(b, k) > .94 and self.fraction(b, k, TROLLEY) >= .8
                      for k in (*TCUPS, POT))
        covered = (np.linalg.norm(local(b, POT, b.data.body(LID).xipos) - self.lid_home) < .012
                   and self.touches(b, LID, POT))
        ready = held(self.state, 'loaded_since', support and covered, b.t, .1)
        bad = moved(self.state, np.linalg.norm(delta), ready) or not covered
        bad |= any(np.linalg.norm(point(k) - p) > (.005 if k == TIN_LID else .015) for k, p in self.loaded.items())
        bad |= load(b, self.tires, self.ground) <= 0. or upright(b, TROLLEY) <= np.cos(np.deg2rad(3))
        angle = np.array([joint(b, k) for k in WHEELS]) - self.wheels
        rolled = np.max(np.abs(.025 * np.abs(angle) - abs(delta[0]))) < .10
        quiet = np.linalg.norm(cart.cvel[:3]) < .05 and np.linalg.norm(cart.cvel[3:]) < .01
        done = (ready and self.state.get('rolling', False) and rolled and quiet and .26 <= -delta[0] <= .34
                and abs(delta[1]) < .08 and self.on(b, COFFEE_TRAY, MAT) and self.on(b, LID, POT)
                and all(self.on(b, k, TROLLEY) for k in (*TCUPS, POT, *TOP)))
        return done, bad


begin = Serve
