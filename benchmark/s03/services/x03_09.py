import numpy as np

from benchmark.home.service import configure

from .apartment import CHAIR
from .apartment_x_lounge import Apartment, slot
from .reading import joint

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": .6}
K = "s02/sideboard_drawer_1"
H = "s03/console_drawer"
SPARE = "s03/key_tagged_door_spare_key"
FORK = "s02/fork_nv_a012_body"
SPOON = "s02/spoon_2_body"
Q = 2**-.5
STAGE = {SPARE:[-2.068,3.18,.622,Q,Q,0,0],
         FORK:[-3.706,5.005,.902,Q,0,0,Q],SPOON:[-3.591,5.03,.902,Q,0,0,Q]}


def prepare(b,setup):
    configure(b,setup,dict(seat_origin=CHAIR,stage=STAGE,keep=[K,H]))


def inserted(d):
    """Check the spare blade at the two actual keyways, independent of route."""
    # key_tagged_door_spare tip/shoulder and door_entry, mailbox_wall_lockable
    # frames. Both keyways point along local +Y. The exposed blade is 18 mm.
    key = d.body(SPARE)
    axis = -key.xmat.reshape(3, 3)[:, 2]
    tip = key.xpos + .050 * axis
    for name, origin in (("shell_front_door_leaf", (-.453, -.0655, .908)),
                         ("s03/mailbox_wall_lockable_cyl", (.096, -.128, .200))):
        port = d.body(name)
        rot = port.xmat.reshape(3, 3)
        offset = rot.T @ (tip - port.xpos) - origin
        # KeyCylinder alignment. Only count a blade crossing the mouth,
        # not a key carried past the door or brushing the surface.
        if axis @ rot[:, 1] >= np.cos(np.deg2rad(15)) and 0 < offset[1] <= .018:
            if np.hypot(offset[0], offset[2]) <= .0015:
                return True
    return False


def file(a,b):
    p=b.data.body(SPARE).xipos
    bad = inserted(b.data)
    ok = (joint(b,H)<.011 and joint(b,K)<.011 and p[2]<.81 and p[1]>4.56
          and a.resting(b,SPARE,H) and all(a.resting(b,k,K) for k in (FORK,SPOON)))
    if ok:
        lo, hi = a.edges(b, SPARE)
        # Entire collision silhouette inside the console, not just the blade tip.
        fits = lo[1] > 4.56 and hi[1] < 4.80 and hi[2] < .81
        bins = []
        for piece in (FORK, SPOON):
            low, high = a.edges(b, piece)
            bins.append(slot(low[0], high[0], (-2.18, -2.108, -2.027, -1.947, -1.866)))
        ok = fits and None not in bins and bins[0] != bins[1]
    return bool(ok), bool(bad)


def begin(b, setup):
    return Apartment(b, file, .45, cargo=(SPARE, FORK, SPOON), anchors=('s02/sideboard_carcass', 's03/console_carcass'))
