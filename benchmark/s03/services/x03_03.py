"""Set two lunch places and restore the resident's table bell."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import upright
from roboaide.resident import handover

from .reading import Monitor

SCENE_STATE = "x02"
OPTIONS = {}
SETUP = {"settle_s": 0.6}
TABLE = "s02/table_table"
CONSOLE = "s03/console_carcass"
MATS = ("s02/mat_old_person_body", "s02/mat_n_body")
LENS = "s03/f_magnifier_1_body"
BELL = "s03/f_call_bell_1_body"
BOWL = "s02/bowl_rice_body"
EXISTING = "s02/bowl_old_person_body"
GLASSES = ("s02/glass_old_person_body", "s02/glass_nv_a01_body")
SPOONS = ("s02/spoon_old_person_body", "s02/spoon_2_body")
STAGE = {
    # Park the empty high chair beside the sideboard, clear of the approach.
    "s02/high_chair_chair": [-1.145, 3.85, .001],
    BELL: [5.929, 4.617, .851],
    LENS: [-1.504, 5.573, .761],
    SPOONS[0]: [-3.706, 4.935, .9084],
    SPOONS[1]: [-3.63, 5.025, .901],
    GLASSES[0]: [-3.708, 5.18, .9015],
    GLASSES[1]: [-3.601, 5.19, .9015],
}


def prepare(b, setup):
    # Keep the native x02 dining pose. Moving this chair into the lounge would
    # put the right-hand lunch setting several metres away from its user.
    configure(b, setup, dict(stage=STAGE, keep=[BOWL, EXISTING]))


def begin(b, setup):
    return Monitor(b, lunch, .4, chair=b.data.body("wheelchair_frame_r").xpos.tolist(),
                   bowl=b.data.body(EXISTING).xipos.tolist(),
                   return_spot=b.data.body(BELL).xipos[:2].tolist(),
                   shoulder=b.data.body("p_upperarm01.R").xpos.tolist(),
                   reach=handover.arm_reach(b.resident.h, "R"))


def bell_in_reach(a, b):
    """Seated reach envelope, not a claim that the passive resident can grasp."""
    bell = b.data.body(BELL)
    # For the 159.6 mm handbell use the upper stem as well as the mass centre.
    # Moving the resident towards a distant bell must not enlarge the target.
    stem = bell.xpos + .11 * bell.xmat.reshape(3, 3)[:, 2]
    shoulder = b.data.body("p_upperarm01.R").xpos
    return (all(np.linalg.norm(point - origin) <= a.state["reach"]
                for origin in (a.state["shoulder"], shoulder) for point in (bell.xipos, stem))
            and np.linalg.norm(bell.xpos[:2] - b.data.body(TABLE).xpos[:2]) <= .48)


def lunch(a, b):
    def pos(body):
        return b.data.body(body).xipos

    wc = b.sim.behaviors["wheelchair"].s
    moved = np.linalg.norm(b.data.body("wheelchair_frame_r").xpos - a.state["chair"]) > .03
    bad = (moved or not (wc["brake_l"] and wc["brake_r"])
           or np.linalg.norm(pos(EXISTING) - a.state["bowl"]) > .03)
    # The near mat is the place with the resident's existing rice bowl.
    seat, far = (pos(m)[:2] for m in MATS)
    forward = far - seat
    if np.linalg.norm(forward) < .1:
        return False, bad
    forward = forward / np.linalg.norm(forward)
    right = np.array([forward[1], -forward[0]])
    relative = pos(BELL)[:2] - seat

    def served(item, center, opposite):
        p = pos(item)[:2]
        return (np.linalg.norm(p - center) < min(.4, np.linalg.norm(p - opposite))
                and any(a.resting(b, item, base) for base in (TABLE, *MATS)))

    def pair(items):
        i, j = items
        return ((served(i, seat, far) and served(j, far, seat))
                or (served(j, seat, far) and served(i, far, seat)))

    ok = (a.resting(b, LENS, CONSOLE) and abs(upright(b, LENS)) > .93
          and np.linalg.norm(pos(LENS)[:2] - a.state["return_spot"]) < .065
          and a.resting(b, BOWL, MATS[1])
          and a.resting(b, EXISTING, MATS[0])
          and relative @ right > .15 and abs(relative @ forward) < .22
          and served(BELL, seat, far) and bell_in_reach(a, b)
          and pair(SPOONS) and pair(GLASSES)
          and all(upright(b, n) > .93 for n in (BELL, BOWL, *GLASSES)))
    return bool(ok), bool(bad)
