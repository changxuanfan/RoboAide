import mujoco

from benchmark.home.service import configure

from . import apartment as r

SCENE_STATE = 'x02'
OPTIONS = {}
SETUP = dict(settle_s=0.6)
LOUNGE = r.LOUNGE
KITCHEN = r.KITCHEN
REFERENCE = (1.60, 1.12)


def prepare(b, setup):
    q = b.data.joint(LOUNGE + 'radio_free').qpos
    q[0] += .12
    w, x, y, z = q[3:]
    q[3:] = [-z, -y, x, w]
    # This gravity-loaded assembly reaches its soft stop only after more than
    # one sleep interval. Let the entire native assembly settle during warm-up.
    # Restore the original policy before the first monitor reading. No change
    # to gravity, actuation, contacts, limits, or the displacement veto.
    unit = 's05/bedside_radio_radio'
    tree = int(b.model.body_treeid[b.model.body(unit).id])
    setup['warm_tree'] = tree, int(b.model.tree_sleep_policy[tree])
    b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    configure(b, setup, dict(seat_origin=r.CHAIR,
                             opening={LOUNGE + 'tuning': REFERENCE[0], LOUNGE + 'volume': REFERENCE[1]},
                             keep=[LOUNGE + 'radio', KITCHEN + 'radio', unit]))


def begin_capture(b, setup):
    # The setup-only sleep override ends at the same instant in both modes.
    tree, policy = setup.pop('warm_tree')
    b.model.tree_sleep_policy[tree] = policy
