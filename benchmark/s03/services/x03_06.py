"""One occupied opening. Match physical settings, not a station or an audio level."""
import math

import mujoco
import numpy as np

from benchmark.home.service import configure
from benchmark.s03.services.reading import Monitor
from benchmark.services.equipment import released
from benchmark.services.measure import mask, support_loads
from roboaide.physics import contacts

from . import apartment as r

SCENE_STATE = 'x02'
OPTIONS = {}
SETUP = dict(settle_s=0.6)
LOUNGE = r.LOUNGE
KITCHEN = r.KITCHEN
REFERENCE = (1.60, 1.12)
UNUSED = ('s03/bs_pocket_radio_', 's04/f_wc_shelf_2_', 'on_wall_shelf_pocket_radio_', 's05/bedside_radio_')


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


def _check(a, b):
    s = a.state
    ok, bad = r.match(a, b)
    wc = b.sim.behaviors['wheelchair'].s
    bad |= not (wc['brake_l'] and wc['brake_r'] and wc['footplate_l'] == wc['footplate_r'] == 'down')
    bad |= np.linalg.norm(b.data.body('wheelchair_frame_r').xpos - s['chair']) > .03
    # Check actual support continuously; a deployed footplate alone is not evidence of load.
    loads = support_loads(b, a.person, a.pads)
    bad |= loads[0] <= 240. or min(loads[1:]) <= 0.
    tab = contacts.table(b.model, b.data)
    sides = tab.body[tab.active & (tab.dist <= 0.)]
    hit = (a.robot[sides[:, 0]] & a.protected[sides[:, 1]]) | (a.robot[sides[:, 1]] & a.protected[sides[:, 0]])
    if hit.any():
        s['forbidden_contact'] = True
    for name, initial in s['protected'].items():
        if abs(r.joint(b, name) - initial) > 1e-4:
            s['changed'] = name
            break
    for name, start in s['centers'].items():
        if np.linalg.norm(b.data.body(name).xipos - start) > .005:
            s['displaced'] = name
            break
    bad |= s['forbidden_contact'] or s['changed'] is not None or s['displaced'] is not None
    ok = ok and abs(r.joint(b, KITCHEN + 'antenna') - math.pi / 2) < .2
    return bool(ok and not bad and released(b) and all(a.resting(b, name, base) for name, base in a.supports)), bool(bad)


def begin_capture(b, setup):
    # The setup-only sleep override ends at the same instant in both modes.
    tree, policy = setup.pop('warm_tree')
    b.model.tree_sleep_policy[tree] = policy


def begin(b, setup):
    begin_capture(b, setup)
    m = b.model
    names = [m.body(i).name or '' for i in range(m.nbody)]
    permitted = (LOUNGE + 'tuning', LOUNGE + 'volume', KITCHEN + 'tuning', KITCHEN + 'volume', KITCHEN + 'antenna')
    controls = {}
    for i in range(m.njnt):
        name = m.joint(i).name or ''
        if not name.startswith((*UNUSED, LOUNGE, KITCHEN)):
            continue
        if name.endswith(('_free', '_pointer')) or m.jnt_type[i] < 2 or name in permitted:
            continue
        controls[name] = r.joint(b, name)
    supports = ((LOUNGE + 'radio', 's03/media_unit_carcass'), (KITCHEN + 'radio', 's02/sideboard_carcass'),
                ('s03/bs_pocket_radio_body', 's03/bookshelf_case'))
    centers = {n: b.data.body(n).xipos.tolist() for n, _ in supports}
    a = Monitor(b, _check, .5, tune=r.joint(b, LOUNGE + 'tuning'), level=r.joint(b, LOUNGE + 'volume'),
                chair=b.data.body('wheelchair_frame_r').xpos.tolist(), centers=centers,
                forbidden_contact=False, changed=None, displaced=None, protected=controls)
    a.supports = supports
    a.robot = np.isin(np.arange(m.nbody), list(b.robot_bodies))
    a.protected = np.array([n.startswith(UNUSED) for n in names])
    a.person = m.body_rootid == m.body('p_root').id
    a.pads = [mask(m, *(i for i, name in enumerate(names) if name.startswith(prefix)))
              for prefix in ('wheelchair_cushion', 'wheelchair_plate_r', 'wheelchair_plate_l')]
    return a
