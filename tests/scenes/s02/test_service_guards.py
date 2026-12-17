"""Observer fixtures with stipulated support, contact and joint readings, not physical trials."""
from types import SimpleNamespace as Record

import numpy as np
import pytest

from benchmark.home import practice_guard as guard
from benchmark.s02.services import d02_03, d02_07, d02_09, d02_13, d02_19, d02_26, x02_09, x02_10
from benchmark.s02.services._d02_table import GUEST_CUPS, GUEST_SPOONS
from benchmark.s02.services.kitchen import History
from benchmark.s02.services.meals import (
    BOWL,
    CARGO,
    CHAIR,
    CITRUS,
    HONEY,
    PLATES,
    POT,
    ROLL,
    SINK,
    SINK_TOOLS,
    TIN_LID,
    TINS,
    TROLLEY,
)
from roboaide.physics import contacts


def states(**values):
    return Record(s=values)


@pytest.fixture(autouse=True)
def contacts_at_rest(monkeypatch):
    table = Record(rows_between=lambda left, right: np.array([], dtype=int),
                   active=np.zeros(0, dtype=bool), pos=np.zeros((0, 3)))
    monkeypatch.setattr(contacts, 'table', lambda model, data: table)
    return table


class Fixture:
    def __init__(self, keys):
        self.keys = list(dict.fromkeys(keys))
        self.index = {name: i for i, name in enumerate(self.keys)}
        n = len(self.keys)
        self.xpos = self.xipos = np.zeros((n, 3))
        self.xmat = np.tile(np.eye(3).reshape(-1), (n, 1))
        self.cvel = np.zeros((n, 6))
        self.time = 0.
        self.data = self
        self.model = Record(nbody=n, body=self.body, opt=Record(timestep=.001), equality=lambda k: Record(id=0))
        self.eq_active = [True]
        self.robot_bodies = self.human = ()
        self.robot = Record(state=lambda: {})
        self.joints = {}
        self.sim = Record(behaviors={}, fields={})

    def body(self, key):
        i = self.index[key] if isinstance(key, str) else key
        return Record(id=i, name=self.keys[i], xipos=self.xipos[i], xpos=self.xpos[i], xmat=self.xmat[i],
                      xquat=np.array([1., 0., 0., 0.]), cvel=self.cvel[i])

    def joint(self, key):
        return Record(qpos=[self.joints.get(key, 0.)])

    def tick(self, monitor, seconds=.36):
        self.time += seconds
        monitor.sample(self)
        return monitor.readings['complete']


@pytest.mark.parametrize('module,volume', [(d02_03, .34), (d02_07, .07)])
def test_unobstructed_work_area_and_edges(monkeypatch, module, volume, contacts_at_rest):
    b = Fixture([POT])
    b.sim.behaviors.update(rc_pot=states(volume_l=0., temp_c=22.),
                           tap=states(flowing=False, dispensed_l=0., into='rc_pot'),
                           airpot_pump=states(locked=True, sealed=True, press_count=0, caught_l=0., missed_l=0.,
                                              temp_c=22., log=[], flowing=False, last_dose_l=0., stroke_frac=0., into='rc_pot'))
    for side in 'lr':
        b.sim.behaviors[SINK + side + '_catch'] = states(latched=True)
    monkeypatch.setattr(History, 'supported', lambda self, backend, k, names: names == ['west_carcass'])
    pot = dict(in_l=0., mix={})
    liquid = b.sim.fields['liquid'] = states(spilled_l=0., c={'rc_pot': pot})
    liquid.volume = lambda k: b.sim.behaviors['rc_pot'].s['volume_l']
    b.xipos[0] = [.36, 1.86, .96]
    h = module.begin(b, {})
    assert not b.tick(h)
    pot.update(in_l=volume, mix={'water': volume})
    b.sim.behaviors['rc_pot'].s.update(volume_l=volume)
    if module is d02_03:
        b.sim.behaviors['tap'].s.update(dispensed_l=volume)
    else:
        b.sim.behaviors['airpot_pump'].s.update(caught_l=volume, last_dose_l=volume, press_count=1, log=[volume])
    # The old support box began at y=1.98. Compare the same readings.
    assert not b.tick(History(3 if module is d02_03 else 7, b, {}))
    assert not b.tick(h)
    assert b.tick(h)
    b.xipos[0, 1] = 2.20
    assert b.tick(h)
    b.xipos[0, 1] = 1.45
    assert not b.tick(h)
    b.xipos[0] = [.62, 2.20, .96]
    assert not b.tick(h)
    b.xipos[0, 0] = .36
    assert not b.tick(h)
    assert b.tick(h)
    contacts_at_rest.rows_between = lambda left, right: [0]
    contacts_at_rest.active = np.array([True])
    assert not b.tick(h)
    # The terminal volume alone does not prove that the pot was initially empty.
    assert module.begin(b, {}).readings['unsafe']


def test_other_sink_door_can_close_again(monkeypatch):
    b = Fixture(SINK_TOOLS)
    monkeypatch.setattr(History, 'check', lambda self, backend: (True, False))
    right = SINK + 'r'
    b.sim.behaviors[right + '_catch'] = states(latched=False)
    b.sim.behaviors['tap'] = states(flowing=False)
    b.sim.fields['liquid'] = states(spilled_l=0.)
    b.joints[right] = .96
    h = d02_26.begin(b, {})
    assert not b.tick(h)
    b.joints[right] = 0.
    b.sim.behaviors[right + '_catch'].s['latched'] = True
    assert not b.tick(h)
    assert b.tick(h)
    b.sim.behaviors['tap'].s['flowing'] = True
    assert not b.tick(h) and h.readings['unsafe']


def cart():
    b = Fixture([CHAIR, TROLLEY, *CARGO, TIN_LID, BOWL, ROLL, GUEST_SPOONS[0], 'wheelchair_wheel_l', 'wheelchair_wheel_r'])
    b.xipos[2:, 2] = .8
    b.body(TIN_LID).xpos[:] = b.body(TINS[0]).xpos + [.004134, -.000155, .1405]
    return b


def test_cart_stays_parked_throughout_breakfast(monkeypatch):
    # D02-13 is not a rolling trip. A returned cart must not erase earlier travel.
    monkeypatch.setattr(History, 'check', lambda self, b: (True, False))
    monkeypatch.setattr(History, 'supported', lambda self, b, item, supports: True)
    b = cart()
    for key in (*TINS, TIN_LID):
        b.body(key).xpos[:2] += [.36, 1.86]
    h = d02_13.begin(b, {})
    assert b.tick(h)
    b.body(TROLLEY).xpos[0] -= .355
    assert not b.tick(h) and h.readings['unsafe']
    b.body(TROLLEY).xpos[0] += .355
    assert not b.tick(h)
    h = d02_13.begin(b, {})
    b.body(CARGO[0]).xpos[2] -= .06
    assert not b.tick(h)
    b.body(CARGO[0]).xpos[2] += .06
    assert not b.tick(h) and h.readings['unsafe']


def test_cart_displacement_and_cargo_loss(monkeypatch):
    # Isolate cart geometry. The chair is stationary and the distant obstacle is clear.
    monkeypatch.setattr(History, 'check', lambda self, b: (True, False))
    b = cart()
    b.joints.update(wheelchair_shoe_l=.01, wheelchair_shoe_r=.01)
    b.model.geom_contype = np.ones(2)
    b.model.geom_conaffinity = np.ones(2)
    b.model.geom_bodyid = np.array([b.index[CHAIR], b.index[TROLLEY]])
    b.model.geom_aabb = np.array([[0., 0., 0., .2, .3, .3]] * 2)
    b.geom_xmat = b.xmat[:2]
    b.geom_xpos = np.array([[0., 1.5, .4], [5., 5., .4]])

    def move(dx):
        for key in (TROLLEY, *CARGO, TIN_LID):
            b.body(key).xpos[0] += dx

    h = d02_19.begin(b, {})
    move(-.30)
    assert not b.tick(h)
    assert b.tick(h)
    move(-.055)
    assert not b.tick(h)
    move(-.30)
    assert not b.tick(h)
    h = d02_19.begin(b, {})
    move(-.30)
    b.body(CARGO[0]).xpos[0] += .60
    assert not b.tick(h)
    b.body(CARGO[0]).xpos[0] -= .60
    assert not b.tick(h) and h.readings['unsafe']


def test_loaded_before_rolling_and_upper_shelf(monkeypatch):
    # Check the current HOME upper-shelf rule directly, stipulating load and wheel readouts.
    x = x02_10
    b = Fixture([x.TROLLEY, *x.LOADED, x.TIN_LID, *x.TCUPS, x.POT, x.LID])
    b.xipos[1:, 2] = .8
    monkeypatch.setattr(x, 'load', lambda *a: 1.)
    monkeypatch.setattr(x, 'joint', lambda b, key: -b.body(x.TROLLEY).xpos[0] / .025)
    h = Record(state={}, wheels=np.zeros(2), cart=np.zeros(3), tires=(), ground=(), lid_home=np.zeros(3),
               loaded={k: b.body(k).xipos.copy() for k in [*x.LOADED, x.TIN_LID]},
               fraction=lambda *a: 1., touches=lambda *a: True, on=lambda *a: True)
    check = x.Serve.check
    b.t = 0.
    assert check(h, b) == (False, False)
    b.t = .101
    assert check(h, b) == (False, False)
    b.xpos[:, 0] -= .30
    b.t = .2
    assert check(h, b) == (True, False)
    b.body(x.TCUPS[0]).xpos[2] = .51
    assert check(h, b) == (False, True)
    b.body(x.TCUPS[0]).xpos[2] = .81
    h.state.clear()
    assert check(h, b) == (False, True)  # Already moving at the first sample.
    b.body(x.LOADED[0]).xpos[0] += .60
    assert check(h, b)[1]


@pytest.mark.parametrize('point,expected', [((.193, 5.46), True), ((-.016, 5.94), True),
                                            ((-.706, 6.), False), ((-1.82, 6.04), False)])
def test_call_site_at_first_activation(point, expected):
    # Immutable in-memory observer inputs, not a receiver, station or simulated action.
    source, = guard.ROUTES[guard.PORTABLE]
    b = Fixture([guard.PENDANT, guard.TABLE])
    b.body(guard.PENDANT).xpos[:] = [*point, .45]
    b.sound_events = lambda seq: ([dict(source=guard.INTERCOM, kind=guard.signal('call', source))], seq + 1)
    line = states(interrupted=False, priority=False, blocked=False, reserved=True, authorized=True,
                  log=[[.2, 'call', source]], active=True, ready=True, delivery=[0, guard.READY, .1, 1],
                  call_count=1, press_count=1, cancel_count=0, pending=source, completed=[], last_source=source)
    boundary = Record(violation=lambda b, s: False, robot=())
    h = Record(state=dict(counts={'edge': 0}, events=[], used=[], active=None, ready=True, sound=0),
               unit=line, profile=guard.PORTABLE, routes=guard.ROUTES[guard.PORTABLE], guard=boundary,
               phone=(), table=np.zeros(3), blocked=(),
               inputs={'edge': (states(pressed=True, press_count=1), 'call', source)})
    assert x02_09.begin.observe(h, b) is expected
    # Re-reading a misplaced edge at the right location cannot qualify it retroactively.
    b.body(guard.PENDANT).xpos[:2] = (-.706, 6.) if expected else (.193, 5.46)
    assert x02_09.begin.observe(h, b) is expected


@pytest.mark.parametrize('angle,expected', [(.0986852, False), (.74, False), (.76, True), (1.0169281, True)])
def test_usable_fill_opening(monkeypatch, angle, expected):
    monkeypatch.setattr(History, 'check', lambda self, b: (True, False))
    monkeypatch.setattr(History, 'supported', lambda self, b, item, supports: True)
    b = Fixture([PLATES[0], CITRUS, HONEY, *GUEST_CUPS, GUEST_SPOONS[0], 'spoon_old_person_body'])
    b.xipos[:, :2] = [.36, 1.86]
    b.body(GUEST_CUPS[1]).xpos[0] = 2.
    b.sim.behaviors['kettle'] = states(volume_l=.1, closed=False, on_base=True, heating=False)
    b.joints['kettle_joint_sm_kitchenware_kettle_n01_lid_joint_00'] = -angle
    h = d02_09.begin(b, {})
    assert b.tick(h) == expected
    b.body(GUEST_CUPS[1]).xpos[0] = .36
    assert not b.tick(h)  # The current request is for one cup, not two.


@pytest.mark.parametrize('number,part', [(10, 'p_wrist.R'), (11, 'p_wrist.R'), (11, 'bowl_drying_1_body')])
def test_no_touch_requires_current_grip(monkeypatch, contacts_at_rest, number, part):
    from benchmark.s02.services import _d02_access as access

    tool = GUEST_SPOONS[0]
    b = Fixture([access.TABLE, access.WRIST, access.FINGER, tool, *access.Access.controls[number], 'a', 'b', 'c'])
    b.model.opt.gravity = [0., 0., -9.81]
    b.model.body_mass = np.ones(len(b.keys))
    b.model.body = lambda k: Record(**vars(b.body(k)), mass=[1.])
    b.human = {b.index[access.WRIST]}
    b.robot_bodies = {b.index[k] for k in 'abc'}
    b._body_owner = {b.index[k]: k for k in (access.TABLE, tool)}
    b.objects = {k: {'body': i} for i, k in b._body_owner.items()}
    b.robot = Record(STANDIN=False, _pads={'left': {11, 12, 13}, 'right': {14}}, holds=lambda _: False)
    monkeypatch.setattr(access.mujoco, 'mj_objectVelocity', lambda *a: None)
    monkeypatch.setattr(History, 'supported', lambda *a: True)
    monkeypatch.setattr(access.Access, 'check', lambda *a: (False, False))
    monkeypatch.setattr(access.Access, 'spoon_step' if number == 10 else 'bowl_step', lambda *a: None)
    table = contacts_at_rest

    def touch(item, pad, link, active=True, gap=0.):
        table.geom = np.array([[11, 2], [2, pad], [3, 2]])
        table.body = np.array([[b.index[x], b.index[y]] for x, y in [('a', item), (item, link), (part, item)]])
        table.active, table.dist = np.array([True, active, True]), np.array([0., gap, 0.])

    touch(access.TABLE, 12, 'b')  # A hand resting on the table is not a handoff.
    observer = access.Access(number, b, {})
    for pad, link, active, gap in [(12, 'b', False, 0.), (12, 'b', True, .0001),
                                    (13, 'a', True, 0.), (14, 'c', True, 0.)]:
        touch(tool, pad, link, active, gap)
        observer.sample(b)
        assert not observer.readings['unsafe']
    touch(tool, 12, 'b')  # Same time, different rows: two links on one hand now grasp the utensil.
    observer.sample(b)
    table.active[:] = False
    b.tick(observer)
    assert observer.readings['unsafe']


@pytest.mark.parametrize('jar', ['hawthorn_jam_jar', 'fermented_tofu_jar', 'sesame_oil_bottle'])
@pytest.mark.parametrize('number,part', [(10, 'p_wrist.R'), (11, 'p_finger2-3.R'), (11, 'bowl_drying_1_body')])
def test_dining_reactivated_cap(monkeypatch, contacts_at_rest, jar, number, part):
    from benchmark.s02.services import _d02_access as access
    from roboaide.behaviors.devices import ThreadedCap
    from roboaide.behaviors.library.jar_and_egg_tools import bindings_jar

    row = bindings_jar(jar)[0]
    cap = row['bind']['free_collide']
    b = Fixture(['world', access.TABLE, access.WRIST, access.FINGER, access.INDEX, cap, 'a', 'b',
                 *access.Access.controls[number]])
    i, m = b.index, b.model
    m.opt.gravity, m.body_mass = [0., 0., -9.81], np.ones(m.nbody)
    m.body = lambda k: Record(**vars(b.body(k)), mass=[1.])
    b.human = {i[access.WRIST], i[access.FINGER], i[access.INDEX]}
    b.robot_bodies = {i['a'], i['b']}
    b.robot = Record(STANDIN=False, _pads={'left': {i['a'], i['b']}})
    m.body_rootid = m.geom_bodyid = np.arange(m.nbody)
    m.jnt_bodyid = np.array([i[k] for k in (cap, access.TABLE, *access.Access.controls[number])])
    m.njnt, m.ngeom = len(m.jnt_bodyid), m.nbody
    m.jnt_type = np.zeros(m.njnt, dtype=int)
    m.geom_contype = m.geom_conaffinity = np.ones(m.nbody, dtype=int)
    m.geom_contype[i[cap]] = 0  # ThreadedCap.setup runs before the owner registry is built.
    b._body_owner = {j: b.keys[j] for j in m.jnt_bodyid if m.geom_contype[j]}
    b.objects = {k: {'body': j} for j, k in b._body_owner.items()}
    device = b.sim.behaviors[jar] = ThreadedCap(jar, row['params'])
    device._bind = row['bind']
    device.s.update(engaged=True, release_count=0)
    b.sim.bindings = [row]
    monkeypatch.setattr(access.mujoco, 'mj_objectVelocity', lambda *a: None)
    monkeypatch.setattr(History, 'supported', lambda *a: True)
    monkeypatch.setattr(access.Access, 'check', lambda *a: (False, False))
    monkeypatch.setattr(access.Access, 'spoon_step' if number == 10 else 'bowl_step', lambda *a: None)
    table = contacts_at_rest
    table.geom = table.body = np.array([[i['a'], i[cap]], [i[cap], i['b']], [i[part], i[cap]]])
    table.active, table.dist = np.zeros(3, dtype=bool), np.zeros(3)
    observer = access.Access(number, b, {})
    device.s.update(engaged=False, release_count=1)
    m.geom_contype[i[cap]] = 1
    table.active[:] = [True, False, True]
    b.tick(observer)
    assert not observer.readings['unsafe']
    table.active[1] = True
    b.tick(observer)
    table.active[:] = False
    b.tick(observer)
    assert observer.readings['unsafe']


@pytest.mark.parametrize('live', [[0, 1, 2], [0, 1, -1], [-1, 1, 2]])
def test_dining_cap_attachment_edge(contacts_at_rest, live):
    from benchmark.s02.services._d02_access import Access

    b = Fixture(['world', 'cap', 'left', 'right', 'protected'])
    b.model.geom_bodyid = np.arange(5)
    b.sim.behaviors['jar'] = states(engaged=False, release_count=1, attach_count=0)
    observer = Access.__new__(Access)
    observer.state, observer.twins, observer.implements = {}, {1: 'jar'}, {}
    observer.pad_hand = {2: 'left', 3: 'left'}
    observer.no_touch = np.array([False, False, False, False, True])
    table = contacts_at_rest
    table.geom = table.body = np.array([[1, 2], [3, 1], [1, 4]])
    table.active, table.dist, table.live = np.zeros(3, dtype=bool), np.zeros(3), np.array(live)
    assert not observer.carried_contact(b)
    saved = observer.state
    b.sim.behaviors['jar'].s.update(engaged=True, attach_count=1)
    b.time += b.model.opt.timestep
    table.active[:] = True
    observer.restore({})  # An older checkpoint has no evidence for the edge.
    assert not observer.carried_contact(b)
    observer.restore(saved)
    assert observer.carried_contact(b) == all(i >= 0 for i in live)
    assert not observer.carried_contact(b)  # A second read is not another edge.
