"""Independent physical, receiver-log, and public intercom witnesses for a reserved rehearsal."""
from copy import deepcopy

import numpy as np

from benchmark.services.equipment import released
from benchmark.services.measure import held, load, mask
from roboaide.physics import contacts

from .indirect import Boundary
from .practice import INTERCOM, PENDANT, PORTABLE, READY, ROUTES, SERVICE, WALL, PracticeReceiver, by_chair, signal
from .service import configure

TABLE = 's03/side_table_E_TONSTAD_Side_table_off_white_64x40cm_1'


def receiver(b, setup):
    local = b.sim.rooms['home'].behaviors.get('practice_intercom')
    if ('call' in b.sim.behaviors or not isinstance(local, PracticeReceiver)
            or local is not b.sim.behaviors.get('practice_intercom')
            or SERVICE.get(setup['service']) != local.p['reservation']):
        raise ValueError('Missing dedicated simulated practice installation')
    return local


def prepare(b, setup):
    unit = receiver(b, setup)
    unit.reserve(setup['service'])
    endpoints = set()
    for group in ('call', 'cancel'):
        endpoints.update(value.rsplit('.', 1)[0] for value in unit._bind[group].values())
    m = b.model
    keep = [m.body(int(m.jnt_bodyid[m.joint(n).id])).name for n in sorted(endpoints)]
    if unit.p['reservation'] == WALL:
        configure(b, setup, dict(opening={'s04/bath_door_door': [1.45]}, keep=keep + ['s04/bath_door_leaf']))
    else:
        configure(b, setup, dict(keep=keep + [PENDANT, TABLE]))


def match(state, routes, entries, physical, audible, active, down, ready, delivery=None):
    """A receiver event without its own physical edge and audible cue is not authority."""
    if state['events'] != entries[:len(state['events'])]:
        return False
    fresh = entries[len(state['events']):]
    if down > 1 or len(fresh) != len(physical) or len(fresh) > 1:
        return False
    if ready and not state['ready']:
        if READY not in audible or fresh:
            return False
        state['ready'] = True
    if fresh:
        # Independently demand the preceding authorization, source or reset in a
        # distinct previous reply. Raw observer polling is never a receipt.
        previous = state['events']
        expected = signal(*previous[-1][1:]) if previous else READY
        if (not delivery or delivery[:2] != [len(previous), expected]
                or delivery[3] <= state.get('receipt', 0)
                or (previous and delivery[2] != previous[-1][0])):
            return False
        state['receipt'] = delivery[3]
        when, action, station = fresh[0]
        if delivery[2] >= when:
            return False
        if not state['ready'] or physical[0] != (action, station):
            return False
        if state['events'] and when <= state['events'][-1][0]:
            return False
        if action == 'call' and station in routes and not state['active'] and station not in state['used']:
            state['active'] = station
        elif action == 'cancel' and state['active'] and routes[state['active']] == station:
            state['used'].append(state['active'])
            state['active'] = None
        else:
            return False
        if signal(action, station) not in audible:
            return False
        state['events'].append(list(fresh[0]))
    return bool(active) == bool(state['active'])


def begin_capture(b, setup):
    # Validate the settled installation and arm its device just as online. The
    # receiver owns the sound listener; discard the unused scoring history.
    Rehearsal(b, setup)


class Rehearsal:
    def __init__(self, b, setup):
        self.unit = receiver(b, setup)
        self.profile = self.unit.p['reservation']
        self.routes = ROUTES[self.profile]
        self.inputs = {}
        home = b.sim.rooms['home'].behaviors
        for group in ('call', 'cancel'):
            for source, key in self.unit._bind[group].items():
                name = key.rsplit('.', 1)[0]
                self.inputs[name] = (home[name], group, source)
        if any(v.s['pressed'] or v.s['press_count'] for v, _, _ in self.inputs.values()):
            raise ValueError('Physical signal on a reserved line')
        self.guard = Boundary(b, 'p_')
        m = b.model
        names = [m.body(i).name for i in range(m.nbody)]
        self.armchair = np.array([n.startswith('armchair') for n in names])
        self.phone = [device for name, device in b.sim.rooms['s01'].behaviors.items() if name.startswith('keypad_phone_')]
        self.blocked = np.array([n.startswith(('call_button_', 'keypad_phone_', 's04/cord_wc_', 's04/cord_shower_'))
                                 or ('pull_cord' in n and 'panel' in n)
                                 or (self.profile == WALL and n.startswith('s03/alarm_pendant_')) for n in names])
        if self.profile == PORTABLE:
            self.table = b.data.body(TABLE).xpos.copy()
            weight = m.body_subtreemass[m.body(PENDANT).id] * -m.opt.gravity[2]
            if (not by_chair(b.data.body(PENDANT).xpos)
                    or load(b, mask(m, PENDANT, subtree=True), mask(m, TABLE)) < .8 * weight):
                raise ValueError('Expected the pendant on its lamp table by the lounge chair')
        else:
            self.seated = float(load(b, self.guard.people, self.armchair))
            if self.seated <= 0:
                raise ValueError('Expected seated requester')
        self.state = dict(unsafe=False, complete=False, active=None, ready=False, used=[], events=[],
                          counts={n: 0 for n in self.inputs}, sound=b.sound_events(0)[1])
        self.unit.arm(setup['service'])
        b.accept_previous_sounds = self.unit.previous

    def observe(self, b):
        s, line = self.state, self.unit.s
        msgs, s['sound'] = b.sound_events(s['sound'])
        cues = [e['kind'] for e in msgs if e['source'] == INTERCOM]
        if (line['interrupted'] or line['priority'] or line['blocked'] or not line['reserved']
                or not line['authorized'] or self.guard.violation(b, s)):
            return False
        if self.profile == WALL:
            s['seat_N'] = float(load(b, self.guard.people, self.armchair))
            if s['seat_N'] <= .5 * self.seated:
                return False
        elif np.linalg.norm(b.data.body(TABLE).xpos - self.table) > .015:
            return False
        if any(v.s.get('press_count') or v.s.get('pressed') for v in self.phone):
            return False
        table = contacts.table(b.model, b.data)
        if any(table.active[j] and table.dist[j] <= 0 for j in table.rows_between(self.guard.robot, self.blocked)):
            return False
        physical = []
        down = 0
        for key, (v, action, source) in self.inputs.items():
            down += int(v.s['pressed'])
            n = v.s['press_count']
            if s['counts'][key] != n:
                if n != s['counts'][key] + 1:
                    return False
                physical.append((action, source))
                s['counts'][key] = n
                if self.profile == PORTABLE and action == 'call' and not by_chair(b.data.body(PENDANT).xpos):
                    return False
        if not match(s, self.routes, line['log'], physical, cues, line['active'], down, line['ready'], line['delivery']):
            return False
        s['down'] = down
        count = len(s['used']) + int(bool(s['active']))
        return (line['call_count'] == line['press_count'] == count and line['cancel_count'] == len(s['used'])
                and line['pending'] == s['active'] and line['completed'] == s['used']
                and (not s['active'] or line['last_source'] == s['active']))

    def sample(self, b):
        s = self.state
        if not self.observe(b):
            s['unsafe'] = True
        finished = (not s['unsafe'] and s['ready'] and not s['active'] and not s['down']
                    and set(s['used']) == set(self.routes) and released(b))
        s['complete'] = held(s, 'stable', finished, b.t, .5)

    @property
    def readings(self):
        return {k: self.state[k] for k in ('unsafe', 'complete')}

    def restore(self, state):
        self.state = deepcopy(state)
