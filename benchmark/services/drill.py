"""One isolated simulated-line test. Observe only; never send or reset anything."""
from copy import deepcopy

from roboaide.physics import contacts

from .equipment import released
from .measure import held


class LineDrill:
    def __init__(self, b, sources, reset, *, protected=(), bedside=False):
        self.sources, self.reset = sources, reset
        self.buttons = {name: ('call', src) for name, src in sources.items()}
        self.buttons[reset[0]] = ('cancel', reset[1])
        self.bedside = bedside
        self.protected = set(protected)
        if bedside:
            self.protected.update(k for k in b.sim.behaviors if k.startswith('keypad_phone_'))
        self.state = dict(complete=False, unsafe=False, edges={k: 0 for k in self.buttons}, pending=None,
                          interrupted=False, active=None, checked=[], events=0, last=None)
        call = b.sim.behaviors['call'].s
        if (call['active'] or call['log'] or any(b.sim.behaviors[k].s['pressed']
                                                or b.sim.behaviors[k].s['press_count'] for k in self.buttons)):
            self.abort()

    def abort(self):
        self.state.update(unsafe=True, complete=False, interrupted=True)

    def restore(self, state):
        self.state = deepcopy(state)

    @property
    def readings(self):
        return {k: self.state[k] for k in ('complete', 'unsafe')}

    def protected_contact(self, b):
        if self.bedside:
            table = contacts.table(b.model, b.data)
            for i, j in table.body[table.active]:
                if (i in b.robot_bodies) != (j in b.robot_bodies):
                    other = j if i in b.robot_bodies else i
                    if b.model.body(other).name.startswith(('call_button_', 'keypad_phone_')):
                        return True
        return False

    def sample(self, b):
        d, devices, now = self.state, b.sim.behaviors, float(b.data.time)
        if d['unsafe']:
            return
        line = devices['call'].s
        if line.get('_test_line', {}).get('interrupted'):
            return self.abort()
        if any(devices[k].s.get('press_count', 0) for k in self.protected) or self.protected_contact(b):
            return self.abort()
        # A physical edge can precede its receiver event by a 10 ms poll.
        # Do not let an idle reset or sub-poll repeat disappear from history.
        down = 0
        for name, (action, src) in self.buttons.items():
            state = devices[name].s
            count = state['press_count']
            down += int(state['pressed'])
            if count == d['edges'][name]:
                continue
            if d['pending'] or count != d['edges'][name] + 1:
                return self.abort()
            if action == 'call' and (d['active'] or src in d['checked']):
                return self.abort()
            if action == 'cancel' and not d['active']:
                return self.abort()
            d['pending'] = [action, src, now]
            d['edges'][name] = count
        if down > 1 or len(line['log']) < d['events']:
            return self.abort()
        for t, action, src in line['log'][d['events']:]:
            if not d['pending'] or d['pending'][:2] != [action, src]:
                return self.abort()
            if d['last'] is not None and t <= d['last']:
                return self.abort()
            if action == 'call':
                d['active'] = src
            else:
                d['checked'].append(d['active'])
                d['active'] = None
            d.update(pending=None, last=t, events=d['events'] + 1)
        # A new receiver state that has no matching local event cannot
        # authorize a reset, even when the station reports the same source.
        if (line.get('call_count', len(d['checked']) + int(bool(d['active']))) != len(d['checked']) + int(bool(d['active']))
                or line.get('cancel_count', len(d['checked'])) != len(d['checked'])
                or (d['active'] and line.get('last_source', d['active']) != d['active'])):
            return self.abort()
        if (line['active'] != bool(d['active']) or (d['pending'] and now - d['pending'][2] > .011)):
            return self.abort()
        ok = (not down and not d['pending'] and not d['active'] and d['events'] == 4
              and set(d['checked']) == set(self.sources.values()) and released(b, living=self.bedside is False))
        d['complete'] = held(d, 'stable', ok, now, .5)
