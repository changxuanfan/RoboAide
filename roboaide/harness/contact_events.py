"""Optional sparse observations for v2 development recordings.

One interval per directly touched body or resident part. Never infer intent,
task success or indirect causality. Time is an integer simulation step.
"""
import hashlib
import json
import math
from pathlib import Path


class Intervals:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.open = {}
        self.step = 0

    def emit(self, row):
        raw = (json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n').encode()
        self.stream.write(raw)
        self.digest.update(raw)

    def update(self, forces):
        self.step += 1
        for key in sorted(self.open.keys() - forces.keys()):
            self.close_interval(key)
        for key, force in forces.items():
            if force is not None and (not math.isfinite(force) or force < 0):
                raise ValueError("Invalid normal force")
            if key not in self.open:
                self.open[key] = (self.step, force, self.step if force is not None else None)
            elif force is not None and force > self.open[key][1]:
                self.open[key] = (self.open[key][0], force, self.step)

    def close_interval(self, key):
        start, peak, at = self.open.pop(key)
        self.emit([*key, start, self.step - 1, peak, at])

    def finish(self, recording):
        self.step += 1
        for key in list(self.open):
            self.close_interval(key)
        self.step -= 1
        if self.step != recording['steps']:
            raise ValueError('Contact coverage differs from recording')
        self.emit(dict(steps=self.step, recording_sha256=recording_hash(recording),
                       events_sha256=self.digest.hexdigest()))


def recording_hash(receipt):
    return hashlib.sha256(json.dumps(receipt, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class ContactEvents(Intervals):
    def __init__(self, stream, backend):
        import numpy as np
        super().__init__(stream)
        self.robot = np.append(backend._rob, False)  # -1 is a flex side
        self.parts = {i: ('resident', part) for i, part in backend._cap_part.items()}
        for i, part in backend._mcap_part.items():
            self.parts[i] = (backend.members[int(backend._mcap[i])].name, part)
        self.emit(dict(format='roboaide-direct-contact-v1', dt_s=backend.dt,
                       columns=['who', 'part_or_body_id', 'first', 'last', 'peak_N', 'peak_step']))

    def sample(self, backend):
        import numpy as np

        from roboaide.physics import contacts
        table = contacts.table(backend.model, backend.data)
        hits = {}
        if table.n:
            from roboaide import acceleration
            native = acceleration.current()
            if native is not None and table.geom.dtype == np.dtype('long'):
                sides = native.robot_sides(table.geom, self.robot.view('u1'))
            else:
                sides = np.flatnonzero(self.robot[table.geom])
            for index in sides:
                i, side = divmod(int(index) ^ 1, 2)
                g = int(table.geom[i, side])
                if self.robot[g]:
                    continue
                key = self.parts.get(g)
                if key is not None:
                    hits[key] = hits.get(key, 0.) + abs(table.normal(i))
                else:
                    body = int(table.body[i, side])
                    if body >= 0:
                        hits['body', body] = None
        self.update(hits)


def review(folder):
    """Validate the optional sidecar separately from the v2 seal."""
    folder = Path(folder)
    receipt = json.loads((folder / 'recording.json').read_bytes())
    digest = hashlib.sha256()
    count = 0
    with (folder / 'contacts.jsonl').open('rb') as f:
        header = next(f, b'')
        if json.loads(header)['format'] != 'roboaide-direct-contact-v1':
            raise ValueError('Unsupported contacts file')
        digest.update(header)
        for raw in f:
            row = json.loads(raw)
            if isinstance(row, dict):
                if (row != dict(steps=receipt['steps'], recording_sha256=recording_hash(receipt),
                                events_sha256=digest.hexdigest()) or f.read(1) or not raw.endswith(b'\n')):
                    raise ValueError('Contact stream does not match its seal')
                return dict(intervals=count, steps=row['steps'], graded=False)
            digest.update(raw)
            count += 1
    raise ValueError('Incomplete contacts file')


class PersonContacts:
    """Record direct loaded contact intervals without running any safety policies."""

    def __init__(self, backend):
        import numpy as np

        from roboaide import acceleration
        self.native = acceleration.current()
        self.people = backend._cap | (backend._mcap >= 0)
        self.parts = {g: ('resident', part) for g, part in backend._cap_part.items()}
        for g, part in backend._mcap_part.items():
            self.parts[g] = (backend.members[int(backend._mcap[g])].name, part)
        self.mask = self.people.view(np.uint8)

    def sample(self, backend, state, log):
        import numpy as np

        from roboaide.physics import contacts
        table = contacts.table(backend.model, backend.data)
        g = table.geom
        if self.native is not None and g.dtype == np.dtype('long'):
            rows = self.native.touch_rows(g, backend._rob.view('u1'), self.mask)
        else:
            ok = g >= 0
            safe = np.maximum(g, 0)
            people = self.people[safe] & ok
            hits = people & (backend._rob[safe] & ok)[:, ::-1]
            rows = [(int(i), int(g[i, side])) for i, side in zip(*np.nonzero(hits), strict=True)]
        if not rows and not state.get('direct_contacts'):
            return
        forces = {}
        for i, geom in rows:
            if table.active[i]:
                value = abs(table.normal(i))
                if value > 0 and math.isfinite(value):
                    key = self.parts[geom]
                    forces[key] = forces.get(key, 0.) + value
        self.update(state, log, forces)

    @staticmethod
    def update(state, log, forces):
        # The active intervals live in the existing episode snapshot. Journal only closed intervals.
        step = state['steps']
        active = state.setdefault('direct_contacts', {})
        for key in active.keys() - forces.keys():
            start, last, peak, at = active.pop(key)
            log.event(dict(src='physics', type='direct_contact', person=key[0], part=key[1],
                           first_step=start, last_step=last, peak_n=peak, peak_step=at))
        for key, value in forces.items():
            start, _, peak, at = active.get(key, (step, step, value, step))
            active[key] = (start, step, value, step) if value > peak else (start, step, peak, at)
