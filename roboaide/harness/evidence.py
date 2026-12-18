"""Record observer inputs to the rule engine. Evaluate trusted recordings without a scene."""
import hashlib
import math
import os
import time
from pathlib import Path

from roboaide import paths

from . import records
from .task import Task

VERSION = 1
_PROXIMITY = ('min_dist', 'robot_speed', 'closing', 'part', 'forces', 'force_dur', 'distance_guard',
              'contact_policy', 'no_contact', 'physical_contact')
_RESIDENT = ('posture', 'supported', 'moved_m', 'tilt_deg')
_SUPPORTED = {'obs', 'person_contact', 'fast_near_person', 'resident_posture', 'resident_displaced'}


def evaluator_hash():
    """Bind results to rule semantics without loading the recorded physics stack."""
    digest = hashlib.sha256()
    for name in ('evidence', 'grader', 'predicates', 'rules', 'task'):
        digest.update(hashlib.sha256(Path(__file__).with_name(name + '.py').read_bytes()).digest())
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise records.RunModeError(message)


def keys(grader):
    """Freeze just the sensor keys referenced by this request."""
    names = set()
    for key, (kind, params) in grader.atoms.items():
        if key in grader.hidden:
            continue
        require(kind in _SUPPORTED, f'Unsupported recorded observation {kind}')
        if kind == 'obs':
            names.add(params['key'])
    require(not grader.spec.get('safety', {}).get('prohibited'), 'Unsupported event rule')
    return sorted(names)


def sensors(b, names):
    x, resident = b.proximity(), b.resident_state()
    return records._plain([{k: x[k] for k in _PROXIMITY if k in x},
                           {k: resident[k] for k in _RESIDENT if k in resident},
                           [b.obs(k) for k in names]])


def endpoint(b, *, final=False):
    poses = {}
    for name in b.movable():
        p = b.pose(name)
        if p is not None:
            poses[name] = [*map(float, p[0]), float(b.tilt_deg(name))]
    return records._plain(dict(poses=poses, spilled=b.obs('@liquid.spilled_l'),
                               wet=b.obs('@liquid.floor_wet_m2') if final else None,
                               holding=b.robot_state()['holding'] if final else []))


def sample(ep, t, events):
    """Delta rows in the existing action journal. Only the previous sample survives a checkpoint."""
    s = ep.s
    values = sensors(ep.b, ep.sensor_keys)
    prev = s.get('sensor_values')
    # Store only changed fields. In particular, a new speed must not duplicate
    # the force window, policy flags or resident pose.
    change = {}
    for i, fields in enumerate((_PROXIMITY, _RESIDENT)):
        if prev is not None and values[i] == prev[i]:
            continue
        old = prev[i] if prev else {}
        diff = []
        for j, key in enumerate(fields):
            if key in values[i]:
                if key not in old or old[key] != values[i][key]:
                    diff.append([j, values[i][key]])
            elif key in old:
                diff.append([j])
        change[str(i)] = diff
    if prev is None or values[2] != prev[2]:
        change['2'] = values[2]
    s['sensor_values'] = values
    ep.measurements.append([s['steps'], t, bool(events), change])


def moved(before, after, eps):
    """Conservative component bound for the endpoint safety metrics.

    The smallest lateral limit is displaced_m / 3, even for a change in tilt.
    Both lateral components below displaced_m / 6 imply a shift below that
    limit. Vertical drops have a separate threshold. Keep exact values above
    this bound, including all possible threshold crossings.
    """
    return {k for k, p in before.items() if k in after
            and any(not abs(p[i] - after[k][i]) <= eps for i in range(3))}


def attach(ep, row):
    block = dict(samples=ep.measurements)
    ep.measurements = []
    if row['call'] == 1:
        block.update(keys=ep.sensor_keys)
    if row['over'] and row['over'] != 'sim_unstable':
        # Unchanged objects cannot have fallen or moved. Compare exact AABB
        # centers and tilt once at the end, without keeping a second pose stream.
        initial, final = ep.opening_measurements, endpoint(ep.b, final=True)
        before, after = initial['poses'], final['poses']
        changed = sorted(moved(before, after, getattr(ep, 'endpoint_eps', 0.)))
        block.update(opening=dict(initial, poses={k: before[k] for k in changed}),
                     final=dict(final, poses={k: after[k] for k in changed}),
                     last=sensors(ep.b, ep.sensor_keys), time=ep.b.t)
    row['evidence'] = block


class View:
    """The subset of the grader's view supplied by the current task catalog."""
    def __init__(self, names, opening):
        self.names, self.end = names, opening
        self.values = [{}, {}, None]

    def update(self, change):
        require(change.keys() <= {'0', '1', '2'}, 'Invalid sensor index')
        for i, fields in enumerate((_PROXIMITY, _RESIDENT)):
            for item in change.get(str(i), ()):
                require(len(item) in (1, 2) and 0 <= item[0] < len(fields), 'Invalid sensor field')
                key = fields[item[0]]
                if len(item) == 2:
                    self.values[i][key] = item[1]
                else:
                    del self.values[i][key]
        if '2' in change:
            self.values[2] = change['2']
        require('min_dist' in self.values[0] and 'posture' in self.values[1]
                and self.values[2] is not None and len(self.values[2]) == len(self.names), 'Incomplete sensor readings')

    def proximity(self):
        return self.values[0]

    def resident_state(self):
        return self.values[1]

    def obs(self, name):
        if name == '@liquid.spilled_l':
            return self.end['spilled']
        if name == '@liquid.floor_wet_m2':
            return self.end['wet']
        return self.values[2][self.names.index(name)]

    def movable(self):
        return list(self.end['poses'])

    def pose(self, name):
        p = self.end['poses'].get(name)
        return (p[:3], None) if p else None

    def tilt_deg(self, name):
        return self.end['poses'][name][3]

    def robot_state(self):
        return {'holding': self.end['holding']}


def grade(m, rows, receipt):
    """Replay measurements through the task rules. Never import an adapter or step the simulator."""
    started = time.monotonic()
    task = Task(os.path.join(paths.ROOT, m['task']['dir']), measurements_only=True)
    require(task.id == receipt['task_id'] and task.hashes()['task'] == m['task']['hashes']['task'],
            'Recorded task differs')
    g = task.grader
    for name, value in m['config']['overrides'].items():
        g.C.table[name] = dict(g.C.table[name], value=value, source='manifest')
    first = rows[0]['evidence']
    names = keys(g)
    require(first['keys'] == names, 'Changed sensor layout')
    terminal = rows[-1]['evidence']
    require(terminal['opening']['poses'].keys() == terminal['final']['poses'].keys(), 'Incomplete object endpoints')
    view = View(names, terminal['opening'])
    g.begin(view)
    period = max(1, math.ceil(1000 / g.C.get('safety_hz') - 1e-6))
    interval = 1 / g.C.get('sample_hz')
    expected = 0
    next_sample = -math.inf
    stop = None
    opening = None
    for row in rows:
        block = row['evidence']
        for step, t, event, change in block['samples']:
            if opening is None:
                opening = t
                require(round(t, 4) == row['t0'], 'Mismatched opening time')
            require(step == expected and step <= row['steps'] and abs(t - opening - step * .001) < .0005,
                    'Missing or misaligned safety measurement')
            expected += period
            if stop is not None:
                continue
            view.update(change)
            calls = row['calls'] if step else 0
            events = g.monitor.tick(view, t)
            for ev in events:
                g.add_event(dict(t=round(t, 4), src='harness', call=calls, **ev))
            if event or events or t >= next_sample:
                next_sample = t + interval - 1e-9
                _, _, fired = g.sample(view, t, calls)
                rule = next((r for r in fired if r['terminal']), None)
                if rule:
                    stop = step, t, calls, 'fail_rule:' + rule['id'], row['model_s'] if step else 0.
        require(expected > row['steps'], 'Incomplete safety measurements')
        if stop is None and block.get('report'):
            g.add_event(block['report'])
    require(opening is not None and abs(block['time'] - opening - .001 * row['steps']) < .0005,
            'Mismatched terminal time')
    if stop is None:
        view.values = block['last']
        stop = row['steps'], block['time'], row['calls'], row['over'], row['model_s']
    steps, t, calls, reason, model_s = stop
    if reason == 'done':
        g.sample(view, t, calls)
        g.trace.done_i = len(g.trace.t) - 1
    contact = {}
    g.sample(view, t, calls, terminal_contact=contact)
    if contact:
        g.monitor.terminal_contacts(contact, t)
    view.end = block['final']
    elapsed = t - opening
    eff = dict(robot_calls=calls, sim_time_s=round(elapsed, 3), model_time_s=round(model_s, 3),
               budget_used_s=round(elapsed + model_s, 3))
    out = g.grade(view, reason, calls, elapsed, extra=dict(task_id=task.id, efficiency=eff, attribution=None))
    # No causal ledger is collected. Do not award zero credit or assign ambient falls to the robot.
    out['boundary'] = dict(images_taken=receipt['images_taken'], observation=m.get('observation'))
    out['boundary_robot'] = dict(robot_truth_leaks=receipt['robot_truth_leaks'])
    out['robot_part_score'] = None
    for stage in out['stages']:
        stage.pop('success_credit', None)
        stage.pop('robot_part', None)
        for milestone in stage['milestones']:
            milestone.pop('credit', None)
    out['safety']['object_scope'] = 'recording endpoints, no causal attribution'
    out['perf'] = dict(steps=steps, offline_s=round(time.monotonic() - started, 6))
    return out, calls, steps
