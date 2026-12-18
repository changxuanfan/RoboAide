"""Read a trusted local v2 motion recording, without a simulator, assets or a model.

Only build_index touches the live model, once at capture. A verified recording is
not a verified task result. Checksums detect corruption, not authorship.
"""
import base64
import hashlib
import json
import math
import os
import re
import stat
import struct
import zlib
from contextlib import contextmanager
from pathlib import Path

# MuJoCo qpos layout. Free joints are indexed by their body name (world pose),
# joint names elsewhere. Keeping widths implicit avoids thousands of offsets.
_WIDTH = (7, 4, 1, 1)
_KIND = ('free', 'ball', 'slide', 'hinge')
_GLASS = 's02/glass_old_person_body'
_CUP = 'lidded_cup_cup'
_GUEST = 's02/glass_nv_a012_body'
_LID = 'lidded_cup_cup_lid'
_EPS = 1e-4


def _require(test, message):
    if not test:
        raise ValueError(message)


def build_index(model):
    """Freeze names and widths in qpos order, plus two local center offsets for XY review."""
    rows = []
    adr = 0
    for i in range(model.njnt):
        kind = int(model.jnt_type[i])
        _require(0 <= kind < 4 and int(model.jnt_qposadr[i]) == adr, 'Unexpected joint layout')
        if kind == 0:
            body = int(model.jnt_bodyid[i])
            name = model.body(body).name
        else:
            name = model.joint(i).name
        row = [kind, name or f'#{i}']
        if kind == 0 and name in (_GLASS, _CUP):
            row.extend(float(x) for x in model.body_ipos[body])
        rows.append(row)
        adr += _WIDTH[kind]
    _require(adr == model.nq and float(model.opt.timestep) == .001, 'Expected 1 ms benchmark dynamics')
    payload = json.dumps(rows, separators=(',', ':'), allow_nan=False).encode()
    return dict(version=1, nq=adr, nmocap=int(model.nmocap), dt=.001,
                joints_z64=base64.b64encode(zlib.compress(payload)).decode('ascii'))


def _unique(items):
    obj = dict(items)
    _require(len(obj) == len(items), 'Duplicate JSON key')
    return obj


def _json(raw):
    obj = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique)
    json.dumps(obj, allow_nan=False)
    return obj


def _index(meta):
    nq, nm = meta['nq'], meta['nmocap']
    _require(type(meta['version']) is int and meta['version'] == 1 and meta['dt'] == .001
             and type(nq) is int and type(nm) is int and nq > 0 and nm >= 0 and nq + 7*nm <= 200_000,
             'Unsupported motion index')
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(meta['joints_z64'], validate=True), 4 << 20)
    _require(decoder.eof and not decoder.unused_data, 'Invalid compressed joint index')
    rows = _json(raw)
    _require(isinstance(rows, list) and len(rows) <= nq, 'Invalid joint count')
    joints, owners = {}, []
    for row in rows:
        kind, name, *offset = row
        _require(type(kind) is int and 0 <= kind < 4 and isinstance(name, str) and 0 < len(name) <= 512,
                 'Invalid joint metadata')
        expected = 3 if kind == 0 and name in (_GLASS, _CUP) else 0
        _require(len(offset) == expected and all(type(x) in (int, float) and math.isfinite(x) for x in offset),
                 'Invalid body offset')
        key = (kind, name)
        _require(key not in joints, 'Duplicate joint label')
        joints[key] = _Joint(kind, name, len(owners), offset)
        owners.extend([joints[key]] * _WIDTH[kind])
    _require(len(owners) == nq, 'Joint index does not cover qpos')
    return joints, owners


class _Joint:
    """Bounded summary. Only update a joint if its recorded coordinates changed."""
    def __init__(self, kind, name, adr, offset):
        self.kind, self.name, self.adr, self.offset = kind, name, adr, offset
        self.first = self.last = None
        self.shift = self.turn = self.peak = self.path = self.peak_time = self.last_delta = 0.

    def update(self, state, t):
        v = state[self.adr:self.adr + _WIDTH[self.kind]]
        if self.kind < 2:
            q = v[-4:]
            norm = math.hypot(*q)
            _require(abs(norm - 1.) < .002, 'Invalid qpos quaternion')
            v[-4:] = [x/norm for x in q]
        if self.first is None:
            self.first = self.last = v
            self.low = self.high = v[0]
        if self.kind >= 2:
            self.low, self.high = min(self.low, v[0]), max(self.high, v[0])
            excursion = abs(v[0] - self.first[0])
        else:
            dot = abs(sum(x*y for x, y in zip(self.first[-4:], v[-4:])))
            self.turn = max(self.turn, 2*math.acos(min(1., dot)))  # q and -q describe one rotation
            if self.kind == 0:
                self.path += math.dist(self.last[:2], v[:2])
                self.shift = max(self.shift, math.dist(self.first[:3], v[:3]))
            excursion = self.shift if not self.kind else self.turn
        if excursion > self.peak:
            self.peak, self.peak_time = excursion, t
        # An unchanged sample is not proof of continuous rest. Ignore quaternion sign flips.
        if self.kind < 2:
            dot = abs(sum(x*y for x, y in zip(self.last[-4:], v[-4:])))
            moved = dot < math.cos(.001/2) or (self.kind == 0 and math.dist(self.last[:3], v[:3]) > .0004)
        else:
            moved = abs(v[0] - self.last[0]) > 2*_EPS
        if moved:
            self.last_delta = t
        self.last = v

    def summary(self):
        out = dict(name=self.name, kind=_KIND[self.kind], qpos=self.adr, last_sampled_change_s=self.last_delta)
        if self.kind >= 2:
            out.update(unit='m' if self.kind == 2 else 'rad', start=self.first[0], end=self.last[0],
                       minimum=self.low, maximum=self.high, max_change=self.peak, max_change_s=self.peak_time)
        else:
            out.update(max_rotation_rad=self.turn)
            if self.kind == 0:
                out.update(start_xyz_m=self.first[:3], end_xyz_m=self.last[:3], max_origin_shift_m=self.shift,
                           end_shift_m=math.dist(self.first[:3], self.last[:3]), sampled_xy_path_m=self.path)
        return out

    def center_xy(self):
        # Transform the opening inertial origin with the free joint's WXYZ pose.
        px, py, _, w, x, y, z = self.last
        a, b, c = self.offset
        u, v, r = 2*(y*c-z*b), 2*(z*a-x*c), 2*(x*b-y*a)
        return px+a+w*u+y*r-z*v, py+b+w*v+z*u-x*r


def _frame(stream, limit):
    head = stream.read(9)
    magic, kind, size = struct.unpack('<4sBI', head)
    _require(magic == b'GRMF' and size <= limit, 'Invalid motion frame header')
    data = stream.read(size)
    _require(len(data) == size and stream.read(4) == struct.pack('<I', zlib.crc32(head[4:] + data)), 'Motion frame CRC error')
    return kind, data


def _samples(stream, meta, owners, calls):
    nq, nm = meta['nq'], meta['nmocap']
    n = nq + nm*7
    kind, header = _frame(stream, 4096)
    layout = f'qpos:{nq},mocap_pos:{3*nm},mocap_quat:{4*nm}'
    info = _json(header)
    hz = info.get('fps')
    _require(kind == 0 and hz in (10, 20) and info == dict(n=n, tier='compact', fps=hz, eps=_EPS, dtype='<f4', layout=layout),
             'Motion header disagrees with joint index')
    period = 1000 // int(hz)
    start, stop = calls[0]['t0'], calls[-1]['steps']
    next_call = tick = 0
    while True:
        kind, data = _frame(stream, 12 + n*8)
        t, = struct.unpack_from('<d', data)
        _require(abs(t - (start + tick*.001)) < 1e-6, 'Missing frame or invalid motion time')
        if kind == 1:
            state = list(struct.unpack_from(f'<{n}f', data, 8))
            _require(len(data) == 8 + 4*n and all(map(math.isfinite, state)), 'Invalid motion key')
            changed = set(owners)
        else:
            _require(kind == 2 and tick > 0, 'Missing opening key or invalid frame kind')
            count, = struct.unpack_from('<I', data, 8)
            _require(count <= n and len(data) == 12 + 8*count, 'Invalid motion delta length')
            indices = struct.unpack_from(f'<{count}I', data, 12)
            values = struct.unpack_from(f'<{count}f', data, 12 + 4*count)
            changed = set()
            last = -1
            for i, v in zip(indices, values):
                _require(last < i < n and math.isfinite(v), 'Invalid delta index or nonfinite value')
                state[i] = v
                last = i
                if i < nq:
                    changed.add(owners[i])
        for j in changed:
            j.update(state, tick*.001)
        for i in range(nq + 3*nm, n, 4):
            _require(abs(math.hypot(*state[i:i+4]) - 1) < .002, 'Invalid mocap quaternion')
        # A normal end forces a frame before the final call row, external_end after it.
        while next_call < len(calls):
            row = calls[next_call]
            at = row['steps']
            if not row['over'] or row['tool'] == '<external>':
                at -= at % period
            if at != tick:
                break
            _require(row['motion_bytes'] == stream.tell(), 'Call references a different motion frame')
            next_call += 1
        yield tick*.001, int(hz)
        if tick == stop:
            break
        tick = min(tick + period, stop)
    _require(next_call == len(calls) and not stream.read(1), 'Incorrect recording tail')


@contextmanager
def _member(folder, name, seals=None):
    path = folder / name
    st = path.lstat()
    _require(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_uid == os.getuid() and not st.st_mode & 0o022,
             'Expected a private local file')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        _require(os.path.samestat(st, os.fstat(stream.fileno())), 'Recording changed during review')
        if seals is not None:
            _require(seals[name]['bytes'] == st.st_size and hashlib.file_digest(stream, 'sha256').hexdigest() == seals[name]['sha256'],
                     f'Invalid recording seal: {name}')
            stream.seek(0)
        yield stream


def _calls(stream, receipt, episode):
    from .offline import check_call
    calls, end = [], None
    steps = model_s = counted = 0
    clock = 0.
    for i, line in enumerate(stream):
        match = re.fullmatch(rb'\{"crc":"([0-9a-f]{8})","rec":(.*)\}\n', line)
        _require(match and int(match[1], 16) == zlib.crc32(match[2]), 'Invalid recording log CRC or torn line')
        row = _json(match[2])
        if i == 0:
            _require(row['k'] == 'note' and row['what'] == 'start' and row['randomization']['episode'] == episode
                     and all(re.fullmatch('[0-9a-f]{20}', row[k]) for k in ('model_fingerprint', 'assets_digest')),
                     'Missing or inconsistent opening')
            continue
        if row['k'] == 'event':
            _require(end is None and row['src'] == 'harness' and row['type'] == 'episode_end', 'Unexpected event')
            end = row, len(calls)
            continue
        _require(row['k'] == 'call' and not (calls and calls[-1]['over'] is not None), 'Unexpected record')
        tool, args, reason = row['tool'], row['args'], row['over']
        if tool == '<external>':
            _require(reason in ('agent_stopped', 'budget_time') and args == dict(reason=reason, detail='')
                     and row['response_sha256'] == hashlib.sha256(b'null').hexdigest(), 'Invalid external end')
        else:
            check_call(tool, args)
            _require(row['key'] is None and reason in (None, 'done', 'budget_time') and (tool == 'done') == (reason == 'done'),
                     'Invalid call ending')
        charge = tool not in ('done', '<external>')
        counted += int(charge)
        _require(row['counted'] is charge and row['calls'] == counted and row['call'] == len(calls)+1
                 and all(type(row[k]) is int for k in ('calls', 'call', 'steps', 'motion_bytes'))
                 and 'response' not in row and re.fullmatch('[0-9a-f]{64}', row['response_sha256'])
                 and re.fullmatch('[0-9a-f]{16}', row['state_hash']), 'Invalid call sequence or fingerprint')
        if not calls:
            clock = row['t0']
        _require(all(type(row[k]) in (int, float) and row[k] >= 0 for k in ('wall_s', 'model_s', 't0', 't1'))
                 and row['t0'] == clock and row['model_s'] >= model_s and row['steps'] >= steps
                 and (charge or steps == row['steps']) and abs((row['t1']-clock) - (row['steps']-steps)*.001) < 1e-6,
                 'Inconsistent call time or steps')
        clock, model_s, steps = row['t1'], row['model_s'], row['steps']
        calls.append(row)
    _require(calls and end is not None and end[1] == len(calls) - int(calls[-1]['tool'] != '<external>')
             and end[0]['call'] == len(calls) and end[0]['t'] == clock and end[0]['reason'] == calls[-1]['over'] == receipt['reason']
             and receipt['reason'] in ('agent_stopped', 'done', 'budget_time') and (counted, steps) == (receipt['calls'], receipt['steps']),
             'Incomplete recording tail')
    return calls


# A task lens names only quantities directly recoverable from qpos. Missing named
# joints are reported, never guessed by address, pose or a prior model's layout.
_WATCH = {
    'D02-05': {(0, 'wheelchair_frame_r'), *((3, 'wheelchair_' + part + '_' + side)
                                             for part in ('arm', 'brake', 'wheel') for side in 'lr'),
               (2, 'wheelchair_shoe_l'), (2, 'wheelchair_shoe_r')},
    'D02-06': {(3, 'fridge_door_l'), (3, 'fridge_door_r'), (2, 'fridge_drawer_1'), (2, 'fridge_drawer_3'),
               (0, 'rice_dumpling_om_001_body'), (0, 'open_dumpling_om_001_body')},
    'X01-01': {(3, _LID), (0, _CUP), (0, _GLASS), (0, _GUEST), (0, 's02/bowl_old_person_body'),
               (0, 's02/spoon_old_person_body'), (0, 's02/saucer_nv_a01_3_body'), (0, 's02/saucer_nv_a01_4_body')},
}


def _review(stream, meta, calls, task):
    joints, owners = _index(meta)
    watched = _WATCH.get(task, set())
    items = {name: joints[k, name] for k, name in sorted(watched & joints.keys())}
    flags, hits, outside, targets = {}, {}, {}, {}
    roots = [j for j in joints.values() if j.kind == 0 and j.name.startswith('robot/')]
    robot = roots[0] if len(roots) == 1 else None
    path = []
    count = 0
    for t, hz in _samples(stream, meta, owners, calls):
        count += 1
        if robot is not None and (not path or t >= path[-1][0]+1 or t == calls[-1]['steps']*.001):
            path.append([t, *robot.last[:2]])
        if task == 'X01-01' and {_GLASS, _CUP, _GUEST} <= items.keys():
            # The vacant location is the farther of the two place settings at the opening.
            if count == 1:
                guest = items[_GUEST].first[:2]
                seats = ((-1.475, 5.812), (-2.183, 5.524))
                d0, d1 = (math.dist(guest, xy) for xy in seats)
                if abs(d0 - d1) < .001:
                    flags['ambiguous_guest_setting'] = t
                else:
                    targets = {_GLASS: seats[0 if d0 > d1 else 1], _CUP: (-1.558, 5.365)}
            for name, xy in targets.items():
                obj = items[name]
                dist = math.dist(obj.center_xy(), xy)
                # Delta tolerance, float32 rounding and normalization of WXYZ.
                eps = _EPS + 2**-23 * max(1., *map(abs, obj.last))
                band = eps * (math.sqrt(2.) + 8*math.hypot(*obj.offset))
                if dist > .04 + band:
                    outside[name] = t
                elif dist < .04 - band:
                    hits.setdefault(name, [outside.get(name), t])
                else:
                    flags.setdefault('ambiguous_xy:' + name, t)
    selected = {k: j.summary() for k, j in items.items()}
    if task == 'D02-05':
        for name, j in items.items():
            if name.startswith('wheelchair_brake_') and j.low <= .89 + _EPS:
                flags[name + ':low_lever_angle'] = j.low
            if name.startswith('wheelchair_shoe_') and j.low <= .009 + _EPS:
                flags[name + ':low_shoe_travel'] = j.low
            if name == 'wheelchair_arm_l' and j.peak >= .02 - 2*_EPS:
                flags['left_armrest_excursion_rad'] = j.peak
            if name == 'wheelchair_frame_r' and j.shift >= .012 - 4*_EPS:
                flags['chair_origin_excursion_m'] = j.shift
            if name == 'wheelchair_arm_r' and abs(j.last[0]) >= .025 - _EPS:
                flags['right_armrest_not_clearly_lowered_rad'] = j.last[0]
    elif task == 'D02-06':
        for name, j in items.items():
            if j.kind >= 2 and abs(j.last[0]) >= .02 - _EPS:
                flags[name + ':final_not_clearly_near_zero'] = j.last[0]
    lens = dict(joints=selected, missing=sorted(name for k, name in watched-joints.keys()), review_flags=flags)
    if task == 'X01-01':
        order = 'unresolved'
        if len(hits) == 2 and not flags and all(pair[0] is not None for pair in hits.values()):
            g, c = hits[_GLASS], hits[_CUP]
            order = 'glass_first' if g[1] <= c[0] else 'cup_first' if c[1] <= g[0] else 'overlapping_intervals'
        lens.update(sampled_xy_entry_s=hits, sampled_xy_order=order, targets_xy_m=targets,
                    basis='4 cm XY near opening mass-center offsets, not support, settlement or landing order')
    # Keep the generic report bounded even on a whole apartment. Separate unlike units.
    active = [j for j in joints.values() if j.shift > .0004 or j.turn > .001 or (j.kind >= 2 and j.peak > 2*_EPS)]
    top = {}
    for kind, label in enumerate(_KIND):
        group = [j for j in active if j.kind == kind]
        if group:
            top[label] = [j.summary() for j in sorted(group, key=lambda j: j.peak, reverse=True)[:4]]
    return dict(sample_hz=hz, frames=count, duration_s=calls[-1]['steps']*.001, nq=meta['nq'], joints=len(joints),
                sampled_active_joints=len(active), largest_excursions=top, task_evidence=lens,
                change_thresholds=dict(translation_m=.0004, rotation_rad=.001, hinge_rad=.0002, slide_m=.0002),
                sampled_quiet_tail_s=max(0., t - max(j.last_delta for j in joints.values())),
                robot_base=robot.summary() if robot else None, sampled_robot_xy_t_m=path)


def review_recording(run_dir):
    """Check v2 artifact consistency and report sampled motion, never a grade."""
    folder = Path(run_dir)
    try:
        info = folder.lstat()
        _require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o022,
                 'Expected a private local directory')
        _require(not any(os.path.lexists(folder/n) for n in ('result.json', 'resume.bin', 'resume.bin.tmp', 'checkpoint.bin', 'checkpoint.prev.bin')),
                 'Expected an ungraded recording')
        with _member(folder, 'recording.json') as f:
            receipt = _json(f.read(65536))
            _require(not f.read(1), 'Oversized receipt')
        files = receipt['files']
        _require(set(receipt) == {'format', 'complete', 'graded', 'calls', 'steps', 'reason', 'files'}
                 and receipt['format'] == 'roboaide-recording-v2' and receipt['complete'] is True and receipt['graded'] is False
                 and all(type(receipt[k]) is int for k in ('calls', 'steps'))
                 and set(files) == {'manifest.json', 'log.jsonl', 'motion.bin'}, 'Expected a complete v2 recording')
        with _member(folder, 'manifest.json', files) as f:
            m = _json(f.read(4 << 20))
            _require(not f.read(1), 'Oversized manifest')
        _require(type(m['schema_version']) is int and m['schema_version'] == 1
                 and type(m['recording_version']) is int and m['recording_version'] == 2 and m['capture_only'] is True
                 and m['formal'] is False and m['code_tool'] is False and m['records'] == {'motion': 'compact'},
                 'Expected a compact development recording')
        task = m['task']['calibration']
        episode = m['randomization']['episode']
        _require(re.fullmatch(r'[DX]0[1-6]-[0-9]{2}', task) and 1 <= int(task[-2:]) <= (30 if task[0] == 'D' else 10)
                 and type(episode) is int and 0 <= episode <= int(task in ('X01-01', 'D06-22'))
                 and m['scene']['id'] == ('s' + task[1:3] if task[0] == 'D' else 'home'), 'Invalid request')
        with _member(folder, 'log.jsonl', files) as f:
            calls = _calls(f, receipt, episode)
        with _member(folder, 'motion.bin', files) as f:
            report = _review(f, m['motion_index'], calls, task)
        return dict(mode='motion_review', verified=True, verification_scope='recording integrity only', graded=False,
                    formal=False, task=task, episode=episode, calls=receipt['calls'], steps=receipt['steps'],
                    reason=receipt['reason'], delta_epsilon=_EPS,
                    limits='Sampled poses only. No inference of between-frame motion, contact, force, support, seal, safety or task success.',
                    **report)
    except (OSError, KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError, zlib.error, struct.error) as exc:
        raise ValueError('Invalid or incomplete local motion recording') from exc
