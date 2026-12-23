"""Verify an archived recording and summarize the timeline for a human reviewer."""
import hashlib
import json
import math
import os
import re
import struct
import tarfile
from typing import Any

import numpy as np

from . import records


def _require(test, message):
    if not test:
        raise records.RunModeError(message)


def _motion(source, receipt, byte_count):
    """Validate the timeline without a scene, model, renderer or physics engine."""
    total = receipt['perf']['steps']
    _require(type(total) is int and total >= 0, 'Invalid step count')
    unstable = receipt['terminated'] == 'sim_unstable'
    with records._open_member(source, records.MOTION) as stream:
        frames = records._frames(stream)
        header = next(frames, None)
        if header is None or header[0] != 0:
            raise records.RunModeError('Missing motion header')
        meta = json.loads(header[1])
        layout = re.fullmatch(r'qpos:(\d+),mocap_pos:(\d+),mocap_quat:(\d+)', meta['layout'])
        _require(layout is not None and meta['dtype'] == records.MOTION_DTYPE, 'Unexpected motion layout')
        q, p, r = map(int, layout.groups())
        n = meta['n']
        _require(type(n) is int and n == q + p + r and n > 0 and p*4 == r*3, 'Invalid position counts')
        hz = meta['fps']
        _require(hz in (10, 20), 'Unexpected motion rate')
        step = 1000 // int(hz)
        size = np.dtype(meta['dtype']).itemsize
        count = end = 0
        opening = last = None
        tick = -1
        for kind, payload, end in frames:
            _require(kind in (1, 2) and len(payload) >= 8, 'Invalid motion frame')
            t = struct.unpack_from('<d', payload)[0]
            if not count:
                _require(kind == 1, 'Missing opening pose')
                opening = t
            _require(tick < total, 'Extra frame after the terminal pose')
            tick = min(count * step, total)
            _require(records.matches_tick(t, opening, tick) and (last is None or t > last), 'Unexpected frame timestamp')
            if kind == 1:
                _require(len(payload) == 8 + size*n, 'Unexpected key size')
                values = np.frombuffer(payload, meta['dtype'], n, 8)
            else:
                _require(len(payload) >= 12, 'Missing delta count')
                c = struct.unpack_from('<I', payload, 8)[0]
                _require(len(payload) == 12 + c*(4 + size), 'Unexpected delta size')
                ids = np.frombuffer(payload, '<u4', c, 12)
                _require(not c or (ids[-1] < n and np.all(ids[1:] > ids[:-1])), 'Invalid pose indices')
                values = np.frombuffer(payload, meta['dtype'], c, 12 + c*4)
            _require(np.isfinite(values).all(), 'Nonfinite recorded pose')
            last, count = t, count + 1
        if opening is None or end != byte_count:
            raise records.RunModeError('Incomplete motion frames')
        _require(total == tick or (unstable and 0 < total - tick <= step), 'Missing terminal frame')
        return dict(hz=hz, frames=count, first_s=opening, last_s=opening + tick / 1000, coordinates=n)


def inspect(source) -> dict[str, Any]:
    """Check a trusted local episode directory or sealed tar. The result contains no performance verdict."""
    result = records.read_result(source)
    manifest = records.read_json_member(source, records.MANIFEST)
    _require(isinstance(result, dict) and result.get('state') == 'finished' and isinstance(manifest, dict) and manifest.get('review') == 'video',
             'Expected a completed video recording')
    files = result.get('files')
    _require(isinstance(files, dict), 'Invalid recording inventory')
    expected = {records.MANIFEST, records.MOTION, records.LOG}
    if 'cameras.zip' in files and records.debug_mode(manifest):
        expected.add('cameras.zip')
    _require(set(files) == expected, 'Unexpected recording members')
    if os.path.isfile(source):
        with tarfile.open(source) as archive:
            _require(records._inventory_matches(archive, [*expected, records.RESULT]), 'Archive inventory mismatch')
    for name in expected:
        with records._open_member(source, name) as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            _require(files[name] == dict(bytes=stream.tell(), sha256=digest), f'Changed recording member {name}')
    info = check_timeline(source, result, manifest, files[records.MOTION]['bytes'])
    return dict(info, bytes={k: v['bytes'] for k, v in files.items()})


def check_timeline(source, result, manifest, motion_bytes, *, log_name=records.LOG):
    """Check the staged compact journal before publication or the finished archive."""
    receipt = records.outcome(result)
    _require(manifest['task']['id'] == receipt['task_id'], 'Task and recording differ')
    motion = _motion(source, receipt, motion_bytes)
    calls = counted = sounds = changes = prior_steps = openings = 0
    between = blocked_total = unclassified = 0
    visual = final = model_time = None
    temperatures = set()
    first = motion['first_s']
    period = 1 / motion['hz']
    tolerance = records.CLOCK_TOLERANCE_S
    last = last_sound = first - tolerance
    # An unstable episode may still have sounds after the last valid pose.
    sound_end = first + receipt['perf']['steps'] / 1000 + tolerance
    with records._open_member(source, log_name) as stream:
        for line in stream:
            row = records._parse_line(line[:-1]) if line.endswith(b'\n') else None
            if row is None:
                raise records.RunModeError('Incomplete journal')
            if row['k'] == 'note' and row.get('what') == 'start':
                openings += 1
                if 'runtime' in manifest:
                    _require(isinstance(row.get('randomization'), dict)
                             and all(isinstance(row.get(k), str) and row[k] for k in ('assets_digest', 'model_fingerprint')),
                             'Incomplete opening identity')
            elif row['k'] == 'call':
                calls += 1
                if 'model_s' in row:
                    sample = row['model_s']
                    _require(type(sample) in (float, int) and math.isfinite(sample) and sample >= (model_time or 0.),
                             'Invalid model clock')
                    model_time = sample
                _require(final is None and row['call'] == calls, 'Out-of-order call')
                _require(type(row.get('counted')) is bool, 'Invalid call accounting')
                counted += row['counted']
                _require(row['calls'] == counted and type(row.get('steps')) is int
                         and prior_steps <= row['steps'] <= receipt['perf']['steps'],
                         'Inconsistent action progress')
                if 'control_step' in row or 'blocked_steps' in row:
                    start, blocked = row.get('control_step'), row.get('blocked_steps')
                    _require(type(start) is int and type(blocked) is int and blocked >= 0
                             and prior_steps <= start <= row['steps'] - blocked, 'Inconsistent continuous clock')
                    between += start - prior_steps
                    blocked_total += blocked
                elif row.get('tool') == '<external>' and manifest.get('clock') == 'continuous':
                    # The model ended between calls. There was no final tool operation.
                    between += row['steps'] - prior_steps
                else:
                    unclassified += row['steps'] - prior_steps
                prior_steps = row['steps']
                final = row['over']
                if final is not None:
                    _require(row['steps'] == receipt['perf']['steps'], 'Terminal step mismatch')
            elif row['k'] == 'visual':
                stamp = row.get('t')
                _require(type(stamp) in (int, float) and last <= stamp <= motion['last_s'] + tolerance,
                         'Visual event outside the timeline')
                sample = first + round((stamp - first) / period) * period
                _require(abs(stamp - sample) <= tolerance or abs(stamp - motion['last_s']) <= tolerance,
                         'Visual event between motion frames')
                if not changes:
                    _require(abs(row['t'] - motion['first_s']) < .0001, 'Missing opening display state')
                last = row['t']
                update = row.get('state', row.get('change'))
                if not isinstance(update, dict):
                    raise records.RunModeError('Invalid visual sample')
                for key, value in update.items():
                    if key.startswith('temperature:'):
                        _require(isinstance(value, (int, float)) and math.isfinite(value), 'Invalid temperature')
                        temperatures.add(key.removeprefix('temperature:'))
                visual = records.visual_update(visual, row)
                changes += 1
            elif row['k'] == 'event' and row['type'] == 'sound':
                _require(isinstance(row.get('kind'), str) and type(row.get('t')) in (float, int)
                         and last_sound <= row['t'] <= sound_end, 'Invalid sound event or out-of-order timestamp')
                last_sound = row['t']
                sounds += 1
    _require(openings == 1, 'Expected exactly one opening note')
    _require(final and final == receipt['terminated'] and changes, 'Missing terminal call or display state')
    _require(final == result['reason'] and counted == result['calls'] == receipt['efficiency']['robot_calls'],
             'Recording receipt disagrees with the journal')
    timing = dict(sim_steps=prior_steps, model_s=receipt['efficiency'].get('model_time_s'),
                  loop_s=receipt['perf'].get('wall_loop_s'), clock=manifest.get('clock'))
    if model_time is not None:
        _require(timing['model_s'] == model_time, 'Recording model time differs from the journal')
    for key in ('model_s', 'loop_s'):
        value = timing[key]
        _require(value is None or (type(value) in (int, float) and math.isfinite(value) and value >= 0),
                 'Invalid recording duration')
    if timing['clock'] == 'continuous':
        timing['steps'] = dict(between_calls=between, blocking_work=blocked_total,
                               other_in_call=prior_steps - between - blocked_total - unclassified,
                               unclassified=unclassified)
    return dict(verified=True, timing=timing, task=manifest['task'].get('calibration', receipt['task_id']),
                episode=manifest['randomization']['episode'], terminated=final, motion=motion,
                visual_samples=changes, sounds=sounds, temperatures=sorted(temperatures),
                debug=records.debug_mode(manifest),
                instability=receipt.get('instability'))
