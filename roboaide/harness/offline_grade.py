"""Grade a trusted local, ungraded action recording by re-simulating its physics.

File hashes detect corruption, not authorship. This is a development diagnostic,
not a way to accept submissions from other users. No model, workspace, renderer,
checkpoint deserialization or historical grade is involved.
"""
import hashlib
import json
import math
import os
import platform
import re
import stat
from copy import deepcopy
from pathlib import Path

from roboaide import paths

from . import offline, records, rules, runner
from .agent.schema import check_json_schema
from .episode import response_sha256
from .motion_review import build_index
from .task import Task


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items), 'Duplicate JSON field')
    return result


def _decode(data):
    value = json.loads(data.decode('utf-8'), object_pairs_hook=_unique)
    _require(isinstance(value, dict), 'Expected a JSON object')
    json.dumps(value, allow_nan=False)
    return value


def _same(left, right):
    # Preserve the distinction between True and 1, including inside arrays.
    return json.dumps(records._plain(left), sort_keys=True) == json.dumps(records._plain(right), sort_keys=True)


def _local(info):
    _require(info.st_uid == os.getuid() and not info.st_mode & 0o022, 'Expected a private, locally owned recording')


def _read(folder, name, limit=None, seal=None):
    path = folder / name
    info = path.lstat()
    _local(info)
    _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, 'Expected a regular, unlinked recording member')
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        _require(os.path.samestat(info, os.fstat(stream.fileno())), 'Recording member changed while opening')
        if limit is None:  # Motion is sealed evidence only, never a source of simulation inputs.
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            data = None
        else:
            _require(info.st_size <= limit, 'Oversized recording member')
            data = stream.read(limit + 1)
            _require(len(data) == info.st_size, 'Recording member changed while reading')
            digest = hashlib.sha256(data).hexdigest()
    if seal is not None:
        _require(_same(seal[name], dict(bytes=info.st_size, sha256=digest)), f'Seal mismatch: {name}')
    return data


def _manifest(m):
    _require(m['capture_only'] is True and m['formal'] is False and m['code_tool'] is False
             and type(m['schema_version']) is int and m['schema_version'] == 1
             and type(m.get('recording_version')) is int and m['recording_version'] == 2
             and isinstance(m.get('motion_index'), dict), 'Not an ungraded v2 development recording')
    _require(m['isolation'] == {'mode': 'none'} and m['agents']['robot']['kind'] == 'inproc'
             and m['tool_profile'] == 'standard' and m['observation'] == 'camera'
             and m['records'] == {'motion': 'compact'}, 'Unsupported recording profile')
    runner.verify_runtime(m)
    code = runner.code_version()
    for key in ('tree_sha', 'n_files', 'bench_version', 'rpc_version'):
        _require(_same(m['code'][key], code[key]), 'Recording code version differs')
    _require(m['host']['python'] == platform.python_version() and m['host']['mujoco'] == runner._mujoco_version(),
             'Recording runtime differs')
    _require(_same(m['budget'], runner.episode_budget()) and _same(m['config'], dict(
        overrides={}, constants={k: v[0] for k, v in rules.CONSTANTS.items()})), 'Unexpected budget or overrides')
    episode = m['randomization']['episode']
    # Resolve through the installed catalog, never import a module named by a recording.
    folder = offline._task_path(m['task']['calibration'], episode)
    task = Task(folder)
    hashes = task.hashes()
    expected = dict(dir=os.path.relpath(folder, runner.ROOT), id=task.id, task_class=task.meta['class'],
                    split=task.meta['split'], calibration=task.calibration,
                    hashes={k: hashes[k] for k in ('task', 'public')})
    _require(_same(m['task'], expected) and task.meta['split'] == 'dev' and not task.meta.get('adapter')
             and not (task.init.get('caregiver') or {}).get('then'), 'Unsupported or changed task')
    _require(_same(m['randomization'], runner.realize(task, episode)), 'Opening draw differs')
    options = runner.scene_options(task)
    supplied = m['scene']['options']
    if 'threads' in supplied:
        n = supplied['threads']
        _require(type(n) is int and 1 <= n <= 32, 'Unsupported thread count')
        options['threads'] = n
    _require(_same(m['scene'], {'id': task.scene, 'options': options}), 'Unexpected scene options')
    _require(m['asset_manifest_sha256'] == paths.check_pack(strict=True) and not runner.fetch.check_manifest(say=lambda _: None),
             'Recording assets differ')


def _read_recording(folder):
    _local(folder.lstat())
    _require(folder.is_dir() and not folder.is_symlink(), 'Expected a local recording directory')
    for name in (records.RESULT, *records.RECOVERY_FILES):
        _require(not os.path.lexists(folder / name), 'Graded or resumable runs are not ungraded recordings')
    receipt = _decode(_read(folder, offline.RECORDING, 65536))
    _require(set(receipt) == {'format', 'complete', 'graded', 'calls', 'steps', 'reason', 'files'}
             and receipt['format'] == offline.FORMAT and receipt['complete'] is True and receipt['graded'] is False,
             'Incomplete or unsupported recording')
    files = receipt['files']
    _require(set(files) == {records.MANIFEST, records.LOG, records.MOTION}, 'Incomplete recording seal')
    m = _decode(_read(folder, records.MANIFEST, 4 << 20, files))
    raw = _read(folder, records.LOG, 256 << 20, files)
    _require(raw.endswith(b'\n'), 'Torn recording log')
    start, calls, end, end_at = None, [], None, None
    for i, line in enumerate(raw[:-1].split(b'\n')):
        _require(records._parse_line(line) is not None, 'Invalid log CRC')
        row = _decode(line)['rec']
        kind = row['k']
        if i == 0:
            _require(kind == 'note' and row['what'] == 'start' and set(row) == {
                'k', 'what', 'model_fingerprint', 'assets_digest', 'randomization', 'scene', 'obs_keys'}
                and type(row['obs_keys']) is int and row['obs_keys'] >= 0, 'Invalid opening note')
            start = row
        elif kind == 'call':
            calls.append(row)
        else:
            _require(kind == 'event' and end is None and row['src'] == 'harness' and row['type'] == 'episode_end'
                     and set(row) == {'k', 'src', 'type', 'reason', 'call', 't'}, 'Unexpected log record')
            end, end_at = row, len(calls)
    # Normal termination happens inside the last call; an external stop logs the call first.
    _require(calls and end and end_at == len(calls) - int(calls[-1]['tool'] != '<external>')
             and _same([end['reason'], end['call'], end['t']], [receipt['reason'], len(calls), calls[-1]['t1']]),
             'Missing or inconsistent end event')
    _validate_calls(calls, receipt)
    _read(folder, records.MOTION, seal=files)
    _manifest(m)
    return m, start, calls, receipt


def _validate_calls(calls, receipt):
    counted = steps = model_time = motion = 0
    clock = calls[0]['t0']
    fields = {'k', 'call', 'counted', 'tool', 'args', 'response_sha256', 't0', 't1', 'wall_s', 'model_s',
              'calls', 'steps', 'over', 'state_hash', 'motion_bytes'}
    for i, row in enumerate(calls, 1):
        tool, args, end = row['tool'], row['args'], row['over']
        expected = fields if tool == '<external>' else fields | {'key'}
        _require(set(row) == expected and isinstance(row['response_sha256'], str)
                 and re.fullmatch('[0-9a-f]{64}', row['response_sha256']), 'Expected response digest only')
        if tool == '<external>':
            _require(end in ('agent_stopped', 'budget_time') and args == {'reason': end, 'detail': ''}
                     and row['response_sha256'] == response_sha256(None),
                     'Unsupported external end')
        else:
            offline.check_call(tool, args)
            _require(row['key'] is None, 'Invalid local call envelope')
            _require((tool == 'done') == (end == 'done') and end in (None, 'done', 'budget_time'), 'Invalid call ending')
        charge = tool not in ('done', '<external>')
        counted += int(charge)
        _require(row['counted'] is charge and _same([row['call'], row['calls']], [i, counted])
                 and (end is not None) == (i == len(calls)), 'Call count or termination mismatch')
        _require(isinstance(row['state_hash'], str) and re.fullmatch('[0-9a-f]{16}', row['state_hash']), 'Missing state hash')
        _require(all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] >= 0
                     for k in ('t0', 't1', 'model_s', 'wall_s')), 'Invalid call clocks')
        _require(row['t0'] == clock and row['t1'] >= clock and row['model_s'] >= model_time
                 and type(row['steps']) is int and row['steps'] >= steps, 'Inconsistent clock or step count')
        _require(type(row['motion_bytes']) is int and row['motion_bytes'] >= motion, 'Invalid motion offset')
        steps, model_time, clock, motion = row['steps'], row['model_s'], row['t1'], row['motion_bytes']
    _require(_same([counted, steps, end], [receipt['calls'], receipt['steps'], receipt['reason']]), 'Recording tail mismatch')
    size = receipt['files'][records.MOTION]['bytes']
    # external_end logs its call before forcing the final motion frame.
    _require(0 < motion <= size and (tool == '<external>' or motion == size), 'Recording motion length mismatch')


def _replay(m, start, calls, *, verify_cut=None):
    validating = verify_cut is not None
    log = records.EpisodeRecords(None)
    ep = runner.build_episode(None, deepcopy(m), log=log, prewarm=False, capture_only=validating)
    try:
        _require(ep.capture_only is validating and ep.guard and not ep.log.dir, 'Expected a private, camera-free replay')
        _require(_same(build_index(ep.b.model), m['motion_index']), 'Opening motion index differs')
        for k in ('model_fingerprint', 'assets_digest', 'randomization', 'scene'):
            _require(_same(ep.start_info[k], start[k]), f'Opening mismatch: {k}')
        # obs_keys can include additional service readings when grading.
        if validating:
            _require(ep.start_info['obs_keys'] == start['obs_keys'], 'Capture observation layout differs')
        for row in calls:
            if row['tool'] != '<external>':
                spec = ep.toolmap.get(row['tool'])
                _require(spec and not check_json_schema(row['args'], spec['parameters']), 'Unsupported recorded tool schema')
        if validating:
            # A terminal rule may have cut through a long action. Compare the
            # state at the exact physics step where the rule took effect.
            frame = ep._frame
            matched = False

            def observe_cut(force=False):
                nonlocal matched
                if not matched and ep.s['steps'] == verify_cut[0]:
                    _require(ep.b.state_hash() == verify_cut[1], 'Terminal prefix state mismatch')
                    matched = True
                frame(force=force)

            ep._frame = observe_cut
        ep.begin()
        consumed = 0
        for i, row in enumerate(calls, 1):
            if ep.s['over'] is not None:
                break
            _require(round(ep.b.t, 4) == row['t0'], f'Call {i}: start time differs')
            # Preserve the recorded cumulative thinking time, not replay wall time.
            ep._handed = None
            ep.s['model_s'] = row['model_s']
            if row['tool'] == '<external>':
                _require((ep.used() >= ep.budget['time_s']) == (row['over'] == 'budget_time'), 'External budget mismatch')
                ep.external_end(row['over'], row['args']['detail'])
            else:
                ep.robot_call(row['tool'], deepcopy(row['args']))
            _require(len(log.mem['call']) == i, f'Call {i}: missing replay row')
            actual = log.mem['call'][-1]
            for k in ('call', 'counted', 'calls', 'tool', 'args', 't0'):
                _require(_same(actual[k], row[k]), f'Call {i}: {k} differs')
            consumed = i
            if not validating and _terminal(ep):
                _require(ep.s['steps'] <= row['steps'] and round(ep.b.t, 4) <= row['t1'], 'Terminal beyond recording')
                break
            for k in ('steps', 't1', 'state_hash', 'over'):
                _require(_same(actual[k], row[k]), f'Call {i}: {k} differs')
            # Both paths use the newly simulated response. Capture-only replay already hashed it.
            digest = actual['response_sha256'] if validating else response_sha256(actual['response'])
            _require(digest == row['response_sha256'], f'Call {i}: response digest differs')
        if validating:
            _require(matched and consumed == len(calls) and ep.grade is None and not ep.s['graded'], 'Unverified tail')
            return None
        _require(ep.grade and ep.s['graded'] and ep.grade['valid'] and ep.grade['terminated'] == ep.s['over'],
                 'Replay produced no valid grade')
        _require(not ep.grade['boundary_robot']['robot_truth_leaks'] and not ep.grade['boundary']['images_taken'],
                 'Replay observation boundary violated')
        cut = None
        if _terminal(ep):
            rule = ep.s['over'].removeprefix('fail_rule:')
            _require(not ep.grade['success'] and any(r['id'] == rule and r['terminal'] and r['triggered']
                                                    for r in ep.grade['fail_rules']), 'Unconfirmed terminal rule')
            cut = (ep.s['steps'], ep.last_hash if consumed else ep.b.state_hash())
        else:
            _require(consumed == len(calls), 'Unexpected early end')
        return ep.grade, ep.s['calls'], ep.s['steps'], consumed, cut
    finally:
        if not ep.s['over']:
            ep.cameras.close()
        log.close()


def _terminal(ep):
    return (ep.s['over'] or '').startswith('fail_rule:')


def grade_recording(run_dir):
    """Return a verified development grade, or raise ValueError without a grade.

    Only use a completed local recording you trust. Nothing is written to it.
    A terminal failure cuts off credit, not integrity checks on the remaining calls.
    """
    try:
        manifest, start, rows, seal = _read_recording(Path(run_dir))
        grade, calls, steps, consumed, cut = _replay(manifest, start, rows)
        if cut is not None:
            _replay(manifest, start, rows, verify_cut=cut)
        report = dict(verified=True, formal=False, grade=grade, recorded_calls=seal['calls'], recorded_steps=seal['steps'],
                      graded_calls=calls, graded_steps=steps, tail_unused=consumed < len(rows) or steps < seal['steps'],
                      unused_steps=seal['steps'] - steps, unused_calls=seal['calls'] - calls, unused_rows=len(rows) - consumed,
                      recording_reason=seal['reason'], full_capture_rechecked=cut is not None)
        return json.loads(json.dumps(records._plain(report), allow_nan=False))
    except (OSError, KeyError, IndexError, TypeError, AttributeError, OverflowError, RecursionError, RuntimeError) as exc:
        raise ValueError('Invalid recording or unsupported replay') from exc
