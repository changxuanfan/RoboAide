"""Read-only offline scoring of trusted Agent recordings. Physical replay is explicit."""
import hashlib
import json
import math
import os
import platform
from pathlib import Path

from roboaide import paths

from . import evidence, records, runner


def _require(condition, message):
    if not condition:
        raise records.RunModeError(message)


def _read(source, *, review_only=False, replay=False):
    result = records.read_result(source)
    _require(result['state'] == 'finished' and result.get('recording', {}).get('graded') is False,
             'Expected a completed, ungraded Agent recording')
    for name in (records.MANIFEST, records.LOG, records.MOTION):
        with records._open_member(source, name) as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
            _require(result['files'][name] == dict(bytes=f.tell(), sha256=digest), f'Changed file {name}')
    m = records.read_json_member(source, records.MANIFEST)
    _require(m.get('grading') == 'offline' and not m.get('capture_only') and not records.debug_mode(m)
             and records.minimal(m), 'Not a production recording')
    if replay:
        runner.verify_runtime(m)
        _require(m['code']['tree_sha'] == runner.code_version()['tree_sha']
                 and m['host']['mujoco'] == runner._mujoco_version() and m['host']['python'] == platform.python_version(),
                 'Use the original code, physics engine and Python version')
        if m.get('formal'):
            _require(paths.check_pack(strict=True) == m['asset_manifest_sha256'], 'Asset pack differs')
    elif not review_only and m.get('evidence_version') is not None:
        _require(m['evidence_version'] == evidence.VERSION and m.get('evaluator_sha256') == evidence.evaluator_hash(),
                 'Use the recorded version of the evaluator')
    start, calls, contacts = None, [], []
    with records._open_member(source, records.LOG) as stream:
        for line in stream:
            row = records._parse_line(line[:-1]) if line.endswith(b'\n') else None
            _require(row is not None, 'Damaged call journal')
            if row['k'] == 'note' and row['what'] == 'start':
                _require(start is None and not calls, 'Invalid opening')
                start = row
            if (review_only and row['k'] == 'event' and row.get('src') == 'physics'
                    and row.get('type') == 'direct_contact'):
                contacts.append({k: row[k] for k in ('person', 'part', 'first_step', 'last_step', 'peak_n', 'peak_step')})
            if row['k'] == 'call':
                calls.append(row)
    receipt = result['recording']
    _require(start and calls and m['task']['id'] == receipt['task_id'], 'Incomplete recording')
    _validate(calls, receipt)
    return m, start, calls, receipt, _digest(result), contacts


def review(source):
    """Read measured facts without constructing a scene or inferring task success."""
    m, _, _, receipt, key, contacts = _read(source, review_only=True)
    steps = receipt['perf']['steps']
    for row in contacts:
        _require(1 <= row['first_step'] <= row['peak_step'] <= row['last_step'] <= steps
                 and math.isfinite(row['peak_n']) and row['peak_n'] > 0, 'Invalid contact interval')
    header, frames = records.read_motion(source)
    count = 0
    first = last = None
    for t, _ in frames:
        if count == 0:
            first = t
        last = t
        count += 1
    _require(count > 0, 'Missing motion frames')
    return dict(run_id=m.get('run_id'), task_id=receipt['task_id'], recording_sha256=key, graded=False,
                recorded_steps=steps, recording_reason=receipt['terminated'], efficiency=receipt['efficiency'],
                motion=dict(hz=header['fps'], frames=count, first_s=first, last_s=last),
                instability=receipt.get('instability'), direct_contacts=contacts)


def _validate(calls, receipt):
    steps = count = model_s = 0
    clock = calls[0]['t0']
    for i, row in enumerate(calls, 1):
        count += int(row['counted'])
        _require(row['call'] == i and row['calls'] == count and (row['over'] is not None) == (i == len(calls)),
                 'Inconsistent call count or ending')
        reset = (i == len(calls) and row['over'] == receipt['terminated'] == 'sim_unstable'
                 and receipt.get('instability', {}).get('step') == row['steps'])
        _require(row['t0'] == clock and math.isfinite(row['t1']) and (row['t1'] >= clock or reset) and row['steps'] >= steps
                 and math.isfinite(row['model_s']) and row['model_s'] >= model_s, 'Invalid call clocks')
        clock, steps, model_s = row['t1'], row['steps'], row['model_s']
    _require(steps == receipt['perf']['steps'] and count == receipt['efficiency']['robot_calls']
             and calls[-1]['over'] == receipt['terminated'], 'Recording tail mismatch')


def _simulate(m, start, rows):
    """Evaluate once through the first terminal rule and check all call boundaries."""
    ep = runner.build_episode(None, m, evaluating=True)
    try:
        _require(not ep.log.dir and not ep.deferred, 'Expected a workspace-free replay')
        for key in ('model_fingerprint', 'assets_digest', 'randomization'):
            _require(records._plain(ep.start_info[key]) == records._plain(start[key]), f'Opening differs: {key}')
        ep.verify_tail = True
        ep.begin()
        consumed = 0

        def replay_rows():
            nonlocal consumed
            for row in rows:
                if ep.s['over'] is not None:
                    break
                _require(round(ep.b.t, 4) == row['t0'], 'Call start differs')
                yield row
                consumed += 1
                _require(ep.s['steps'] == row['steps'] and ep.s['calls'] == row['calls']
                         and round(ep.b.t, 4) == row['t1'] and ep.s['over'] == row['over']
                         and ep.last_hash == row['state_hash'], f"Physics mismatch at call {row['call']}")

        ep.fast_forward(replay_rows(), mute=True)
        _require(consumed == len(rows), 'Replay ended before the final call')
        _require(ep.grade is not None and ep.s['graded'], 'Replay did not produce a grade')
        if ep.credit_end is not None:
            rule = ep.grade['terminated'].removeprefix('fail_rule:')
            _require(not ep.grade['success'] and any(r['id'] == rule and r['terminal'] and r['triggered']
                     for r in ep.grade['fail_rules']), 'Unconfirmed terminal rule')
        calls, steps = ep.credit_end or (ep.s['calls'], ep.s['steps'])
        return ep.grade, calls, steps, ep.credit_end is not None, getattr(ep, 'penetration', None)
    finally:
        if not ep.s['over']:
            ep.cameras.close()
        ep.log.close()


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def _previous(path):
    """Use only trusted local results. The checksum catches accidental edits."""
    previous = {}
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            report = json.loads(line)
            if report['verified'] is False and report['recording_reason'] == 'sim_unstable':
                continue
            for name in ('file', 'sha256', 'reused'):
                report.pop(name, None)
            checksum = report.pop('score_sha256', None)
            _require(checksum == _digest(report) and report['graded'] is True and report['verified'] is True
                     and report['physics_replayed'] is False, 'Invalid prior score')
            key = report['recording_sha256']
            _require(key not in previous, 'Duplicate prior score')
            previous[key] = dict(report, score_sha256=checksum, reused=True)
    return previous


def grade(source, *, replay=False):
    """Verify and score a completed production directory or sealed tar, without changing it."""
    return _grade(source, None, replay=replay)


def _grade(source, previous, *, replay=False):
    key = None
    if hasattr(source, 'recording_manifest'):
        m, start, rows, receipt = source.recording_manifest, source.start_info, source.log.mem['call'], source.recording
        _require(receipt and rows, "Incomplete in-memory recording")
        _validate(rows, receipt)
    else:
        m, start, rows, receipt, key, _ = _read(source, replay=replay)
        if previous and key in previous:
            from .task import Task
            cached = previous[key]
            task = Task(os.path.join(paths.ROOT, m['task']['dir']), measurements_only=True)
            _require(task.hashes()['task'] == m['task']['hashes']['task'] and cached['run_id'] == m.get('run_id')
                     and cached['grade']['task_id'] == task.id == receipt['task_id'], 'Prior score identity mismatch')
            return cached
    if receipt['terminated'] == 'sim_unstable':
        # An engine reset can rewind time and destroy the pre-failure state. Do not
        # claim successful replay, or abort a whole batch on a known invalid episode.
        return dict(verified=False, match=False, graded=False, run_id=m.get('run_id'),
                    recording_reason='sim_unstable', instability=receipt.get('instability'),
                    recorded_steps=receipt['perf']['steps'], capture_perf=receipt['perf'],
                    grade=dict(task_id=receipt['task_id'], terminated='sim_unstable',
                               valid=False, success=False, milestone_score=None))
    if replay:
        grade, calls, steps, cut, penetration = _simulate(m, start, rows)
    else:
        _require(m.get('evidence_version') == evidence.VERSION and all('evidence' in row for row in rows),
                 'No supported measurements. Use explicit replay with the original checkout.')
        grade, calls, steps = evidence.grade(m, rows, receipt)
        cut, penetration = False, None
    if receipt['terminated'] in ('wall_cap', 'sim_unstable') or receipt['robot_truth_leaks']:
        grade['valid'] = False
    report = records._plain(dict(verified=True, graded=True, match=True, grade=grade, calls=calls, steps=steps,
                                 penetration=penetration, perf=grade['perf'], grade_diffs=[], state_hash_mismatches=[], scene_changed=False,
                                 recorded_steps=receipt['perf']['steps'], recorded_calls=receipt['efficiency']['robot_calls'],
                                 unused_steps=receipt['perf']['steps'] - steps, full_capture_rechecked=cut,
                                 recording_reason=receipt['terminated'], capture_perf=receipt['perf'], run_id=m.get('run_id')))
    report.update(physics_replayed=replay, verification_scope='physics' if replay else 'recorded measurements')
    if not replay:
        report.update(match=None, state_hash_mismatches=None, scene_changed=None, grade_diffs=None)
    if key is not None:
        report['recording_sha256'] = key
        report.update(score_sha256=_digest(report), reused=False)
    return report


def reports(path, *, reuse=None, review_only=False):
    """Stream one JSON result per archive in the batch index, or a single episode."""
    previous = _previous(reuse) if reuse else None

    def evaluate(source):
        return review(source) if review_only else _grade(source, previous)

    path = Path(path)
    if not (path / 'batch.json').is_file():
        yield evaluate(path)
        return
    seen = set()
    with (path / 'index.jsonl').open() as index:
        for line in index:
            row = json.loads(line)
            name = row['file']
            _require(os.path.basename(name) == name and name.endswith('.tar'), 'Invalid batch member')
            source = path / name
            _require(name not in seen and not source.is_symlink(), 'Duplicate or linked batch archive')
            seen.add(name)
            with source.open('rb') as stream:
                _require(hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256'], 'Changed batch archive')
            result = evaluate(source)
            _require(result['run_id'] == row['name'], 'Batch episode identity mismatch')
            yield dict(result, file=name, sha256=row['sha256'])
    _require(seen, 'No sealed episodes in batch index')
