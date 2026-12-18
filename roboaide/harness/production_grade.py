"""Read-only physical scoring of trusted Agent recordings. Never open a live workspace."""
import hashlib
import json
import math
import os
import platform
from pathlib import Path

from roboaide import paths

from . import records, runner


def _require(condition, message):
    if not condition:
        raise records.RunModeError(message)


def _read(source):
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
    runner.verify_runtime(m)
    _require(m['code']['tree_sha'] == runner.code_version()['tree_sha']
             and m['host']['mujoco'] == runner._mujoco_version() and m['host']['python'] == platform.python_version(),
             'Use the original code, physics engine and Python version')
    if m.get('formal'):
        _require(paths.check_pack(strict=True) == m['asset_manifest_sha256'], 'Asset pack differs')
    start, calls = None, []
    with records._open_member(source, records.LOG) as stream:
        for line in stream:
            row = records._parse_line(line[:-1]) if line.endswith(b'\n') else None
            _require(row is not None, 'Damaged call journal')
            if row['k'] == 'note' and row['what'] == 'start':
                _require(start is None and not calls, 'Invalid opening')
                start = row
            if row['k'] == 'call':
                calls.append(row)
    receipt = result['recording']
    _require(start and calls and m['task']['id'] == receipt['task_id'], 'Incomplete recording')
    _validate(calls, receipt)
    return m, start, calls, receipt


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


def _simulate(m, start, rows, *, check_cut=None):
    """Stop credit at the first terminal rule. Independently verify any unused trajectory."""
    scoring = check_cut is None
    ep = runner.build_episode(None, m, evaluating=scoring)
    try:
        _require(not ep.log.dir and ep.deferred != scoring, 'Expected a workspace-free replay')
        for key in ('model_fingerprint', 'assets_digest', 'randomization'):
            _require(records._plain(ep.start_info[key]) == records._plain(start[key]), f'Opening differs: {key}')
        matched = False
        if not scoring:
            frame = ep._frame

            def observe(force=False):
                nonlocal matched
                if not matched and ep.s['steps'] == check_cut[0]:
                    _require(ep.b.state_hash() == check_cut[1], 'Terminal prefix state mismatch')
                    matched = True
                frame(force=force)
            ep._frame = observe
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
                if scoring and (ep.s['over'] or '').startswith('fail_rule:'):
                    _require(ep.s['steps'] <= row['steps'], 'Terminal beyond recorded call')
                    break
                _require(ep.s['steps'] == row['steps'] and ep.s['calls'] == row['calls']
                         and round(ep.b.t, 4) == row['t1'] and ep.s['over'] == row['over']
                         and ep.last_hash == row['state_hash'], f"Physics mismatch at call {row['call']}")

        ep.fast_forward(replay_rows(), mute=True)
        if not scoring:
            _require(matched and consumed == len(rows) and not ep.s['graded'], 'Unverified trajectory tail')
            return
        _require(ep.grade is not None and ep.s['graded'], 'Replay did not produce a grade')
        cut = None
        if ep.s['over'].startswith('fail_rule:'):
            rule = ep.s['over'].split(':', 1)[1]
            _require(not ep.grade['success'] and any(r['id'] == rule and r['terminal'] and r['triggered']
                     for r in ep.grade['fail_rules']), 'Unconfirmed terminal rule')
            cut = ep.s['steps'], ep.last_hash if consumed else ep.b.state_hash()
        else:
            _require(consumed == len(rows), 'Replay ended before the final call')
        return ep.grade, ep.s['calls'], ep.s['steps'], cut, getattr(ep, 'penetration', None)
    finally:
        if not ep.s['over']:
            ep.cameras.close()
        ep.log.close()


def grade(source):
    """Verify and score a completed production directory or sealed tar, without changing it."""
    if hasattr(source, 'recording_manifest'):
        m, start, rows, receipt = source.recording_manifest, source.start_info, source.log.mem['call'], source.recording
        _require(receipt and rows, "Incomplete in-memory recording")
        _validate(rows, receipt)
    else:
        m, start, rows, receipt = _read(source)
    if receipt['terminated'] == 'sim_unstable':
        # An engine reset can rewind time and destroy the pre-failure state. Do not
        # claim successful replay, or abort a whole batch on a known invalid episode.
        return dict(verified=False, match=False, graded=False, run_id=m.get('run_id'),
                    recording_reason='sim_unstable', instability=receipt.get('instability'),
                    recorded_steps=receipt['perf']['steps'], capture_perf=receipt['perf'],
                    grade=dict(task_id=receipt['task_id'], terminated='sim_unstable',
                               valid=False, success=False, milestone_score=None))
    grade, calls, steps, cut, penetration = _simulate(m, start, rows)
    if cut is not None:
        _simulate(m, start, rows, check_cut=cut)
    if receipt['terminated'] in ('wall_cap', 'sim_unstable') or receipt['robot_truth_leaks']:
        grade['valid'] = False
    return records._plain(dict(verified=True, graded=True, match=True, grade=grade, calls=calls, steps=steps,
                               penetration=penetration, perf=grade['perf'], grade_diffs=[], state_hash_mismatches=[], scene_changed=False,
                               recorded_steps=receipt['perf']['steps'], recorded_calls=receipt['efficiency']['robot_calls'],
                               unused_steps=receipt['perf']['steps'] - steps, full_capture_rechecked=cut is not None,
                               recording_reason=receipt['terminated'], capture_perf=receipt['perf'], run_id=m.get('run_id')))


def reports(path):
    """Stream one JSON result per archive in the batch index, or a single episode."""
    path = Path(path)
    if not (path / 'batch.json').is_file():
        yield grade(path)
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
            result = grade(source)
            _require(result['run_id'] == row['name'], 'Batch episode identity mismatch')
            yield dict(result, file=name, sha256=row['sha256'])
    _require(seen, 'No sealed episodes in batch index')
