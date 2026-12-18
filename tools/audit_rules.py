"""Re-evaluate recorded conditions in a trusted local development tar. Not a new grade."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import sysconfig
import tarfile
import zlib
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import yaml

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    sys.path.insert(0, str(ROOT))

from roboaide import catalog, examples
from roboaide.harness import RPC_VERSION, VERSION, config, grader, predicates, rules
from roboaide.harness.agent.util import canon, sha, sha_file, sha_tree


class Refused(ValueError):
    """No rule report can be issued from this input."""


def require(ok, reason):
    if not ok:
        raise Refused(reason)


def decode(data):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), 'Duplicate field')
        return result

    value = json.loads(data, object_pairs_hook=unique)
    json.dumps(value, allow_nan=False)
    return value


@contextmanager
def pinned(path, digest, limit):
    """Hash first, then inspect the same open file. Do not buffer an entire media archive."""
    require(path.is_file() and not path.is_symlink(), 'Expected a regular local file')
    with path.open('rb') as f:
        before = os.fstat(f.fileno())
        require(limit is None or before.st_size <= limit, 'File too large')
        require(hashlib.file_digest(f, 'sha256').hexdigest() == digest, 'SHA-256 mismatch')
        f.seek(0)
        yield f
        after = os.fstat(f.fileno())
        require((before.st_size, before.st_ctime_ns) == (after.st_size, after.st_ctime_ns), 'Input changed')


def depth_inventory(tar, manifest, rows, lines):
    """Cross-check depth declarations, not sensor geometry or pixels."""
    names = set(tar.getnames())
    reserved = {n for n in names if n.split('/')[0] == 'depth_archive'}
    if manifest.get('depth_archive', 'raw') == 'raw':
        require(not reserved and not any('depth_sha256' in r for r in rows), 'Unexpected compact depth in raw run')
        return
    key = 'depth_archive/index.json'
    require(manifest['depth_archive'] == 'quantized' and key in reserved
            and tar.getmember(key).size <= 16 << 20, 'Missing or invalid depth inventory')
    raw = tar.extractfile(key).read()
    files = decode(raw)['files']
    require(isinstance(files, list), 'Invalid depth inventory')
    receipts = {}
    for r, line in zip(rows, lines, strict=True):
        args = r.get('args')
        depth = r['k'] == 'call' and r['tool'] == 'robot' and isinstance(args, dict) and args.get('op') == 'depth'
        if not depth or r['response']['result'].get('ok') is not True:
            require('depth_sha256' not in r, 'Unexpected depth receipt')
            continue
        result, cam = r['response']['result'], args['data']['camera']
        head = 'head_front_camera' if manifest['scene']['options']['robot'] == 'tiago_dual' else 'head_depth'
        require(cam in (head, 'wrist_left_depth', 'wrist_right_depth') and result['camera'] == cam, 'Unknown camera')
        path = result['path']
        number = re.fullmatch(r'images/depth_([0-9]{4,12})_' + cam + r'\.npy', path)
        source = 'workspace/' + path
        require(number and int(number[1]) > 0 and number[1] == f'{int(number[1]):04d}' and source not in receipts
                and re.fullmatch('[0-9a-f]{64}', r['depth_sha256']), 'Invalid depth receipt')
        h, w = result['shape']
        fraction = result['valid_fraction']
        turns = result['turned_quarters']
        require(type(turns) is int and 0 <= turns < 4 and (cam != head or turns == 0)
                and type(h) is type(w) is int and min(h, w) > 0 and result['dtype'] == 'float32'
                and result['unit'] == 'm (z along the optical axis)' and result['intrinsics']['height'] == h
                and result['intrinsics']['width'] == w and type(fraction) in (int, float) and 0 <= fraction <= 1,
                'Invalid depth metadata')
        receipts[source] = dict(source=source, member='depth_archive/' + Path(path).stem + '.rad',
                                camera=cam, role='head' if cam == head else 'wrist', shape=[h, w], call=r['call'],
                                source_sha256=r['depth_sha256'], receipt_sha256=sha(line), valid_fraction=fraction)
    require(not names.intersection(receipts) and reserved == {key, *(d['member'] for d in receipts.values())},
            'Unexpected or missing depth archive member')
    expected = [receipts[k] for k in sorted(receipts)]
    for receipt, item in zip(expected, files, strict=True):
        scale = item['units_per_m']
        require(type(scale) is int and scale in (0, 100 if receipt['role'] == 'head' else 1000)
                and re.fullmatch('[0-9a-f]{64}', item['archive_sha256'])
                and 0 < tar.getmember(receipt['member']).size <= 1 << 20, 'Invalid depth member metadata')
        # These two values are declarations, not measurements of the payload.
        receipt.update(units_per_m=scale, archive_sha256=item['archive_sha256'])
    data = dict(format='roboaide-depth-v1', depth_archive='quantized', files=expected)
    require(raw == canon(data).encode() + b'\n', 'Depth inventory disagrees with receipts')


def read_inputs(path, digest):
    with pinned(path, digest, None) as f, tarfile.open(fileobj=f, mode='r:') as tar:
        size = os.fstat(f.fileno()).st_size
        names = tar.getnames()
        require(size % 512 == 0 and size >= tar.offset + 1024, 'Incomplete tar')
        f.seek(-1024, os.SEEK_END)
        require(f.read(1024) == bytes(1024), 'Incomplete tar')
        require(len(names) <= 8192, 'Too many archive members')
        require(len(names) == len(set(names)), 'Duplicate member')
        require(all(str(Path(n)) == n and not n.startswith('/') and '..' not in Path(n).parts for n in names)
                and all(m.isfile() and not m.issparse() for m in tar), 'Ambiguous archive members')
        require(not {'recording.json', 'log.jsonl', 'motion.bin', 'manifest.json.gz'}.intersection(names), 'Not a normal run')
        for key in ('manifest.json', 'log.jsonl.gz', 'result.json', 'motion.bin.gz'):
            item = tar.getmember(key)
            require(item.isfile() and item.size > 0, 'Missing regular member')
        # Never extract the run, load checkpoints, or read the stored score, motion or media.
        require(tar.getmember('manifest.json').size <= 1 << 20, 'Oversized manifest')
        manifest = decode(tar.extractfile('manifest.json').read())
        require(tar.getmember('log.jsonl.gz').size <= 17 << 20, 'Oversized compressed log')
        z = zlib.decompressobj(31)
        log = z.decompress(tar.extractfile('log.jsonl.gz').read(), 16 << 20)
        require(z.eof and not z.unused_data and log.endswith(b'\n'), 'Incomplete or oversized log')
        rows = []
        lines = log.splitlines(keepends=True)
        for line in lines:
            match = re.fullmatch(rb'\{"crc":"([0-9a-f]{8})","rec":(.*)\}\n', line)
            require(match and zlib.crc32(match[2]) == int(match[1], 16), 'Bad record checksum')
            rows.append(decode(match[2]))
        depth_inventory(tar, manifest, rows, lines)
    return manifest, rows, size


def fingerprint(*, accelerated=False):
    """Same source scope as runner.code_version, without importing the runner or invoking Git."""
    files = [p for d in ('roboaide', 'benchmark') for p in (ROOT / d).rglob('*.py') if '__pycache__' not in p.parts]
    files.extend(ROOT / 'benchmark' / name for name in ('scenes.yaml', 'public.md'))
    hashes = {str(p.relative_to(ROOT)): sha_file(p) for p in files}
    if accelerated:
        # Match runner.code_version without loading an extension or using a path from the recording.
        extension = ROOT / 'roboaide' / 'physics' / ('_accelerated' + sysconfig.get_config_var('EXT_SUFFIX'))
        require(extension.is_file(), 'Missing original compiled dispatch extension')
        hashes['device_dispatch'] = sha_file(extension)
    return sha(canon(hashes)), len(hashes)


def load_rules(m):
    require(isinstance(m['run_id'], str) and m['run_id'] and type(m['schema_version']) is int and m['schema_version'] == 1
            and m.get('capture_only', False) is False and m.get('grading') != 'offline' and m['formal'] is False
            and m.get('depth_archive', 'raw') in ('raw', 'quantized') and m['tool_profile'] == 'standard',
            'Expected a graded development archive with the standard tool profile')
    code = m['code']
    expected = fingerprint()
    if code['n_files'] == expected[1] + 1:
        expected = fingerprint(accelerated=True)
    require(code['bench_version'] == VERSION and type(code['rpc_version']) is int and code['rpc_version'] == RPC_VERSION
            and type(code['n_files']) is int and catalog.ROOT == ROOT / 'benchmark'
            and (code['tree_sha'], code['n_files']) == expected,
            'Use the original matching source checkout')
    task = m['task']
    key = task['calibration']
    # Select the trusted local definition, never a path, module or formula from the archive.
    row, = [r for r in catalog.requests() if r['id'] == key]
    folder = (catalog.ROOT / row['file']).parent
    require(task['dir'] == str(folder.relative_to(ROOT)) and task['split'] == 'dev', 'Task path mismatch')
    total, files = sha_tree(folder)
    public = sha(canon({k: v for k, v in files.items() if k.startswith('public')}))
    require(task['hashes'] == dict(task=total, public=public) and files['public.yaml'] == row['sha256'],
            'Task hash mismatch')
    scene = row['scene']
    require(task['id'] == f'{scene}-{folder.name}' and m['scene']['id'] == scene
            and m['scene']['options']['robot'] == row['robot'] and type(m['randomization']['episode']) is int
            and m['randomization']['episode'] == row['ordinal'],
            'Use the assigned robot and primary opening')
    g = grader.Grader(examples.load(row).grader_spec)
    defaults = {k: v[0] for k, v in rules.CONSTANTS.items()}
    require(canon(m['config']['constants']) == canon(defaults), 'Constant table mismatch')
    for k, v in m['config']['overrides'].items():
        require(k in defaults and type(v) in (int, float) and math.isfinite(v), 'Unsupported override')
        g.C.table[k] = dict(g.C.table[k], value=v, source='manifest')
    require(g.C.get('sample_hz') == 10 and g.C.get('safety_hz') == 100, 'Unsupported sampling rates')
    return g


def validate_trace(raw, g):
    times, calls = raw['t'], raw['call']
    n = len(times)
    require(type(raw['version']) is int and raw['version'] == 1 and 2 <= n <= 4096 and len(calls) == n,
            'Unsupported trace version or size')
    require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in times)
            and all(0 <= b - a <= .100001 for a, b in zip(times, times[1:])), 'Invalid or missing samples')
    require(all(type(v) is int for v in calls) and calls == sorted(calls) and calls[0] == 0, 'Invalid call indices')
    require(set(raw['sig']) == set(g.atoms), 'Missing or unexpected predicate channels')
    for changes in raw['sig'].values():
        require(changes and changes[0][0] == 0, 'Missing initial predicate value')
        previous = -1
        for i, value in changes:
            require(type(i) is int and previous < i < n and type(value) is bool, 'Invalid predicate change')
            previous = i
    trace = predicates.Trace.from_json(raw)
    require(canon(trace.to_json()) == canon(raw), 'Noncanonical trace')
    return trace


def boundaries(rows, calls, history, end):
    """Check the writer order, including events that are too late to appear in grading_history."""
    start, = [i for i, r in enumerate(rows) if r['k'] == 'note' and r['what'] == 'start']
    require(start < end < history and all(r['k'] == 'note' for r in rows[:start]), 'Invalid episode boundaries')
    require(all(r['k'] in ('note', 'event', 'call', 'image', 'visual') for r in rows), 'Unexpected log record')
    expected, observed, late = [], [], []
    active = 0  # Opening samples come before the first tool. None means between calls.
    summary_seen = False
    last = calls[-1]
    # external_end logs the call before _end. Other tools finish writing their response after _finalize.
    for call in calls:
        tool, n = call['tool'], call['call']
        if tool == '<external>':
            require(call is last and not call['counted'], 'Unexpected external call')
            expected.extend([('call', n), 'end', 'history'])
        else:
            expected.append(('tool_call', tool, n, call['t0']))
            if call is last:
                if call['over'] == 'done':
                    expected.append('done')
                expected.extend(['end', 'history'])
            expected.extend([('tool_result', tool, n, call['t1']), ('call', n)])
    for i, r in enumerate(rows):
        if i == end:
            observed.append('end')
        elif i == history:
            observed.append('history')
        elif r['k'] == 'call':
            observed.append(('call', r['call']))
        elif r['k'] == 'event':
            src, kind = r['src'], r['type']
            if src == 'robot' and kind in ('tool_call', 'tool_result'):
                require(type(r['call']) is int and type(r['t']) in (int, float), 'Invalid tool boundary')
                observed.append((kind, r['tool'], r['call'], r['t']))
                active = r['call'] if kind == 'tool_call' else None
                if kind == 'tool_call' and r['tool'] == 'done':
                    require(r['valid'] is (not calls[active - 1]['counted']), 'Invalid done call')
            elif (src, kind) == ('robot', 'done'):
                require(type(r['call']) is int and r['call'] == active == last['call']
                        and type(r['t']) in (int, float) and r['t'] == last['t1'], 'Invalid done event')
                observed.append('done')
            elif i < end and src == 'harness' and kind in ('stage_start', 'stage_complete', 'fail_rule'):
                require(type(r['call']) is int and r['call'] == active and type(r['t']) in (int, float),
                        'Rule event outside its call')
            elif i > end:
                require(type(r['call']) is int and r['call'] == last['call'] and type(r['t']) in (int, float)
                        and r['t'] == last['t1'], 'Event outside terminal boundary')
                if i < history:
                    require(not summary_seen and (src, kind) == ('harness', 'penetration_summary'),
                            'Unexpected event after end')
                    summary_seen = True
                    continue
                require(last['tool'] != '<external>' and observed[-1] == 'history', 'Event after final reply')
                if (src, kind) == ('harness', 'fail_rule'):
                    late.append((r['rule'], r['terminal']))
                else:
                    require((src, kind) == ('harness', 'penetration_warning')
                            or (src, kind) == ('robot', 'run_code_usage') and last['tool'] == 'run_code'
                            or (src, kind) in (('robot', 'tool_timeout'), ('harness', 'robot_truth_leak'))
                            and r['tool'] == last['tool'] == 'robot', 'Unexpected terminal event')
    require(observed == expected, 'Call or terminal sequence mismatch')
    return late


def ledger(rows, g, budget):
    notes = [r for r in rows if r['k'] == 'note']
    require(not any(r['what'] in ('resume', 'gave_up', 'crash', 'model_paused') or 'state_hash_mismatches' in r
                    or r.get('resume', False) is not False or r.get('continuing', False) is not False
                    or type(r.get('resumes', 0)) is not int or r.get('resumes', 0) != 0 for r in notes), 'Resumed or interrupted runs are unsupported')
    index, = [i for i, r in enumerate(rows) if r['k'] == 'note' and r['what'] == 'grading_history']
    end_index, = [i for i, r in enumerate(rows) if r['k'] == 'event' and r['type'] == 'episode_end']
    end = rows[end_index]
    require(end['src'] == 'harness', 'Unexpected termination source')
    tr = validate_trace(rows[index]['trace'], g)
    events = [{k: v for k, v in r.items() if k != 'k'} for r in rows[:index] if r['k'] == 'event']
    require(canon(events) == canon(tr.events), 'Event streams disagree')
    reason = end['reason']
    require(reason in ('done', 'agent_timeout', 'agent_stopped', 'budget_time') or reason.startswith('fail_rule:'),
            'Invalid or unsupported ending')
    calls = [r for r in rows if r['k'] == 'call']
    count = step = 0
    last = round(tr.t[0], 4)
    for i, row in enumerate(calls, 1):
        require(type(row['counted']) is bool and type(row['call']) is int and row['call'] == i
                and type(row['calls']) is int, 'Missing call or legacy call format')
        require(type(row['steps']) is int and type(row['t0']) in (int, float) and type(row['t1']) in (int, float)
                and row['t1'] == round(tr.t[0] + row['steps'] * .001, 4),
                'Step count does not match the development clock')
        count += int(row['counted'])
        require(row['calls'] == count and row['t0'] == last and row['t1'] >= last and row['steps'] >= step,
                'Call clock mismatch')
        require(row['counted'] or (i == len(calls) and row['tool'] in ('done', '<external>')), 'Uncounted action')
        require((row['over'] is None) == (i < len(calls)), 'Unexpected call after termination')
        step, last = row['steps'], row['t1']
    require(calls and calls[-1]['over'] == reason and type(end['call']) is int and end['call'] == len(calls)
            and type(end['t']) in (int, float)
            and count == tr.call[-1] and last == end['t'] == round(tr.t[-1], 4),
            'Inconsistent termination')
    late = boundaries(rows, calls, index, end_index)
    # Samples use the number of counted calls. A valid done or an external stop advances
    # the event's call number but neither the counted-call counter nor the clock.
    last_call = calls[-1]
    if not last_call['counted']:
        require(last_call['t0'] == last and ((last_call['tool'] == 'done') == (reason == 'done'))
                and not reason.startswith('fail_rule:'), 'Invalid uncounted stop')
    else:
        require(reason == 'budget_time' or reason.startswith('fail_rule:'), 'Expected an uncounted stop')
        if reason == 'budget_time':
            # _advance stops on the first crossing step. The log rounds model time to 1 ms.
            # External stops while waiting for the model do not give us this evidence.
            limit, model = budget['time_s'], last_call['model_s']
            require(type(limit) in (int, float) and limit > 0 and type(model) in (int, float) and model >= 0
                    and last_call['t0'] < last and -.000501 <= step * .001 + model - limit <= .001501,
                    'Recorded action does not reach the budget on its final step')
    for i, (t, c) in enumerate(zip(tr.t, tr.call)):
        if c == 0:
            require(t == tr.t[0], 'Sample before any counted call must be at opening time')
        else:
            row = calls[c - 1]
            require(row['t0'] <= round(t, 4) <= row['t1'], 'Sample outside the named call')
            if i not in (tr.done_i, len(tr.t) - 1):
                # Only a step can produce a regular callback. Safety events may sample early.
                elapsed = t - tr.t[0]
                require(round(t, 4) > row['t0'] and t > tr.t[i - 1]
                        and abs(elapsed - round(elapsed, 2)) < 1e-6, 'Invalid sample clock')
    if reason == 'done':
        require(type(tr.done_i) is int
                and tr.done_i == len(tr.t) - 2 and tr.t[-2] == tr.t[-1] and tr.call[-2] == count
                and len(tr.t) >= 3 and tr.t[-2] - tr.t[-3] < .1 - 1e-9, 'Invalid done boundary')
    else:
        require(tr.done_i is None, 'Unexpected done')
        if reason == 'budget_time':
            require(tr.t[-1] - tr.t[-2] < .1 - 1e-9, 'Missing scheduled sample before finalization')
        if last_call['tool'] == '<external>':
            require(last_call.get('args', {}).get('reason', reason) == reason, 'External stop reason mismatch')
    return tr, reason, late


def replay(g, tr, reason, late=None):
    """Replay only the released single-stage formulas. No fresh physical observations."""
    stage, = g.stages
    # Logs have no event cursor per sample. Refuse future formulas that need one.
    def supported(node):
        op = node['op']
        if op == 'atom':
            return True
        if op == 'all':
            return all(supported(n) for n in node['args'])
        return op in ('not', 'holds_for') and supported(node['arg'])
    formulas = [stage['complete'], stage['success'], *(m['when'] for m in stage['milestones']),
                *(r['when'] for r in g.fail_rules)]
    require(stage['premise'] is None and all(map(supported, formulas)), 'Unsupported rule family')

    def point(i):
        if i is not None:
            return dict(sample=i, counted_calls=tr.call[i], elapsed_s=round(tr.t[i] - tr.t[0], 3))

    expected, deferred = [], []
    first_trigger = cut = None
    for i, (t, call) in enumerate(zip(tr.t, tr.call)):
        g.trace.add(t, call, {key: values[i] for key, values in tr.sig.items()})
        started, completed, fired = g._advance()
        if fired and first_trigger is None:
            first_trigger = dict(rule=fired[0]['id'], **point(i))
        # Episode._done and _finalize sample predicates but do not emit stage or failure callbacks.
        if i == tr.done_i:
            g.trace.done_i = i
        elif i != len(tr.t) - 1:
            expected.extend(('stage_complete', k, call, round(t, 4), None) for k in completed)
            expected.extend(('stage_start', k, call, round(t, 4), None) for k in started)
            for r in fired:
                # _sample resumes its callback loop after a terminal rule returns from _finalize.
                if cut is not None:
                    deferred.append((r['id'], r['terminal']))
                    continue
                expected.append(('fail_rule', r['id'], call, round(t, 4), r['terminal']))
                if r['terminal']:
                    require(i == len(tr.t) - 2 and t == tr.t[-1], 'Trace continues after terminal rule')
                    cut = 'fail_rule:' + r['id']
    markers = [(e['type'], e['rule'] if e['type'] == 'fail_rule' else e['stage'], e['call'], e['t'], e.get('terminal'))
               for e in tr.events if e['src'] == 'harness' and e['type'] in ('stage_start', 'stage_complete', 'fail_rule')]
    require(canon(deferred) == canon(late or []), 'Unexpected or missing post-history rule')
    require(canon(markers) == canon(expected) and cut == (reason if reason.startswith('fail_rule:') else None),
            'Recomputed rule transitions disagree with log')
    # This is a fresh, isolated grader. Do not let an empty SafetyMonitor look like a clean safety record.
    g.monitor = SimpleNamespace(finish=lambda *args: None)
    result = g.grade(None, reason, tr.call[-1], tr.t[-1] - tr.t[0])
    s, = result['stages']

    # Only expose failed clauses from the trusted stage formula, never tool arguments or responses.
    def unmet(node):
        if node['value']:
            return []
        if node['op'] == 'all':
            return [clause for child in node['args'] for clause in unmet(child)]
        return [node]

    judged = tr.done_i if tr.done_i is not None else len(tr.t) - 1
    return dict(first_trigger=first_trigger, premise_ok=result['premise_ok'], rule_condition=result['success'],
                milestone_score=result['milestone_score'],
                stage=dict(id=s['id'], completed=s['completed'], condition=s['success'], end_s=s['t_end'],
                           first_completion=point(g.s['stage'][s['id']]['end']), judged_at=point(judged),
                           unmet=unmet(s['tree']), milestones={m['id']: m['done'] for m in s['milestones']}),
                triggered=[r['id'] for r in result['fail_rules'] if r['triggered']],
                disabled_would_trigger=[r['id'] for r in result['fail_rules'] if r.get('would_trigger')])


def reference(path, digest, manifest, size, archive_sha):
    """Read a pinned original batch index. Never recover an index or follow a row's filename."""
    with pinned(path, digest, 2 << 20) as f:
        raw = f.read((2 << 20) + 1)
    mode = manifest.get('depth_archive', 'raw')
    require(raw.endswith(b'\n'), 'Empty or torn index')
    seen_names, seen_digests = set(), set()
    target = None
    for line in raw[:-1].split(b'\n'):
        row = decode(line)
        # Preserve the writer's precision: a longer decimal can parse to the same binary float.
        require(json.dumps(row, ensure_ascii=False).encode() == line, 'Expected an unchanged index row')
        if mode == 'quantized':
            require(row.pop('depth_archive', None) == mode, 'Index depth archive mode mismatch')
        require(set(row) == {'task', 'robot', 'model', 'episode', 'name', 'file', 'bytes', 'sha256', 'calibration',
                             'state', 'valid', 'terminated', 'premise_ok', 'success', 'milestone_score', 'efficiency'},
                'Expected a development batch index')
        name, seal = row['name'], row['sha256']
        require(type(row['episode']) is int and row['episode'] >= 0 and config.NAME_RE.fullmatch(row['model'])
                and name == config.episode_name(row) and row['file'] == name + '.tar'
                and type(row['bytes']) is int and row['bytes'] > 0 and re.fullmatch('[0-9a-f]{64}', seal),
                'Malformed index identity')
        require(name not in seen_names and seal not in seen_digests, 'Duplicate index identity or archive')
        seen_names.add(name)
        seen_digests.add(seal)
        if name == manifest['run_id']:
            target = row
    require(target is not None and target['sha256'] == archive_sha and target['bytes'] == size
            and target['task'] == Path(manifest['task']['dir']).name
            and target['calibration'] == manifest['task']['calibration']
            and target['robot'] == manifest['scene']['options']['robot']
            and target['episode'] == manifest['randomization']['episode'], 'No matching indexed archive')
    require(target['state'] == 'finished' and target['valid'] is True, 'Ineligible indexed result')
    score, eff = target['milestone_score'], target['efficiency']
    require(type(target['success']) is bool and type(target['premise_ok']) is bool
            and isinstance(target['terminated'], str) and target['terminated']
            and type(score) is float and 0 <= score <= 1 and round(score, 4) == score, 'Malformed rule reference')
    require(set(eff) == {'robot_calls', 'sim_time_s', 'model_time_s', 'budget_used_s'}
            and type(eff['robot_calls']) is int and eff['robot_calls'] >= 0
            and all(type(eff[k]) is float and eff[k] >= 0 and round(eff[k], 3) == eff[k]
                    for k in ('sim_time_s', 'model_time_s', 'budget_used_s')), 'Malformed efficiency reference')
    return {**target, **eff}


def audit(path, digest, *, index=None, index_sha256=None):
    try:
        require((index is None) == (index_sha256 is None), 'Supply both --index and --index-sha256 or neither')
        manifest, rows, size = read_inputs(path, digest)
        g = load_rules(manifest)
        trace, reason, late = ledger(rows, g, manifest['budget'])
        report = dict(mode='recorded_rule_audit', graded=False, attribution='not assessed',
                      safety='not assessed', physics='not verified',
                      task=manifest['task']['calibration'], archive_sha256=digest, terminated=reason,
                      runtime_sha256=manifest['code']['tree_sha'], task_sha256=manifest['task']['hashes']['task'],
                      depth_archive='omitted' if manifest.get('retention') in ('minimal', 'minimal-batch') else manifest.get('depth_archive', 'raw'), media='not verified',
                      samples=len(trace.t), counted_calls=trace.call[-1], sim_time_s=round(trace.t[-1] - trace.t[0], 3),
                      **replay(g, trace, reason, late))
        if index is None:
            return dict(report, comparison='not_compared')
        # Freeze all six scalar values before opening the reference. No score feeds back into replay.
        frozen = (('success', report['rule_condition']), ('milestone_score', report['milestone_score']),
                  ('premise_ok', report['premise_ok']), ('terminated', reason),
                  ('robot_calls', report['counted_calls']), ('sim_time_s', report['sim_time_s']))
        row = reference(index, index_sha256, manifest, size, digest)
        matched = [k for k, v in frozen if row[k] == v]
        different = [k for k, v in frozen if row[k] != v]
        return dict(report, comparison='mismatch' if different else 'match', reference_kind='batch_index',
                    index_sha256=index_sha256, matched_fields=matched, different_fields=different)
    except Refused:
        raise
    except (OSError, KeyError, IndexError, TypeError, ValueError, AttributeError, ArithmeticError,
            RecursionError, zlib.error, tarfile.TarError, yaml.YAMLError) as exc:
        raise Refused('Malformed archive, index or unsupported checkout') from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--sha256', required=True, help='Expected SHA-256 from an independent trusted source')
    parser.add_argument('--index', type=Path, help='Optional original batch index.jsonl')
    parser.add_argument('--index-sha256', help='Independent SHA-256 of the exact index snapshot')
    args = parser.parse_args()
    try:
        report = audit(args.archive, args.sha256, index=args.index, index_sha256=args.index_sha256)
        print(json.dumps(report, indent=2))
        return 1 if report['comparison'] == 'mismatch' else 0
    except Refused as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
