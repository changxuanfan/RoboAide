"""Record a local script and inspect the saved motion without re-running physics.

    python -m roboaide.harness.offline record D02-06 --script calls.json --runs runs --run-id trial
    python -m roboaide.harness.offline grade runs/trial
    python -m roboaide.harness.offline grade runs/trial --replay

calls.json is a list such as [{"tool":"wait","args":{"seconds":0.1}},{"tool":"done"}].
Use trusted local inputs only. Recording excludes code execution and images. The default
motion review is not a task verdict or safety check. Only --replay runs physics again.
"""
import argparse
import json
import os
import re
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from .agent.util import canon, read_json, sha_file, write_json

FORMAT = 'roboaide-recording-v2'
RECORDING = 'recording.json'
MOTION_OPS = frozenset('base_velocity joints gripper home submit set_posture set_base_height set_torso_rpy'.split())
ROBOT_OPS = MOTION_OPS.union('state capabilities camera_info job stop wait_events action_batch estop cancel ik ft tare set_base_acceleration'.split())
TOOLS = ('robot', 'wait', 'report', 'done')


def check_call(tool, args):
    """Only allow the non-rendering local tool subset. Episode still checks each tool's own schema."""
    if tool not in TOOLS or not isinstance(args, dict) or 'cameras' in args:
        raise ValueError(f'Unsupported recording call: {tool!r}')
    json.dumps(args, allow_nan=False)
    if tool != 'robot':
        return
    op, data = args.get('op'), args.get('data')
    if not isinstance(op, str) or op not in ROBOT_OPS or not isinstance(data, dict):
        raise ValueError('Expected a supported robot op and a data object')
    if op == 'action_batch':
        items = data.get('actions')
        if not isinstance(items, list) or not items:
            raise ValueError('Expected a nonempty list of robot actions')
        for item in items:
            if (not isinstance(item, dict) or not isinstance(item.get('op'), str) or item['op'] not in MOTION_OPS
                    or not isinstance(item.get('data', {}), dict) or 'cameras' in item):
                raise ValueError('Unsupported batched robot action')


class _Script:
    def __init__(self, rows):
        if not isinstance(rows, list) or not rows:
            raise ValueError('Expected a nonempty JSON array of tool calls')
        for row in rows:
            if not isinstance(row, dict) or set(row) not in ({'tool'}, {'tool', 'args'}):
                raise ValueError('Each script entry needs tool and optional args')
            check_call(row['tool'], row.get('args', {}))
        self.rows = rows

    def run(self, client):
        client.hello()
        for row in self.rows:
            if client.call(row['tool'], row.get('args', {})).get('finished'):
                break


def _opening(task, episode):
    from roboaide import catalog
    for row in catalog.requests():
        path = catalog.ROOT / Path(row['file']).parent
        if str(task).upper() == row['id'] or Path(task).absolute() == path:
            if episode is None:
                episode = row['ordinal']
            if type(episode) is not int or not 0 <= episode < row['starts']:
                raise ValueError(f"Opening outside the recorded range for {row['id']}")
            return str(path), episode
    raise ValueError('Expected a released development request ID or task directory')


def _task_path(task, episode):
    """A replay must specify the actual opening, not fall back to the catalog default."""
    if episode is None:
        raise ValueError('Missing recorded opening')
    return _opening(task, episode)[0]


def _seal(folder, ep, manifest):
    """Publish the receipt last, after both writers have closed. No completion marker on failure."""
    from . import records
    s = ep.s
    if s['over'] not in ('done', 'agent_stopped', 'budget_time') or s['graded'] or ep.grade is not None:
        raise ValueError('Expected a finished, ungraded capture')
    for name in (RECORDING, records.RESULT, *records.RECOVERY_FILES):
        if os.path.lexists(folder / name):
            raise ValueError(f'Unexpected file in recording: {name}')
    files = {}
    for name in (records.MANIFEST, records.LOG, records.MOTION):
        p = folder / name
        if not p.is_file() or p.is_symlink() or p.stat().st_nlink != 1:
            raise ValueError(f'Missing or linked recording file: {name}')
        p.chmod(0o600)
        files[name] = dict(bytes=p.stat().st_size, sha256=sha_file(p))
    if canon(read_json(folder / records.MANIFEST)) != canon(manifest):
        raise ValueError('Manifest changed during capture')
    index, motion = manifest['motion_index'], ep.log.motion
    if motion is None or motion.n != index['nq'] + 7 * index['nmocap']:
        raise ValueError('Recorded motion does not match the model index')
    if files[records.LOG]['bytes'] != ep.log.log.size or files[records.MOTION]['bytes'] != motion.size:
        raise ValueError('Incomplete recording')
    last = None
    count = ends = 0
    for count, row in enumerate(records.read_log(str(folder)), 1):
        if count == 1:
            if row['k'] != 'note' or row.get('what') != 'start':
                raise ValueError('Missing opening note')
        elif row['k'] == 'call':
            digest = row.get('response_sha256')
            if 'response' in row or not isinstance(digest, str) or not re.fullmatch('[0-9a-f]{64}', digest):
                raise ValueError('Expected recording calls with response digests only')
            last = row
        elif (row['k'] == 'event' and row.get('src') == 'harness' and row.get('type') == 'episode_end'
              and row.get('reason') == s['over']):
            ends += 1
        else:
            raise ValueError('Unexpected record in motion log')
    if count != ep.log.log.count or ends != 1:
        raise ValueError('Invalid recording log')
    if not last or any(last[key] != s[key] for key in ('calls', 'steps', 'over')) or last['state_hash'] != ep.last_hash:
        raise ValueError('Final call does not match the recorded episode')
    receipt = dict(format=FORMAT, complete=True, graded=False, calls=s['calls'], steps=s['steps'], reason=s['over'], files=files)
    write_json(folder / RECORDING, receipt)
    return receipt


def record_inproc(task_dir, robot_agent, episode=None, *, runs_root, run_id=None, scene_options=None,
                  contact_events=False, direct_only=False, engine=None):
    """Run a trusted local agent.run(client) at the request's catalog opening unless overridden.

    Return (ungraded receipt, episode, absolute run directory).
    """
    from roboaide import paths

    from . import records, runner
    from .agent.schema import check_json_schema
    from .motion_review import build_index
    if run_id is None:
        run_id = 'capture-' + uuid4().hex
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', run_id):
        raise ValueError('run_id must be a single directory name')
    if not runs_root or not callable(getattr(robot_agent, 'run', None)):
        raise ValueError('Expected a runs directory and trusted local agent')
    if direct_only and not contact_events:
        raise ValueError("Direct-only mode requires contact events")
    options = dict(scene_options or {})
    threads = options.get('threads', 1)
    if options.keys() - {'threads'} or type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError('The only scene option is threads (1–32)')
    from roboaide import acceleration
    acceleration.configure(engine)
    task, episode = _opening(task_dir, episode)
    root = Path(runs_root).resolve()
    pack = paths.check_pack(strict=True)
    # prepare_run creates a fresh folder exclusively, never resumes or overwrites an old run.
    run_dir = runner.prepare_run(task, runs_root=str(root), episode=episode, robot_agent={'kind': 'inproc'},
                                 isolation='none', run_id=run_id, scene_options=options, formal=False, capture_only=True, engine=engine)
    folder = Path(run_dir)
    folder.chmod(0o700)  # never depend on the caller’s umask for the recording directory
    manifest = read_json(folder / records.MANIFEST)
    if (manifest['formal'] is not False or manifest['code_tool'] or manifest['tool_profile'] != 'standard'
            or manifest['observation'] != 'camera' or manifest['records'] != {'motion': 'compact'}):
        raise ValueError('Recording requires standard, nonformal development settings without code execution')
    manifest.update(capture_only=True, recording_version=2, asset_manifest_sha256=pack)
    write_json(folder / records.MANIFEST, manifest)

    class Client(runner.InprocClient):
        def hello(self):
            # Episode shares nested schemas with the online tools. Project only this client's copy.
            opening = deepcopy(super().hello())
            tools = []
            for tool in opening['tools']:
                if tool['name'] not in TOOLS:
                    continue
                props = tool['parameters']['properties']
                props.pop('cameras', None)
                if tool['name'] == 'robot':
                    ops = [op for op in props.get('op', {}).get('enum', ()) if op in ROBOT_OPS]
                    if not ops:
                        continue
                    props['op']['enum'] = ops
                tools.append(tool)
            opening['tools'] = tools
            return opening

        def call(self, tool, args):
            check_call(tool, args)
            spec = self.ep.toolmap.get(tool)
            if not spec or check_json_schema(args, spec['parameters']):
                raise ValueError(f'Invalid recording arguments for {tool}')
            return super().call(tool, args)

    stream = None
    ep = runner.build_episode(run_dir, manifest, prewarm=False, capture_only=True)
    try:
        try:
            if not ep.capture_only:
                raise ValueError('Expected capture-only episode')
            # The compiled model fixes qpos offsets. Store its index once, before the first frame.
            index = build_index(ep.b.model)
            if not isinstance(index, dict) or any(type(index.get(k)) is not int or index[k] < 0 for k in ('nq', 'nmocap')):
                raise ValueError('Expected a motion index for the recorded model')
            if canon(read_json(folder / records.MANIFEST)) != canon(manifest):
                raise ValueError('Manifest changed during setup')
            manifest['motion_index'] = index
            if contact_events:
                manifest['contact_events'] = dict(format='roboaide-direct-contact-v1', direct_only=direct_only)
            write_json(folder / records.MANIFEST, manifest)
            ep.log.note('start', **ep.start_info)
            ep.begin()
            if contact_events:
                from .contact_events import ContactEvents
                stream = (folder / 'contacts.jsonl').open('xb')
                ep.contact_events = ContactEvents(stream, ep.b)
            diagnostics = nullcontext()
            if direct_only:
                from roboaide.resident.contact_force import direct_capture
                diagnostics = direct_capture(ep.b.data)
            with diagnostics:
                robot_agent.run(Client(ep))
            if ep.s['over'] is None:
                ep.external_end('agent_stopped')
        finally:
            ep.log.close()
        receipt = _seal(folder, ep, manifest)
        if stream is not None:
            ep.contact_events.finish(receipt)
        return receipt, ep, run_dir
    finally:
        if stream is not None:
            stream.close()


def main(argv=None):
    from roboaide.acceleration import fast_devices
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)
    record = sub.add_parser('record', help='capture a JSON action script without evaluating it')
    record.add_argument('task', help='request ID or task directory')
    record.add_argument('--episode', type=int, help='zero-based opening (default: request catalog ordinal)')
    record.add_argument('--script', required=True, type=Path)
    record.add_argument('--runs', required=True, type=Path)
    record.add_argument('--run-id')
    record.add_argument('--contacts', action='store_true', help='save direct contact intervals and normal force peaks')
    record.add_argument('--direct-only', action='store_true',
                        help='with --contacts, omit secondary resident force diagnostics during action capture')
    record.add_argument('--threads', type=int)
    grade = sub.add_parser('grade', allow_abbrev=False, help='review compact motion without re-simulation')
    grade.add_argument('run_dir')
    grade.add_argument('--replay', action='store_true', help='re-simulate physics to evaluate task rules')
    record.add_argument("--engine", choices=("rm", "official"))
    for command in (record, grade):
        command.add_argument('--fast-devices', action='store_true', help='use the optional compiled dispatch extension')
    args = parser.parse_args(argv)
    if not args.fast_devices:
        return _execute(args)
    with fast_devices():
        return _execute(args)


def _execute(args):
    try:
        if args.command == 'grade':
            if args.replay:
                source = Path(args.run_dir)
                if source.is_file() or (source / "result.json").is_file():
                    from .production_grade import grade
                    result = grade(source)
                else:
                    from .offline_grade import grade_recording
                    result = grade_recording(args.run_dir)
            else:
                from .motion_review import review_recording
                result = review_recording(args.run_dir)
            status = 0 if result.get('verified') is True else 2
        else:
            agent = _Script(read_json(args.script))
            options = {} if args.threads is None else {'threads': args.threads}
            receipt, _, folder = record_inproc(args.task, agent, args.episode, runs_root=args.runs,
                                                run_id=args.run_id, scene_options=options, contact_events=args.contacts,
                                                direct_only=args.direct_only, engine=args.engine)
            result, status = dict(run_dir=folder, **receipt), 0
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        return status
    except (OSError, RuntimeError, ValueError) as exc:
        print(json.dumps({'error': str(exc)}))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
