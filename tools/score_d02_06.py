"""Grade and replay a fixed, deliberately incomplete TIAGo Dual development episode."""

import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_tiago import ROBOT, ROOT, check_inputs, require

from roboaide.harness import records, runner
from roboaide.harness.agent.main import ScriptedAgent
from roboaide.harness.task import Task


def run():
    check_inputs()
    folder = ROOT / 'benchmark/s02/tasks/d02-06'
    task = Task(str(folder))
    rows = json.loads((ROOT / 'benchmark/requests.json').read_bytes())
    (row,) = [r for r in rows if r['id'] == 'D02-06']
    require(hashlib.sha256((folder / 'public.yaml').read_bytes()).hexdigest() == row['sha256'], 'Wrong request')
    require(task.meta['split'] == 'dev' and task.init['service'] == 'D02-06', 'Wrong task')
    require(runner.scene_options(task)['robot'] == row['robot'] == ROBOT, 'Wrong robot')
    require(task.public['tool_profile'] == 'standard' and not task.public.get('code_tool'), 'Wrong tool profile')

    # This turns the head but never touches the fridge. The grader should award no credit.
    target = 0.05
    agent = ScriptedAgent([
        dict(tool='robot', args=dict(op='state', data={})),
        dict(tool='robot', args=dict(op='joints', data=dict(group='head', positions=[target, -0.3], duration=0.20))),
        dict(tool='robot', args=dict(op='state', data={})),
        dict(tool='done'),
    ])
    with tempfile.TemporaryDirectory(prefix='roboaide-d02-06-') as root:
        grade, ep, log = runner.run_inproc(str(folder), agent, runs_root=root, debug=True, engine='official', scene_options={'images': 'mujoco'})
        require(not ep.b.info['standin_robot'] and ep.b.info['person'] == 'old_person', 'Wrong scene')
        require(ep.b.force_contacts and ep.b.proximity().get('distance_guard'), 'Missing resident checks')
        require(not grade['boundary']['images_taken'] and not grade['boundary_robot']['robot_truth_leaks'],
                'Unexpected observations')
        require(not ep.b.unstable and not any(w.number for w in ep.b.data.warning), 'Unstable simulation')
        before, motion, after, done = [r['response']['result'] for r in records.records(log, 'call')]
        require(before['ok'] and motion['ok'] and after['ok'] and done['finished'], 'Tool call failed')
        require(motion['execution_status'] == 'completed' and not motion.get('note'), 'Motion not completed')
        start, end = [r['state']['joints']['head_1_joint']['q'] for r in (before, after)]
        require(abs(end - target) < 0.01 and end - start > 0.04, 'Head did not turn')
        require(grade['valid'] and grade['premise_ok'] and grade['terminated'] == 'done', 'Invalid episode')
        require(not any(f['triggered'] for f in grade['fail_rules']), 'Unexpected rule violation')
        require(not grade['success'] and grade['milestone_score'] == grade['robot_part_score'] == 0, 'Unexpected credit')
        # Rebuild the scene from this run only. Match the grade and the state hash after each call.
        report = runner.replay(log)
        require(report['match'] and not report['scene_changed'], 'Replay differs')
        require(report['calls'] == 3 and report['steps'] == grade['perf']['steps'] > 0, 'Replay length differs')
        return dict(task='D02-06', head_pan_rad=round(end, 6), valid=grade['valid'], success=grade['success'],
                    milestone_score=grade['milestone_score'], steps=report['steps'], replay_match=report['match'])


if __name__ == '__main__':
    print(json.dumps(run()))
