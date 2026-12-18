"""Verify D02-01's native unmodified opening and step its backend, without a policy or renderer."""

import hashlib
import json
import math
import sys
from pathlib import Path

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_tiago import MANIFEST, ROBOT, ROOT, check_inputs, require, state

from roboaide.harness import runner
from roboaide.harness.task import Task


def run():
    check_inputs()
    folder = ROOT / 'benchmark/s02/tasks/d02-01'
    rows = json.loads((ROOT / 'benchmark/requests.json').read_bytes())
    (row,) = [r for r in rows if r['id'] == 'D02-01']
    require(hashlib.sha256((folder / 'public.yaml').read_bytes()).hexdigest() == row['sha256'], 'Wrong task')
    task = Task(str(folder))
    options = runner.scene_options(task)
    require(task.scene == 's02' and task.init['service'] == 'D02-01', 'Wrong task definition')
    require(options['robot'] == row['robot'] == ROBOT and row['starts'] == 1, 'Wrong assignment')
    b, _ = runner.build_backend(task, runner.realize(task, 0), options)
    require(not b.info['standin_robot'] and not b.info['massing'] and b.info['robot_clear'] is not None, 'Bad opening')
    require(b.info['person'] == 'old_person' and b.info['state'] == 'old_person_table',
            'Missing resident')
    require(math.isclose(b.dt, 0.001) and math.isclose(b.t, 0.72), 'Unexpected time at start')
    require(b.info['settled'][1] == 0, 'Opening has stale saved poses')
    start = state(b)
    counts = []
    for _ in range(10):
        b.step()
        counts.append(b.data.ncon)
    end = state(b)
    require(math.isclose(end['time'] - start['time'], len(counts) * b.dt), 'Wrong time increment')
    require(min(counts) > 0, 'Missing room contacts')
    return dict(scope='D02-01 initialization only, no task outcome', mujoco=mujoco.__version__, manifest_sha256=MANIFEST,
                request_sha256=row['sha256'], scene=b.info,
                state_joints=len(end['joints']), grippers=sorted(end['grippers']), min_contacts=min(counts),
                max_contacts=max(counts), settle_s=round(start['time'], 6), steps=len(counts), final_s=round(b.t, 6),
                warnings=0, result='PASS')


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
