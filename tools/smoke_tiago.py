"""Run the native TIAGo Dual driver in the furnished S02 kitchen, with no resident or renderer."""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from roboaide import paths
from roboaide.harness import cli, fetch

MANIFEST = '480d418b894fe8d8082661111a60d9712bee3a020bfb0321bc6e2430a99e98f5'
ROBOT = 'tiago_dual'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_inputs():
    fetch.require_robot_sources([ROBOT])
    require(paths.check_pack(strict=True) == MANIFEST, 'Expected data82')
    problems = fetch.run(check_only=True, assets_only=True, say=lambda message: print(message, file=sys.stderr))
    if problems:
        raise RuntimeError(f'Pack verification failed: {problems[0]}')
    require(cli._mobile_structure(paths.ASSETS) is True, 'Scene compatibility check failed or unavailable')


def state(backend):
    ok, message = backend.robot.start('robot', {'op': 'state'})
    require(ok and not backend.robot.busy, message or 'State was not immediate')
    reply = backend.robot.result()
    require(reply['ok'], 'State failed')
    info = reply['state']
    require(info['robot'] == ROBOT and not info['fallen'] and not info['estop'], 'Invalid robot state')
    require(set(info['grippers']) == {'left', 'right'}, 'Missing gripper')
    require('pos' not in info['base'] and 'quat' not in info['base'], 'Unexpected world pose in robot state')
    return info


def run():
    check_inputs()
    from benchmark.s02 import adapter

    b = adapter.build(scene_state='empty', options={'robot': ROBOT})
    require(not b.info['standin_robot'] and b.info['person'] is None, 'Expected native robot and no resident')
    require(not b.info['massing'] and b.info['settled'][1] == 0 and b.info['robot_clear'] is not None, 'Bad opening')
    require(math.isclose(b.dt, 0.001), 'Expected 1 ms physics step')
    start = state(b)
    counts = []
    target = 0.06
    command = dict(op='joints', data=dict(group='head', positions=[target, -0.3], duration=0.30))
    ok, message = b.robot.start('robot', command)
    require(ok and b.robot.busy, message or 'Head motion not started')
    while b.robot.busy and len(counts) < 1000:
        b.step()
        require(np.isfinite(b.data.qpos).all() and np.isfinite(b.data.qvel).all(), 'Non-finite state')
        counts.append(b.data.ncon)
    require(not b.robot.busy, 'Motion did not settle in one simulated second')
    action = b.robot.result()
    require(action['ok'] and action['execution_status'] == 'completed' and not action.get('note'), 'Head motion failed')
    end = state(b)
    pan = end['joints']['head_1_joint']['q']
    original = start['joints']['head_1_joint']['q']
    require(abs(pan - target) < 0.01 and pan - original > 0.05, 'Encoder did not track commanded head pan')
    require(math.isclose(end['time'] - start['time'], len(counts) * b.dt), 'Wrong time increment')
    require(min(counts) > 0 and not any(w.number for w in b.data.warning), 'Missing contacts or solver warning')
    return dict(scope='TIAGo Dual in furnished S02, no resident or task', mujoco=mujoco.__version__,
                manifest_sha256=MANIFEST, scene=b.info, state_joints=len(end['joints']), grippers=sorted(end['grippers']),
                min_contacts=min(counts), max_contacts=max(counts), steps=len(counts), simulated_s=round(b.t, 6),
                initial_pan_rad=round(original, 6), target_pan_rad=target, measured_pan_rad=round(pan, 6),
                warnings=0, result='PASS')


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, allow_nan=False))
