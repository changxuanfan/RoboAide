"""Run a controlled development probe. No cameras, model inference or success claim."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from roboaide import paths
from roboaide.acceleration import configure
from roboaide.harness import runner


def fingerprint(b):
    import mujoco
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    m, d = b.model, b.data
    x = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, x, spec)
    if not np.isfinite(x).all() or b.unstable:
        raise RuntimeError("Invalid physical state")
    h = hashlib.sha256(x)
    for a in (d.tree_asleep, d.qacc, d.qfrc_constraint, d.contact.geom, d.contact.dist,
              d.contact.frame, d.contact.pos, d.efc_force, d.sensordata):
        h.update(a.tobytes())
    return h.hexdigest()


class Probe:
    def __init__(self, kitchen, audit):
        self.audit = audit
        self.ticks = []
        self.boundaries = []
        state = ('state', {})
        wait = ('wait', {'seconds': .2})

        def head(pan, tilt, seconds):
            return 'joints', dict(group='head', positions=[pan, tilt], duration=seconds)

        if kitchen:
            self.steps = 6700
            self.calls = [state, head(.9, -.12, .83), state, head(.22, -.03, .74),
                          ('base_velocity', dict(vx=.415, vy=0, wz=0, duration=1.95)), state,
                          ('base_velocity', dict(vx=0, vy=0, wz=.74, duration=1.86)),
                          ('wait', {'seconds': .5}), state, ('done', {})]
        else:
            self.steps = 1840
            self.calls = [state, head(.05, -.3, .2), state, head(0., -.3, .2), state] + [wait] * 7 + [state, ('done', {})]

    def run(self, client):
        ep = client.ep
        client.hello()
        ep.pause_clock(True)
        b = ep.b
        orig = b.step

        def checked():
            orig()
            self.ticks.append(fingerprint(b))

        if self.audit:
            b.step = checked
        try:
            for op, payload in self.calls:
                tool, args = (op, payload) if op in ('wait', 'done') else ('robot', dict(op=op, data=payload))
                ep.pause_clock(False)
                reply = client.call(tool, args)
                ep.pause_clock(True)
                if tool != 'done' and (not reply['result']['ok'] or reply.get('finished')):
                    raise RuntimeError(f'Unexpected response to {op}')
                self.boundaries.append(fingerprint(b))
        finally:
            if self.audit:
                b.step = orig
        if ep.s['steps'] != self.steps or ep.s['over'] != 'done':
            raise RuntimeError('Incomplete probe')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--engine', choices=('rm', 'official'))
    for flag in ('debug', 'kitchen', 'audit'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    runtime = configure(args.engine)
    args.out.mkdir(parents=True, exist_ok=False)
    folder = 's02/tasks/s02-02' if args.kitchen else 'home/tasks/h02-04'
    task = str(Path(paths.ROOT) / 'benchmark' / folder)
    probe = Probe(args.kitchen, args.audit)
    options = dict(threads=args.threads, images='mujoco')
    begin = time.monotonic()
    result, ep, path = runner.run_inproc(task, probe, episode=0, runs_root=str(args.out.resolve()), run_id='episode',
                                        scene_options=options, debug=args.debug)
    summary = dict(runtime=runtime, engine=runner._mujoco_version(), options=vars(args), steps=probe.steps, loop_s=ep.wall['loop'],
                   elapsed_s=time.monotonic()-begin, rtf=probe.steps*.001/ep.wall['loop'],
                   terminated=result['terminated'], boundaries=probe.boundaries,
                   motion=hashlib.sha256((Path(path) / 'motion.bin').read_bytes()).hexdigest())
    if args.audit:
        (args.out / 'ticks').write_text('\n'.join(probe.ticks))
    (args.out / 'timing.json').write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, default=str))


if __name__ == '__main__':
    main()
