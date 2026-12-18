"""Compare installed RM and official collision results without downloading scene assets."""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _scene(count):
    def body(i):
        # Two small shapes far apart on each body. Many broadphase intervals
        # overlap even though most actual contacts are between near neighbors.
        x, y, z = i % 10, (i // 10) % 10, i // 100
        return f"""
          <body pos="{.35*x} {.32*y} {.34*z}">
            <freejoint/>
            <geom pos=".12 .12 .12" size=".0007"/>
            <geom pos="-.12 -.12 -.12" type="box" size=".0007 .0006 .0008"/>
          </body>"""

    return f"""<mujoco>
      <size memory="128M"/>
      <option timestep=".001" integrator="implicitfast"/>
      <default><geom density="400000" margin=".00002" gap=".00003"/></default>
      <worldbody>{''.join(map(body, range(count)))}</worldbody>
    </mujoco>"""


def _exercise(engine):
    sys.path.insert(0, str(ROOT))
    from roboaide import acceleration
    acceleration.configure(engine)
    import mujoco as mj

    rng = np.random.default_rng(17377)
    for count in (511, 512, 1024):
        m = mj.MjModel.from_xml_string(_scene(count))
        d = mj.MjData(m)
        for threads in (0, 4):
            mj.mju_threadpool(d, threads)
            try:
                for case in range(12):
                    mj.mj_resetData(m, d)
                    m.opt.enableflags = int(mj.mjtEnableBit.mjENBL_SPECULATIVE) if case else 0
                    m.opt.disableflags = int(mj.mjtDisableBit.mjDSBL_MIDPHASE) if case == 2 else 0
                    velocities = d.qvel.reshape(-1, 6)
                    velocities[:] = rng.normal(0, .1, velocities.shape)
                    velocities[::3] = 0
                    poses = d.qpos.reshape(-1, 7)
                    if case in (3, 4):
                        # Occupy either side of the scratch boundary with real pairs.
                        keep = int(count * (.68 if case == 3 else .75))
                        poses[:keep, :3] *= .0125
                    else:
                        poses[1:18:2, :3] = poses[:18:2, :3] + [.0014 + (-1)**case * 1e-12, 0, 0]
                        velocities[:18:2, 0] = (.00001, .7, .35, 1.4)[case % 4]
                    m.geom_margin[::109] = (0., .00012, .00019)[case % 3]
                    m.geom_contype[::211] = m.geom_conaffinity[::211] = case % 2
                    mj.mj_step(m, d)
                    if any(w.number for w in d.warning):
                        raise RuntimeError(f'Physics warning at {count} bodies, {threads} threads, case {case}')
                    h = hashlib.sha256()
                    for values in (d.qpos, d.qvel, d.qacc, d.qfrc_constraint, d.efc_id, d.efc_force,
                                   d.contact.geom, d.contact.dist, d.contact.pos, d.contact.frame):
                        if not np.isfinite(values).all():
                            raise RuntimeError('Nonfinite state in collision comparison')
                        h.update(values.tobytes())
                    print(count, threads, case, d.ncon, h.hexdigest())
            finally:
                mj.mju_threadpool(d, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=('official', 'rm'), help='Print only the selected engine’s hashes')
    args = parser.parse_args()
    if args.engine:
        _exercise(args.engine)
        return

    def collect(engine):
        cmd = [sys.executable, str(Path(__file__).resolve()), '--engine', engine]
        env = dict(os.environ, MUJOCO_GL='disable')
        return subprocess.check_output(cmd, env=env, text=True).splitlines()

    reference, candidate = collect('official'), collect('rm')
    if len(reference) != 72 or len(candidate) != len(reference):
        raise RuntimeError('Incomplete collision comparison')
    for old, new in zip(reference, candidate, strict=True):
        if old != new:
            raise RuntimeError(f'Collision mismatch in {old.split()[:3]} (bodies, threads, case)')
    print(f'All {len(reference)} collision cases matched.')


if __name__ == '__main__':
    main()
