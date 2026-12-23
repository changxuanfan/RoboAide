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


def _sleep_scene(count):
    """A driven carriage hits a sleeping block while another free body is teleported."""
    pads = ''.join(f'<geom type="ellipsoid" size=".012 .004 .008" pos="0 {j*.01} 0" mass=".02"/>'
                   for j in range(-3, 4))
    boxes = ''.join(f'<geom type="box" size=".01 .004 .009" pos="0 {j*.01} 0" mass=".02"/>'
                    for j in range(-3, 4))
    bodies = ''.join(f'<body sleep="init" pos="{.2*(i%40)} {.2*(1+i//40)} 0">'
                     '<freejoint/><geom size=".01" mass=".1"/></body>' for i in range(count))
    return f"""<mujoco>
      <size memory="128M"/>
      <option timestep=".001" integrator="discrete" jacobian="sparse" solver="Newton" gravity="0 0 0">
        <flag sleep="enable" midphase="disable"/>
      </option>
      <worldbody>
        <body><joint name="drive" type="slide" axis="1 0 0"/>{pads}<site name="tip"/></body>
        <body sleep="init" pos=".043 0 0"><freejoint/>{boxes}</body>
        {bodies}
      </worldbody>
      <actuator><position joint="drive" kp="35" kv="1"/></actuator>
      <sensor><accelerometer site="tip"/><force site="tip"/></sensor>
    </mujoco>"""


def _sleep_cases(mj):
    for count in (320, 1152):
        m = mj.MjModel.from_xml_string(_sleep_scene(count))
        m.dof_dampingpoly[1::6, 1] = .001
        for threads in (0, 4):
            for swept in (False, True):
                flags = mj.mjtEnableBit
                m.opt.enableflags = int(flags.mjENBL_SLEEP) | (int(flags.mjENBL_SPECULATIVE) if swept else 0)
                d = mj.MjData(m)
                mj.mju_threadpool(d, threads)
                try:
                    if d.ntree_awake != 1:
                        raise RuntimeError("Expected only the carriage to be awake")
                    d.ctrl[0] = .18
                    h = hashlib.sha256()
                    contact = False
                    for step in range(64):
                        if step == 7:
                            d.qpos[-7] += .002
                        if count == 1152 and step in (18, 32, 46):
                            # Disperse activity across projection workers and
                            # cross the small-group and sparse-pass limits.
                            n = {18: 13, 32: 96, 46: 150}[step]
                            d.qpos[8::49][:n] += .0001
                        if step == 15:
                            # An edited sleeping row must veto the reduced
                            # mass product even without a pose change.
                            d.qacc_warmstart[-8] = .25
                        mj.mj_step(m, d)
                        if step == 7 and not d.tree_awake[-1]:
                            raise RuntimeError("Missed a sleeping pose edit")
                        contact |= bool(d.ncon)
                        for x in (d.qpos, d.qvel, d.qacc, d.tree_asleep, d.sensordata,
                                  d.cacc, d.cfrc_int, d.cfrc_ext, d.contact.geom, d.contact.pos,
                                  d.contact.frame, d.contact.dist, d.efc_force, d.qfrc_constraint):
                            h.update(x.tobytes())
                    if not contact or any(w.number for w in d.warning) or not np.isfinite(d.qacc).all():
                        raise RuntimeError("Invalid sleeping contact trajectory")
                    print(count, threads, int(swept), h.hexdigest())
                finally:
                    mj.mju_threadpool(d, 0)


def _sleeping_flex(mj):
    """A stationary grid beside a driven joint, followed by a vertex pull."""
    grid = """<flexcomp name="cloth" type="grid" dim="2" count="4 4 1"
                        spacing=".03 .03 .03" pos="-1 0 0" radius=".002" mass=".08">
                <elasticity young="2000" poisson=".2" damping=".005" thickness=".002"/>
              </flexcomp>"""
    m = mj.MjModel.from_xml_string(_sleep_scene(320).replace("</worldbody>", grid + "</worldbody>"))
    trees = m.body_treeid[m.flex_vertbodyid]
    m.tree_sleep_policy[trees] = mj.mjtSleepPolicy.mjSLEEP_ALLOWED
    v = m.body_dofadr[m.flex_vertbodyid[0]]
    for threads in (0, 4):
        d = mj.MjData(m)
        mj.mju_threadpool(d, threads)
        h = hashlib.sha256()
        try:
            d.ctrl[0] = .001
            for step in range(96):
                if step == 32:
                    if d.ntree_awake != 1 or d.tree_awake[trees].any():
                        raise RuntimeError("Expected a sleeping grid")
                    d.qfrc_applied[v] = .005
                if step == 52:
                    d.qfrc_applied[v] = 0.
                mj.mj_step(m, d)
                if step == 32 and (not d.tree_awake[trees[0]] or not d.qvel[v]):
                    raise RuntimeError("A vertex pull failed to wake the flex")
                if d.warning.number.any() or not np.isfinite(d.qacc).all():
                    raise RuntimeError("Unstable grid")
                for x in (d.qpos, d.qvel, d.qacc, d.tree_asleep, d.flexvert_xpos, d.qfrc_constraint, d.sensordata):
                    h.update(x.tobytes())
            print(m.nbody, threads, "flex", h.hexdigest())
        finally:
            mj.mju_threadpool(d, 0)


def _near_miss_scene(count, layout):
    """A sliding plate and a fixed plate with one unrelated sleeping slider."""
    # Force a covariance frame along a diagonal or a particular world axis.
    # Only the last slider sleeps. Waking it crosses the 1/8 active threshold.
    bodies = []
    for i in range(count - 2):
        x = 2 + i * .01
        pos = {'y': f'1 {x} 1', 'z': f'1 1 {x}'}.get(layout, f'{x} {x} 1')
        joint = '<joint type="slide"/>' if i < count // 8 else ''
        sleep = ' sleep="init"' if i == count // 8 - 1 else ''
        bodies.append(f'<body pos="{pos}"{sleep}>{joint}<geom size=".001" mass=".1"/></body>')

    # In diagonal scenes the free flight ends 1 micrometre short. Rotating
    # both plates makes a world-frame approximation err in the other direction.
    # In Y/Z scenes a 1 nm gap disappears when SAP rounds the sweep axis to float.
    angle = -np.pi / 4 if layout == 'rotated' else 0
    normal = np.array([-np.sin(angle), np.cos(angle), 0.])
    if layout == 'z':
        normal = np.array([0., 0., 1.])
    gap = 1e-9 if layout in ('y', 'z') else 1e-6
    velocity = normal + .5 * np.array([np.cos(angle), np.sin(angle), 0.])
    center = ' '.join(map(str, 1 - (.0025 + gap) * normal))
    size = '.02 .02 .00075' if layout == 'z' else '.02 .00075 .02'
    box = f'<geom type="box" mass=".02" size="{size}" euler="0 0 {angle}"/>'
    xml = f"""<mujoco>
      <compiler angle="radian"/>
      <size memory="64M"/>
      <option timestep=".001" gravity="0 0 0" integrator="discrete" cone="elliptic">
        <flag sleep="enable" speculative="enable"/>
      </option>
      <worldbody>
        <body pos="{center}"><freejoint/>{box}</body>
        <body pos="1 1 1">{box}</body>
        {''.join(bodies)}
      </worldbody>
    </mujoco>"""
    return xml, velocity


def _near_miss_cases(mj):
    for count in (256, 512, 1024):
        for layout in ('diagonal', 'rotated', 'y', 'z'):
            xml, velocity = _near_miss_scene(count, layout)
            m = mj.MjModel.from_xml_string(xml)
            for threads in (0, 4):
                results = []
                for wake in (False, True):
                    d = mj.MjData(m)
                    mj.mju_threadpool(d, threads)
                    try:
                        d.qvel[:3] = velocity
                        if wake:
                            d.qfrc_applied[-1] = .001
                        mj.mj_step(m, d)
                        if d.ntree_awake != count // 8 + int(wake) or d.warning.number.any():
                            raise RuntimeError('Unexpected wake state or physics warning')
                        if d.ncon != (0 if layout == 'rotated' else 4):
                            raise RuntimeError(f'Unexpected {layout} contact count at {count} bodies, '
                                               f'{threads} threads, wake={wake}, got {d.ncon}')
                        h = hashlib.sha256()
                        for x in (d.qpos[:7], d.qvel[:6], d.qacc[:6], d.contact.geom,
                                  d.contact.pos, d.contact.frame, d.contact.dist, d.efc_force):
                            h.update(x.tobytes())
                        results.append((d.ncon, h.hexdigest()))
                    finally:
                        mj.mju_threadpool(d, 0)
                if results[0] != results[1]:
                    raise RuntimeError(f'Distant wake changed {layout} contact at {count} bodies, {threads} threads')
                print(count, threads, layout, *results[0])


def _tree_scene(pairs, hits):
    """Two rows meet. Most other bodies have wide, empty bounds between their leaves."""
    def row(prefix):
        return ''.join(f'<geom name="{prefix}{i}" size=".002" pos="0 {i*.006} 0" mass=".001"/>'
                       for i in range(hits))

    # Keep projection parallel even in the smallest cases. Collision masks
    # on the extra mover shapes must still exclude them from contact.
    extras = '<geom size=".001" mass=".0001" contype="0" conaffinity="0"/>' * 256
    ends = ''.join(f'<geom size=".001" pos="{.2*(-1)**i} {i*.006} 0"/>' for i in range(8))
    wide = f'<body>{ends}</body>' * (pairs - 2)
    far = f'<body pos="5 0 0">{ends}</body>' * max(0, 512 - pairs - 2)
    return f"""<mujoco>
      <size memory="96M"/>
      <option integrator="discrete" timestep=".001" gravity="0 0 0">
        <flag speculative="enable"/>
      </option>
      <worldbody>
        <body name="mover" pos="-.00395 0 0"><freejoint/>{row('a')}{extras}</body>
        <body>{row('b')}</body>
        <body name="excluded"><geom size=".002"/><geom size=".002" pos="0 .006 0"/></body>
        <body pos="0 2 0"><freejoint/><geom size=".003" mass=".01"/></body>
        {wide}{far}
      </worldbody>
      <contact>
        <pair geom1="a0" geom2="b0"/>
        <exclude body1="mover" body2="excluded"/>
      </contact>
    </mujoco>"""


def _tree_cases(mj):
    # Cross both the parallel traversal threshold and the per-pair hit limit.
    for pairs, hits in ((95, 16), (96, 15), (96, 16), (97, 17), (1024, 16), (1025, 17)):
        m = mj.MjModel.from_xml_string(_tree_scene(pairs, hits))
        for threads in (0, 3, 4):
            d = mj.MjData(m)
            mj.mju_threadpool(d, threads)
            h = hashlib.sha256()
            try:
                for step in range(6):
                    if step == 3:
                        # Swept collision must take priority over an empty static traversal.
                        d.qpos[0] = -.006
                        d.qvel[0] = 3.
                    mj.mj_step(m, d)
                    if (step == 0 and d.ncon != hits) or d.warning.number.any():
                        raise RuntimeError(f'Invalid contact row at {pairs} pairs, {hits} leaves')
                    for x in (d.qpos, d.qvel, d.qacc, d.contact.geom, d.contact.pos,
                              d.contact.dist, d.contact.frame, d.efc_id, d.efc_force):
                        h.update(x.tobytes())
                print(pairs, threads, f'tree-{hits}', h.hexdigest())
            finally:
                mj.mju_threadpool(d, 0)


def _exercise(engine):
    sys.path.insert(0, str(ROOT))
    from roboaide import acceleration
    acceleration.configure(engine)
    import mujoco as mj

    _sleep_cases(mj)
    _sleeping_flex(mj)
    _near_miss_cases(mj)
    _tree_cases(mj)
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
    if len(reference) != 124 or len(candidate) != len(reference):
        raise RuntimeError('Incomplete collision comparison')
    for old, new in zip(reference, candidate, strict=True):
        if old != new:
            raise RuntimeError(f'Collision mismatch in {old.split()[:3]} (bodies, threads, case)')
    print(f'All {len(reference)} collision cases matched.')


if __name__ == '__main__':
    main()
