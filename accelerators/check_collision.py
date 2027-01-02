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
          <body pos="{0.35 * x} {0.32 * y} {0.34 * z}">
            <freejoint/>
            <geom pos=".12 .12 .12" size=".0007"/>
            <geom pos="-.12 -.12 -.12" type="box" size=".0007 .0006 .0008"/>
          </body>"""

    return f"""<mujoco>
      <size memory="128M"/>
      <option timestep=".001" integrator="implicitfast"/>
      <default><geom density="400000" margin=".00002" gap=".00003"/></default>
      <worldbody>{"".join(map(body, range(count)))}</worldbody>
    </mujoco>"""


def _sleep_scene(count):
    """A driven carriage hits a sleeping block while another free body is teleported."""
    pads = "".join(
        f'<geom type="ellipsoid" size=".012 .004 .008" pos="0 {j * 0.01} 0" mass=".02"/>' for j in range(-3, 4)
    )
    boxes = "".join(f'<geom type="box" size=".01 .004 .009" pos="0 {j * 0.01} 0" mass=".02"/>' for j in range(-3, 4))
    bodies = "".join(
        f'<body sleep="init" pos="{0.2 * (i % 40)} {0.2 * (1 + i // 40)} 0">'
        '<freejoint/><geom size=".01" mass=".1"/></body>'
        for i in range(count)
    )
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
    for count in (320, 1152, 2112):
        m = mj.MjModel.from_xml_string(_sleep_scene(count))
        m.dof_dampingpoly[1::6, 1] = 0.001
        for threads in (0, 4):
            for swept in (False, True):
                flags = mj.mjtEnableBit
                m.opt.enableflags = int(flags.mjENBL_SLEEP) | (int(flags.mjENBL_SPECULATIVE) if swept else 0)
                d = mj.MjData(m)
                mj.mju_threadpool(d, threads)
                try:
                    if d.ntree_awake != 1:
                        raise RuntimeError("Expected only the carriage to be awake")
                    d.ctrl[0] = 0.18
                    h = hashlib.sha256()
                    contact = False
                    for step in range(64):
                        if step == 7:
                            d.qpos[-7] += 0.002
                        if count == 1152 and step in (18, 32, 46):
                            # Disperse activity across projection workers and
                            # cross the small-group and sparse-pass limits.
                            n = {18: 13, 32: 96, 46: 150}[step]
                            d.qpos[8::49][:n] += 0.0001
                        if count == 2112 and step in (16, 32, 48):
                            # Exercise the extended active-pair pass and the
                            # fallback above 240 bodies, below the 1/8 limit.
                            n = {16: 105, 32: 230, 48: 250}[step]
                            d.qpos[8::49][:n] += 0.0001
                        if step == 15:
                            # An edited sleeping row must veto the reduced
                            # mass product even without a pose change.
                            d.qacc_warmstart[-8] = 0.25
                        mj.mj_step(m, d)
                        if step == 7 and not d.tree_awake[-1]:
                            raise RuntimeError("Missed a sleeping pose edit")
                        contact |= bool(d.ncon)
                        for x in (
                            d.qpos,
                            d.qvel,
                            d.qacc,
                            d.tree_asleep,
                            d.sensordata,
                            d.cacc,
                            d.cfrc_int,
                            d.cfrc_ext,
                            d.contact.geom,
                            d.contact.pos,
                            d.contact.frame,
                            d.contact.dist,
                            d.efc_force,
                            d.qfrc_constraint,
                        ):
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
            d.ctrl[0] = 0.001
            for step in range(96):
                if step == 32:
                    if d.ntree_awake != 1 or d.tree_awake[trees].any():
                        raise RuntimeError("Expected a sleeping grid")
                    d.qfrc_applied[v] = 0.005
                if step == 52:
                    d.qfrc_applied[v] = 0.0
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
        x = 2 + i * 0.01
        pos = {"y": f"1 {x} 1", "z": f"1 1 {x}"}.get(layout, f"{x} {x} 1")
        joint = '<joint type="slide"/>' if i < count // 8 else ""
        sleep = ' sleep="init"' if i == count // 8 - 1 else ""
        bodies.append(f'<body pos="{pos}"{sleep}>{joint}<geom size=".001" mass=".1"/></body>')

    # In diagonal scenes the free flight ends 1 micrometre short. Rotating
    # both plates makes a world-frame approximation err in the other direction.
    # In Y/Z scenes a 1 nm gap disappears when SAP rounds the sweep axis to float.
    angle = -np.pi / 4 if layout == "rotated" else 0
    normal = np.array([-np.sin(angle), np.cos(angle), 0.0])
    if layout == "z":
        normal = np.array([0.0, 0.0, 1.0])
    gap = 1e-9 if layout in ("y", "z") else 1e-6
    velocity = normal + 0.5 * np.array([np.cos(angle), np.sin(angle), 0.0])
    center = " ".join(map(str, 1 - (0.0025 + gap) * normal))
    size = ".02 .02 .00075" if layout == "z" else ".02 .00075 .02"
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
        {"".join(bodies)}
      </worldbody>
    </mujoco>"""
    return xml, velocity


def _near_miss_cases(mj):
    for count in (256, 512, 1024):
        for layout in ("diagonal", "rotated", "y", "z"):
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
                            d.qfrc_applied[-1] = 0.001
                        mj.mj_step(m, d)
                        if d.ntree_awake != count // 8 + int(wake) or d.warning.number.any():
                            raise RuntimeError("Unexpected wake state or physics warning")
                        if d.ncon != (0 if layout == "rotated" else 4):
                            raise RuntimeError(
                                f"Unexpected {layout} contact count at {count} bodies, "
                                f"{threads} threads, wake={wake}, got {d.ncon}"
                            )
                        h = hashlib.sha256()
                        for x in (
                            d.qpos[:7],
                            d.qvel[:6],
                            d.qacc[:6],
                            d.contact.geom,
                            d.contact.pos,
                            d.contact.frame,
                            d.contact.dist,
                            d.efc_force,
                        ):
                            h.update(x.tobytes())
                        results.append((d.ncon, h.hexdigest()))
                    finally:
                        mj.mju_threadpool(d, 0)
                if results[0] != results[1]:
                    raise RuntimeError(f"Distant wake changed {layout} contact at {count} bodies, {threads} threads")
                print(count, threads, layout, *results[0])


def _tree_scene(pairs, hits, masked=False):
    """Two rows meet. Most other bodies have wide, empty bounds between their leaves."""

    def row(prefix):
        mask = 'contype="0" conaffinity="0"' if masked and prefix == "a" else ""
        return "".join(
            f'<geom {mask} name="{prefix}{i}" size=".002" pos="0 {i * 0.006} 0" mass=".001"/>' for i in range(hits)
        )

    # Keep projection parallel even in the smallest cases. Collision masks
    # on the extra mover shapes must still exclude them from contact.
    extras = '<geom size=".001" mass=".0001" contype="0" conaffinity="0"/>' * 256
    ends = "".join(f'<geom size=".001" pos="{0.2 * (-1) ** i} {i * 0.006} 0"/>' for i in range(8))
    wide = f"<body>{ends}</body>" * (pairs - 2)
    far = f'<body pos="5 0 0">{ends}</body>' * max(0, 512 - pairs - 2)
    return f"""<mujoco>
      <size memory="96M"/>
      <option integrator="discrete" timestep=".001" gravity="0 0 0">
        <flag speculative="enable"/>
      </option>
      <worldbody>
        <body name="mover" pos="-.00395 0 0"><freejoint/>{row("a")}{extras}</body>
        <body>{row("b")}</body>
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
    trees = ((95, 16), (96, 15), (96, 16), (97, 17), (1024, 16), (1025, 17))
    direct = ((144, 63), (144, 64), (144, 65))
    for pairs, hits in trees + direct:
        masked = (pairs, hits) in direct
        m = mj.MjModel.from_xml_string(_tree_scene(pairs, hits, masked))
        if masked:
            # Activate a body after compilation. It has no BVH, so every
            # geometry pair must be considered in the original row order.
            body = m.body("mover").id
            if m.body_bvhadr[body] >= 0:
                raise RuntimeError("Expected an unindexed body")
            start = m.body_geomadr[body]
            m.geom_contype[start : start + hits] = 1
            m.geom_conaffinity[start : start + hits] = 1
            m.body_contype[body] = m.body_conaffinity[body] = 1
        for threads in (0, 3, 4):
            d = mj.MjData(m)
            mj.mju_threadpool(d, threads)
            h = hashlib.sha256()
            try:
                for step in range(6):
                    if masked:
                        m.opt.enableflags = 0 if step < 3 else int(mj.mjtEnableBit.mjENBL_SPECULATIVE)
                    if step == 3:
                        # Swept collision must take priority over an empty static traversal.
                        d.qpos[0] = -0.006
                        d.qvel[0] = 3.0
                    mj.mj_step(m, d)
                    if (step == 0 and d.ncon != hits) or d.warning.number.any():
                        raise RuntimeError(f"Invalid contact row at {pairs} pairs, {hits} leaves")
                    for x in (
                        d.qpos,
                        d.qvel,
                        d.qacc,
                        d.contact.geom,
                        d.contact.pos,
                        d.contact.dist,
                        d.contact.frame,
                        d.efc_id,
                        d.efc_force,
                    ):
                        h.update(x.tobytes())
                print(pairs, threads, f"tree-{hits}", h.hexdigest())
            finally:
                mj.mju_threadpool(d, 0)


def _contact_island(mj):
    """Sliding free bodies exercise both common sparse elliptic cone ranks."""
    bodies = "".join(
        f'<body pos="{x * 0.0399} {y * 0.0399} {z * 0.0399}"><freejoint/><geom size=".02"/></body>'
        for z in range(4)
        for y in range(4)
        for x in range(4)
    )
    for dim in (4, 6):
        m = mj.MjModel.from_xml_string(f"""<mujoco>
          <option timestep=".001" jacobian="sparse" solver="Newton" cone="elliptic" gravity="0 0 0"/>
          <default><geom condim="{dim}" friction=".6 .004 .0005"/></default>
          <worldbody>{bodies}</worldbody>
        </mujoco>""")
        d = mj.MjData(m)
        d.qvel[:] = np.random.default_rng(5997).normal(0, 0.08, m.nv)
        digest = hashlib.sha256()
        peak = 0
        for _ in range(24):
            mj.mj_step(m, d)
            peak = max(peak, np.count_nonzero(d.efc_state == mj.mjtConstraintState.mjCNSTRSTATE_CONE))
            for values in (d.qpos, d.qvel, d.qacc, d.efc_force):
                if not np.isfinite(values).all():
                    raise RuntimeError("Nonfinite state in sparse contact island")
                digest.update(values.tobytes())
        if peak < 20 or d.warning.number.any():
            raise RuntimeError("Sparse contact island was unstable or had too few sliding constraints")
        print("elliptic", dim, peak, digest.hexdigest())


def _proxy_sweep_cases(mj):
    # At rest the start point is outside the wall's local box. At 90 m/s
    # a proxy crosses its front face during a 1 ms step. A static rejection
    # must never suppress the sweep.
    vertices = " ".join(f"{x} {y} {z}" for x in (-0.17, 0.17) for y in (-0.13, 0.13) for z in (-0.003, 0.003))
    for kind, dim in (("capsule", ".014 .032"), ("ellipsoid", ".009 .017 .037")):
        for wall in ("box", "mesh"):
            fixed = 'type="box" size=".17 .13 .003"' if wall == "box" else 'type="mesh" mesh="thin"'
            xml = f"""
            <mujoco>
              <option timestep=".001" integrator="discrete" cone="elliptic"><flag speculative="enable"/></option>
              <asset><mesh name="thin" vertex="{vertices}"/></asset>
              <worldbody>
                <body pos="0 0 .064"><freejoint/><geom type="{kind}" size="{dim}"/></body>
                <body><geom {fixed}/></body>
              </worldbody>
            </mujoco>"""
            m = mj.MjModel.from_xml_string(xml)
            for speed in (0.0, -90.0):
                d = mj.MjData(m)
                d.qvel[2] = speed
                mj.mj_step1(m, d)
                if bool(d.ncon) != bool(speed) or d.warning.number.any():
                    raise RuntimeError(f"Unexpected proxy sweep for {kind}, {wall}, {speed}")
                digest = hashlib.sha256()
                for field in ("geom", "dist", "pos", "frame", "efc_address"):
                    digest.update(getattr(d.contact, field).tobytes())
                print("sweep", kind, wall, speed, d.ncon, digest.hexdigest())


def _exercise(engine):
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    from robocare import acceleration

    acceleration.configure(engine)
    import mujoco as mj

    _sleep_cases(mj)
    _sleeping_flex(mj)
    _near_miss_cases(mj)
    _proxy_sweep_cases(mj)
    _tree_cases(mj)
    _contact_island(mj)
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
                    velocities[:] = rng.normal(0, 0.1, velocities.shape)
                    velocities[::3] = 0
                    poses = d.qpos.reshape(-1, 7)
                    if case in (3, 4):
                        # Occupy either side of the scratch boundary with real pairs.
                        keep = int(count * (0.68 if case == 3 else 0.75))
                        poses[:keep, :3] *= 0.0125
                    else:
                        poses[1:18:2, :3] = poses[:18:2, :3] + [0.0014 + (-1) ** case * 1e-12, 0, 0]
                        velocities[:18:2, 0] = (0.00001, 0.7, 0.35, 1.4)[case % 4]
                    m.geom_margin[::109] = (0.0, 0.00012, 0.00019)[case % 3]
                    m.geom_contype[::211] = m.geom_conaffinity[::211] = case % 2
                    mj.mj_step(m, d)
                    if any(w.number for w in d.warning):
                        raise RuntimeError(f"Physics warning at {count} bodies, {threads} threads, case {case}")
                    h = hashlib.sha256()
                    for values in (
                        d.qpos,
                        d.qvel,
                        d.qacc,
                        d.qfrc_constraint,
                        d.efc_id,
                        d.efc_force,
                        d.contact.geom,
                        d.contact.dist,
                        d.contact.pos,
                        d.contact.frame,
                    ):
                        if not np.isfinite(values).all():
                            raise RuntimeError("Nonfinite state in collision comparison")
                        h.update(values.tobytes())
                    print(count, threads, case, d.ncon, h.hexdigest())
            finally:
                mj.mju_threadpool(d, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("official", "rm"), help="Print only the selected engine’s hashes")
    args = parser.parse_args()
    if args.engine:
        _exercise(args.engine)
        return

    def collect(engine):
        cmd = [sys.executable, str(Path(__file__).resolve()), "--engine", engine]
        env = dict(os.environ, MUJOCO_GL="disable")
        return subprocess.check_output(cmd, env=env, text=True).splitlines()

    reference, candidate = collect("official"), collect("rm")
    if len(reference) != 147 or len(candidate) != len(reference):
        raise RuntimeError("Incomplete collision comparison")
    for old, new in zip(reference, candidate, strict=True):
        if old != new:
            raise RuntimeError(f"Collision mismatch in {old.split()[:3]} (bodies, threads, case)")
    print(f"All {len(reference)} collision cases matched.")


if __name__ == "__main__":
    main()
