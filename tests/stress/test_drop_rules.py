"""The drop-test rules (tests/stress/room.py RULES "new") and their calibration.

Unit (toy models, no room):
1. energy_limit = max(0.1 J, 25 % of m g 1.5 m); sunk_severity: <= 0.5 mm none, 0.5-1.0 minor, > 1.0 severe up to 1 m, minor from 1.5 m.
2. BodyEnergy (KE + gravitational PE per tree, start-of-step state; the island rule): a free fall gains nothing (|gain| < 1 mJ per step: gravity's
   work is counted); a box dropped 1 m onto the floor never gains more than its limit (a passive impact only loses energy); a kick
   (qvel +4 m/s up between two steps) is a gain above the limit; free trees are checked, an actuated tree is not. Island rule: a
   2 kg ball at 8 m/s into a 20 g ball - the light ball alone gains more than its per-body limit, the island does not; a
   kick on the light ball is an island finding with it as culprit. island_peak (the default): a soft-contact rebound is no
   finding (it is for the one-step island rule), a kick is.
3. rest_finding: a wobbling 4 mm disc (0.03 m/s, 15 rad/s) is not_settled, not sunk; a box resting 1.2 mm in the floor is sunk; a
   disc at 80 rad/s is a severe not_settled.
4. through / left_support / fell_through_gap: a chip sliding off a table's edge onto the floor is left_support; a chip at 40 m/s
   through a 1 mm board is through (crosses the board's material); a chip dropped over the opening between two boards of one support
   is fell_through_gap.
5. skip_reason: another dropped object, an item on the support, the shell, furniture above / at the support.
Calibration (--room R): 20 kinds, each dropped ALONE (clean drops: no energy finding, and every one at rest at the end: no
not_settled) (one support, where it fits) from 0.5, 1.0 and 1.5 m under the new rules: the
energy rule (the island rule) must give 0 findings (RULES.md). Other findings (sunk, through, numerical) are listed, with the skips and the objects not
at rest after 3 s.

    PYTHONPATH=. .venv/bin/python tests/stress/test_drop_rules.py [--room home] [--json out.json] [--crowd]
--crowd: full crowd rounds from a fixed base set, chosen by (object, support point, height): s01 spittoon over overbed_table_top and
s02 bowl over high_chair_chair: not through; s05 chip over desk_drawer_right: through (rounds 15, 24, 131 on
the build they were taken from).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import mujoco
import numpy as np

from roboaide.physics.model import PHYSICS
from tests.helpers import Check

DT = str(PHYSICS["timestep"])      # the toy models run at the project time step: the rules are calibrated for it
OPT = f'<option timestep="{DT}"/>'

TOY = """<mujoco>""" + OPT + """<worldbody><geom type="plane" size="5 5 .1"/>
<body name="box" pos="0 0 1.2"><freejoint/><geom type="box" size=".05 .05 .05" mass="0.5"/></body>
<body name="ball" pos="1 0 3"><freejoint/><geom type="sphere" size=".05" mass="1.0"/></body>
<body name="arm" pos="-1 0 .5"><joint name="hinge" type="hinge" axis="0 1 0"/><geom type="capsule" fromto="0 0 0 .3 0 0" size=".02" mass=".3"/></body>
</worldbody><actuator><motor joint="hinge" gear="1"/></actuator></mujoco>"""


def unit(C):
    from tests.stress import room as R
    both = crowd_rows(CROWD + CROWD_PRE24) + crowd_rows(CROWD_ROUNDS)     # both crowd-row formats load
    C.ok("crowd rows: pair format and round-number format both load", len(both) == len(CROWD) + len(CROWD_PRE24) + len(CROWD_ROUNDS)
         and all(r["round"] is None and r["support"] for r in both[:len(CROWD) + len(CROWD_PRE24)])
         and all(isinstance(r["round"], int) and r["support"] is None for r in both[len(CROWD) + len(CROWD_PRE24):]), both)
    try:
        crowd_rows([("s01", 1.0, "x")])
        C.ok("crowd rows: a row in neither format is refused", False)
    except ValueError:
        C.ok("crowd rows: a row in neither format is refused", True)
    C.ok("limit: 10 g -> 0.1 J floor", abs(R.energy_limit(0.01) - 0.1) < 1e-12)
    C.ok("limit: 1 kg -> 25 % of m g 1.5 m = 3.679 J", abs(R.energy_limit(1.0) - 0.25 * 9.81 * 1.5) < 1e-9, R.energy_limit(1.0))
    sev = [R.sunk_severity(x, h) for x, h in ((0.4, 0.5), (0.7, 0.5), (1.2, 1.0), (1.2, 1.5), (0.9, 1.5))]
    C.ok("sunk: 0.4 none, 0.7 minor, 1.2 at 1 m severe, 1.2 at 1.5 m minor, 0.9 at 1.5 m minor",
         sev == [None, "minor", "severe", "minor", "minor"], sev)

    m = mujoco.MjModel.from_xml_string(TOY)
    d = mujoco.MjData(m)
    E = R.BodyEnergy(m)
    tb, tball, tarm = (int(m.body_treeid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)]) for n in ("box", "ball", "arm"))
    C.ok("checked trees: box and ball (free), not the actuated arm", E.check[tb] and E.check[tball] and not E.check[tarm])
    C.ok("tree masses and limits", abs(E.mass[tball] - 1.0) < 1e-9 and abs(E.limit[tb] - R.energy_limit(0.5)) < 1e-9)
    mujoco.mj_forward(m, d)
    prev, fall_gain, impact_gain = None, 0.0, -1e9
    for k in range(800):                    # box: 1.15 m free fall (0.48 s), impact, rest; ball: free fall all the way (3 m)
        qv = d.qvel.copy()
        mujoco.mj_step(m, d)
        e = E(d, qv)
        if prev is not None:
            g = e - prev
            if k < 230:
                fall_gain = max(fall_gain, abs(g[tb]), abs(g[tball]))
            impact_gain = max(impact_gain, g[tb])
        prev = e
    C.ok("free fall: |d(KE+PE)| per step < 1 mJ (gravity's work counted)", fall_gain < 1e-3, f"{fall_gain:.2e} J")
    C.ok("passive impact from 1.15 m: largest one-step gain below the box's limit", impact_gain < E.limit[tb],
         f"{impact_gain:.4f} J vs {E.limit[tb]:.3f} J")
    qv = d.qvel.copy()
    mujoco.mj_step(m, d)
    e0 = E(d, qv)
    d.qvel[m.jnt_dofadr[m.body_jntadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "box")]] + 2] += 4.0     # a kick: +4 m/s up
    qv = d.qvel.copy()
    mujoco.mj_step(m, d)
    g = E(d, qv) - e0
    C.ok("a kick (+4 m/s) is a gain above the limit", g[tb] > E.limit[tb], f"{g[tb]:.3f} J vs {E.limit[tb]:.3f} J")

    # island rule: a heavy ball (2 kg) sliding at 8 m/s into a light ball (20 g; stiff contacts, solref 0.004) resting on the floor: the light
    # ball's own KE + PE jumps above its per-body limit (the energy a struck body legitimately receives), the island does not rise
    m2 = mujoco.MjModel.from_xml_string("""<mujoco>""" + OPT + """<worldbody><geom type="plane" size="5 5 .1"/>
<body name="light" pos="0 0 .05"><freejoint/><geom type="sphere" size=".05" mass="0.02" solref=".004 1"/></body>
<body name="heavy" pos="-.3 0 .05"><freejoint/><geom type="sphere" size=".05" mass="2" solref=".004 1"/></body></worldbody></mujoco>""")
    d2 = mujoco.MjData(m2)
    d2.qvel[m2.jnt_dofadr[m2.body_jntadr[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "heavy")]]] = 8.0
    mujoco.mj_forward(m2, d2)
    E2 = R.BodyEnergy(m2)
    tl = int(m2.body_treeid[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "light")])
    body_max, island_bad, prev, kprev, pedges = -1e9, [], None, None, np.zeros((0, 2), int)
    for k in range(600):
        qv = d2.qvel.copy()
        mujoco.mj_step(m2, d2)
        ke, pe = E2.parts(d2, qv)
        ed = E2.edges(d2)
        if prev is not None:
            g = ke + pe - prev
            body_max = max(body_max, g[tl])
            island_bad += E2.island_gains(g, kprev, np.concatenate((pedges, ed)))
        prev, kprev, pedges = ke + pe, ke, ed
    C.ok("struck light ball: its own gain exceeds the per-body limit (what the per-body rule flagged)", body_max > E2.limit[tl],
         f"{body_max:.3f} J vs {E2.limit[tl]:.3f} J")
    C.ok("struck light ball: the island rule finds nothing", not island_bad, [(E2.names[c], round(g_, 3), round(l_, 3)) for c, g_, l_, _, _ in island_bad][:3])
    qv = d2.qvel.copy(); mujoco.mj_step(m2, d2); ke, pe = E2.parts(d2, qv); e0, k0, ed0 = ke + pe, ke, E2.edges(d2)
    d2.qvel[m2.jnt_dofadr[m2.body_jntadr[mujoco.mj_name2id(m2, mujoco.mjtObj.mjOBJ_BODY, "light")]] + 2] += 4.0
    qv = d2.qvel.copy(); mujoco.mj_step(m2, d2); ke, pe = E2.parts(d2, qv)
    bad = E2.island_gains(ke + pe - e0, k0, np.concatenate((ed0, E2.edges(d2))))
    C.ok("a kick (+4 m/s up on the light ball) is an island gain above its limit, culprit the ball", bool(bad) and E2.names[bad[0][0]] == "light",
         [(E2.names[c], round(g_, 3), round(l_, 3)) for c, g_, l_, _, _ in bad])
    # island_peak (default): a ball dropped 1 m onto a soft floor (solref 0.02 0.3) rebounds; the contact gives back stored energy,
    # which the one-step island rule reads as a gain, island_peak (rise over the last 0.1 s peak) does not; a kick still counts
    m3 = mujoco.MjModel.from_xml_string("""<mujoco>""" + OPT + """<worldbody><geom type="plane" size="5 5 .1" solref=".02 .3"/>
<body name="b" pos="0 0 1.05"><freejoint/><geom type="sphere" size=".05" mass="0.3" solref=".02 .3"/></body></worldbody></mujoco>""")
    d3 = mujoco.MjData(m3)
    mujoco.mj_forward(m3, d3)
    E3 = R.BodyEnergy(m3)
    import collections as _c
    win = int(round(R.ISLAND_WINDOW_S / m3.opt.timestep))
    he, hk = _c.deque(maxlen=win), _c.deque(maxlen=win)
    lit, peak, prev, kprev, pe_ = [], [], None, None, np.zeros((0, 2), int)
    for k in range(700):
        qv = d3.qvel.copy()
        mujoco.mj_step(m3, d3)
        ke, pe = E3.parts(d3, qv)
        e, ed = ke + pe, E3.edges(d3)
        if prev is not None:
            g = e - prev
            both = np.concatenate((pe_, ed))
            lit += E3.island_gains(g, kprev, both)
            peak += E3.island_peaks(g, kprev, both, e, he, hk)
            he.append(prev); hk.append(kprev)
        prev, kprev, pe_ = e, ke, ed
    C.ok("soft rebound: the one-step island rule reads the returned contact energy as a gain", bool(lit), [round(x[1], 3) for x in lit][:3])
    C.ok("soft rebound: island_peak finds nothing", not peak, [round(x[1], 3) for x in peak][:3])
    d3.qvel[2] += 4.0
    qv = d3.qvel.copy(); mujoco.mj_step(m3, d3); ke, pe = E3.parts(d3, qv)
    hit = E3.island_peaks(ke + pe - prev, kprev, np.concatenate((pe_, E3.edges(d3))), ke + pe, he, hk)
    C.ok("a kick (+4 m/s up) on the resting ball: island_peak finding", bool(hit), [round(x[1], 3) for x in hit])
    # at rest needs a slow rotation too: a 4 mm disc (cylinder r 20 mm) tilted 5.9 deg on its rim, 1.4 mm into
    # the floor, spinning 15 rad/s at 0.03 m/s is not_settled (not sunk); a box resting 1.2 mm in the floor is sunk (severe up to 1 m)
    m4 = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><geom name="floor" type="plane" size="2 2 .1"/>
<body name="chip"><freejoint/><geom type="cylinder" size=".02 .002" mass=".003"/></body>
<body name="box" pos=".5 0 0"><freejoint/><geom type="box" size=".05 .05 .02" mass=".2"/></body></worldbody></mujoco>""")
    d4 = mujoco.MjData(m4)
    tilt = np.radians(5.9)
    low_rim = -0.02 * np.sin(tilt) - 0.002 * np.cos(tilt)          # lowest point of the tilted disc relative to its centre
    d4.qpos[0:3] = [0, 0, -low_rim - 0.0014]
    d4.qpos[3:7] = [np.cos(tilt / 2), np.sin(tilt / 2), 0, 0]
    d4.qvel[0], d4.qvel[5] = 0.03, 15.0
    d4.qpos[7:10] = [0.5, 0, 0.02 - 0.0012]
    d4.qpos[10:14] = [1, 0, 0, 0]
    mujoco.mj_forward(m4, d4)
    gchip = [g for g in range(m4.ngeom) if m4.body(m4.geom_bodyid[g]).name == "chip"]
    gbox = [g for g in range(m4.ngeom) if m4.body(m4.geom_bodyid[g]).name == "box"]
    fc = R.rest_finding(m4, d4, "chip", "floor", gchip, 0.5, 0.03, 15.0)
    C.ok("wobbling disc (0.03 m/s, 15 rad/s, 1.4 mm in): not_settled, minor, not sunk",
         fc is not None and fc["kind"] == "not_settled" and fc["severity"] == "minor" and 1.0 < fc["depth_mm"] < 2.0, fc)
    fb = R.rest_finding(m4, d4, "box", "floor", gbox, 0.5, 0.0, 0.0)
    C.ok("resting box 1.2 mm in the floor: sunk, severe at 0.5 m", fb is not None and fb["kind"] == "sunk" and fb["severity"] == "severe"
         and abs(fb["depth_mm"] - 1.2) < 0.05, fb)
    ff = R.rest_finding(m4, d4, "chip", "floor", gchip, 0.5, 0.03, 80.0)
    C.ok("a disc still spinning at 80 rad/s 3 s after landing: not_settled, severe", ff is not None and ff["kind"] == "not_settled" and ff["severity"] == "severe", ff)
    C.ok("at rest = linear < 0.05 m/s and angular < 0.5 rad/s (a 0.03 m/s, 0.4 rad/s box is judged as at rest)",
         (R.rest_finding(m4, d4, "box", "floor", gbox, 0.5, 0.03, 0.4) or {}).get("kind") == "sunk")
    # through vs left_support: a 4 mm chip sliding off a table's edge onto the floor is left_support; a chip
    # driven at 40 m/s into a 1 mm board passes through it (ends under the board's footprint) and is through
    def run_tracker(xml, setup, seconds):
        mm = mujoco.MjModel.from_xml_string(xml)
        dd = mujoco.MjData(mm)
        setup(mm, dd)
        mujoco.mj_forward(mm, dd)
        chip = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "chip")
        sup = mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, "support")
        gs = [g for g in range(mm.ngeom) if mm.geom_bodyid[g] == chip]
        ztop = float(max(dd.geom_xpos[g][2] + mm.geom_size[g][2] for g in range(mm.ngeom) if mm.geom_bodyid[g] == sup))
        tr = R.ThroughTracker(mm, dd, [(gs, sup, ztop)])
        for _ in range(int(round(seconds / mm.opt.timestep))):
            mujoco.mj_step(mm, dd)
            tr.update(dd, np.array([chip]))
        return tr.verdict(0, dd.xipos[chip, :2]), float(dd.xipos[chip, 2]), ztop
    table = """<mujoco>""" + OPT + """<worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="support" pos="0 0 .4"><geom type="box" size=".3 .3 .02"/></body>
<body name="chip" pos=".27 0 .4225"><freejoint/><geom type="cylinder" size=".02 .002" mass=".003"/></body></worldbody></mujoco>"""
    def slide(mm, dd):
        dd.qvel[0] = 1.2                                # sliding towards the edge (x = 0.3)
    (v1, why1), zc, zt = run_tracker(table, slide, 3.0)
    C.ok("chip leaving over the table's edge onto the floor: left_support (not through)", v1 == "left_support" and zc < zt, (v1, why1, round(zc, 3)))
    board = """<mujoco>""" + OPT + """<worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="support" pos="0 0 .4"><geom type="box" size=".3 .3 .001"/></body>
<body name="chip" pos="0 0 .45"><freejoint/><geom type="cylinder" size=".02 .002" mass=".003"/></body></worldbody></mujoco>"""
    def shoot(mm, dd):
        dd.qvel[2] = -40.0                              # 40 m/s down: more than the board's thickness per step
    (v2, why2), zc2, zt2 = run_tracker(board, shoot, 1.2)
    C.ok("chip tunnelling through a 1 mm board: through", v2 == "through" and zc2 < zt2, (v2, why2, round(zc2, 3)))
    gap = """<mujoco>""" + OPT + """<worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="support" pos="0 0 .4"><geom type="box" size=".15 .3 .02" pos="-.2 0 0"/><geom type="box" size=".15 .3 .02" pos=".2 0 0"/></body>
<body name="chip" pos="0 0 .6"><freejoint/><geom type="cylinder" size=".02 .002" mass=".003"/></body></worldbody></mujoco>"""
    (v3, why3), zc3, zt3 = run_tracker(gap, lambda mm, dd: None, 1.6)
    round_top = """<mujoco>""" + OPT + """<worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="support" pos="0 0 .4"><geom type="cylinder" size=".3 .02"/></body>
<body name="chip" pos=".19 .19 .4225"><freejoint/><geom type="cylinder" size=".02 .002" mass=".003"/></body></worldbody></mujoco>"""
    def diag(mm, dd):
        dd.qvel[0], dd.qvel[1] = 0.6, 0.6                 # off the round edge towards the corner of the top's box
    (v4, why4), zc4, zt4 = run_tracker(round_top, diag, 3.0)
    C.ok("chip sliding off a round table's rim through the corner of its box: not through (the path never meets the top itself)",
         v4 != "through" and zc4 < zt4, (v4, why4, round(zc4, 3)))
    C.ok("chip dropped over the 10 cm opening between two boards of one support: fell_through_gap (not through)",
         v3 == "fell_through_gap" and zc3 < zt3, (v3, why3, round(zc3, 3)))
    # bottom-exit rule: a crossing counts only if the centre leaves the board through its BOTTOM face inside
    # its footprint. The bingo chip on synthetic boards under the home's physics (light_board_drop below)
    # (at 1 ms the 30 deg drop no longer crosses 12 mm, so the crossing fixture is the 15 deg drop, which crosses at 1 ms and 2 ms)
    v5, z5, _ = light_board_drop(12, 1.0, 15)
    C.ok("[calibration fixture] bingo chip 15 deg edge-first from 1.0 m onto a 12 mm board: through (out of its bottom face)",
         v5[0] == "through" and z5 < -0.012, (v5, round(z5 * 1000, 1)))
    v6, z6, dip6 = light_board_drop(18, 1.0, 30)
    C.ok("the 30 deg drop onto an 18 mm board: dips below the top face, stays on the board, not through",
         v6[0] != "through" and z6 > -0.001 and dip6, (v6, round(z6 * 1000, 1), dip6))
    v7, z7, dip7 = light_board_drop(18, 1.0, 10, x0=0.235, vx=0.03)
    C.ok("chip dipping into an 18 mm board 15 mm from its edge, then out over the edge to the floor: dip_then_off_edge (not through)",
         v7[0] == "dip_then_off_edge" and z7 < -0.4 and dip7, (v7, round(z7 * 1000, 1)))
    # material rule (for example the s02 ladle over trolley prim18): a bottom exit counts only with material in the board (>= 1 mm,
    # mj_geomDistance) or a material tunnel (all above, then all below, on consecutive steps). Paths are prescribed (qpos), 16 mm plate
    hook = '<geom type="box" size=".01 .01 .03" pos=".05 0 0" mass=".1"/><inertial pos="0 0 0" mass=".13" diaginertia="1e-4 1e-4 1e-4"/>'
    v8 = kinematic_cross(hook, x0=0.29, dz=-0.001)
    C.ok("concave object (centre 2 cm inside the plate's edge, its only hull 4 cm outside) lowered 1 mm/step: centre-only crossing, "
         "not through", v8[0][0] == "dip_then_off_edge" and "centre-only" in v8[0][1] and not v8[1], v8)
    block = '<geom type="box" size=".01 .01 .01" mass=".13"/>'
    v9 = kinematic_cross(block, x0=0.0, dz=-0.001)
    C.ok("[negative control] slow press-through: a 2 cm block lowered 1 mm/step through the 16 mm plate: through (press)",
         v9[0][0] == "through" and v9[1] and v9[1].get("material") == "press" and v9[1]["material_min_mm"] <= -1.0, v9)
    v10 = kinematic_cross(block, x0=0.0, dz=-0.1)
    C.ok("[negative control] one-step tunnel: the block 100 mm per step (all above, then all below the plate): through (tunnel)",
         v10[0][0] == "through" and v10[1] and v10[1].get("material") == "tunnel", v10)
    v11 = kinematic_cross(hook, x0=0.29, dz=-0.1)
    C.ok("concave object jumping 100 mm per step round the plate's edge (its hull never above the plate): not through",
         v11[0][0] != "through", v11)
    (v12, _), _, _ = run_tracker(board, shoot, 1.2)
    C.ok("[negative control] chip at 40 m/s through a 1 mm board under the material rule: still through", v12 == "through", v12)
    # joint springs count as potential energy (example: the S02 kitchen scale's stage spring, loaded by its steel bowl, released on
    # waking, read as an island gain): a body on a sprung slide released 2 cm from its spring reference rises in KE + gravity PE,
    # but its mechanical energy with the spring does not -> no island_peak finding
    m5 = mujoco.MjModel.from_xml_string("""<mujoco>""" + OPT + """<worldbody>
<body name="stage" pos="0 0 .5"><joint name="s" type="slide" axis="0 0 1" stiffness="2000" springref="0" damping="0"/>
<geom type="box" size=".05 .05 .01" mass=".5" contype="0" conaffinity="0"/></body></worldbody></mujoco>""")
    d5 = mujoco.MjData(m5)
    d5.qpos[0] = -0.02
    mujoco.mj_forward(m5, d5)
    E5 = R.BodyEnergy(m5)
    import collections as _c2
    win5 = int(round(R.ISLAND_WINDOW_S / m5.opt.timestep))
    he5, hk5 = _c2.deque(maxlen=win5), _c2.deque(maxlen=win5)
    hits5, grav_rise, prev, kprev = [], 0.0, None, None
    for k in range(100):
        qv, qp = d5.qvel.copy(), d5.qpos.copy()
        mujoco.mj_step(m5, d5)
        ke, pe = E5.parts(d5, qv, qp)
        e = ke + pe
        grav = ke[0] + 0.5 * 9.81 * d5.xipos[1, 2]
        if prev is not None:
            hits5 += E5.island_peaks(e - prev, kprev, np.zeros((0, 2), int), e, he5, hk5)
            he5.append(prev); hk5.append(kprev)
        else:
            g0 = grav
        grav_rise = max(grav_rise, grav - g0)
        prev, kprev = e, ke
    C.ok("a sprung stage released 2 cm from its reference: KE + gravity PE rises, no island_peak finding (spring energy counted)",
         grav_rise > 0.1 and not hits5, (round(grav_rise, 3), [round(x[1], 3) for x in hits5]))
    reasons = [R.skip_reason(None, 5, {5}, set(), 0.0, 0.0), R.skip_reason(None, 7, set(), {7}, 0.0, 0.0),
               R.skip_reason(None, 0, set(), set(), 0.0, 0.0), R.skip_reason(None, 9, set(), set(), 0.9, 0.8),
               R.skip_reason(None, 9, set(), set(), 0.801, 0.8)]
    C.ok("skip reasons", reasons == ["overlaps the object dropped at a neighbouring support", "overlaps an item already on the support",
                                     "inside the shell (wall, floor, ceiling)", "furniture above (shelf, lid, frame)",
                                     "furniture at the support (edge, side, tilt)"], reasons)


def calibrate(C, room_name, kinds=20, out=None):
    from tests.stress import room as R
    R.ROOM, R.STATE, R.RULES = room_name, None, "new"
    room = R.Room()
    n, ns = len(room.objects), len(room.supports)
    picks = sorted({int(round(k * (n - 1) / max(1, kinds - 1))) for k in range(kinds)})
    rows, keep, ends = [], room.supports, []
    for j, idx in enumerate(picks):
        kind = room.objects[idx][0]
        got = None
        for t in range(40):                                       # a support where it fits (not released inside something)
            sup = keep[(j * 97 + t * 13) % ns]
            room.supports = [sup]
            res = []
            for h in (0.5, 1.0, 1.5):
                k, f = room.round(idx, h)
                dadr = room.objects[idx][3]
                ends.append((kind, h, float(np.linalg.norm(room.d.qvel[dadr + 3:dadr + 6])), float(np.abs(room.d.qvel[dadr:dadr + 3]).max())))
                res.append((h, k, f))
            room.supports = keep
            if all(k == 1 for _, k, _ in res):
                got = (sup, res)
                break
        if got is None:
            rows.append(dict(kind=kind, fitted=False))
            continue
        sup, res = got
        fs = [dict(f, height=h) for h, _, f_ in res for f in f_]
        rows.append(dict(kind=kind, support=sup[0], fitted=True, energy=[f for f in fs if f["kind"] == "energy"],
                         other=[{k: v for k, v in f.items() if k != "objects"} for f in fs if f["kind"] != "energy"]))
    fitted = [r for r in rows if r["fitted"]]
    energy = [f for r in fitted for f in r["energy"]]
    C.ok(f"{room_name}: {len(fitted)} of {len(picks)} kinds placed alone at 3 heights", len(fitted) >= min(20, len(picks)) - 2,
         [r["kind"] for r in rows if not r["fitted"]])
    C.ok(f"{room_name}: energy rule on clean single-object drops: 0 findings", not energy,
         [(f["body"], f["value"], f["limit_J"], f["height"]) for f in energy][:6])
    ns = [f for r in fitted for f in r["other"] if f["kind"] == "not_settled"]
    C.ok(f"{room_name}: clean single drops all at rest at the end (no not_settled)", not ns,
         [(f["object"], f["lin_mps"], f["ang_rads"], f["depth_mm"]) for f in ns][:6])
    last = [e for e in ends]
    if last:
        wmax = max(last, key=lambda e: e[2])
        print(f"   end speeds of the clean drops ({len(last)} drops incl. fitting attempts): largest angular {wmax[2]:.4f} rad/s "
              f"({wmax[0]} at {wmax[1]} m), largest linear qvel {max(e[3] for e in last):.4f} m/s; tolerance {R.REST_ANG} rad/s")
    other = [(r["kind"], f["kind"], f.get("value"), f.get("unit"), f.get("height"), f.get("severity")) for r in fitted for f in r["other"]]
    print(f"   other findings on single drops (listed, not part of the calibration rule): {len(other)}")
    for o in other:
        print("     ", o)
    print(f"   skips while looking for a fitting support: {sum(room.skips.values())} "
          f"({dict(__import__('collections').Counter(w for (_, _, w), c in room.skips.items() for _ in range(c)))}); "
          f"not at rest after 3 s: {room.unsettled}")
    if out:
        json.dump(dict(room=room_name, kinds=rows, skips=[[s, h, w, c] for (s, h, w), c in room.skips.items()], unsettled=room.unsettled),
                  open(out, "w"), indent=1, default=str)


def kinematic_cross(obj_geoms, x0, dz, start=0.25, steps=None):
    """A body with obj_geoms (body frame; its centre at the body origin unless the geoms say otherwise) moved straight down by dz per
    step from `start` above a 16 mm plate's top (plate 0.6 x 0.6 m, top at z 0.5) at x0, the ThroughTracker run on that prescribed
    path (qpos set, mj_forward, no dynamics). -> ((verdict, why), trace)."""
    from tests.stress import room as R
    xml = f"""<mujoco><option timestep="{DT}" gravity="0 0 0"/><worldbody>
<body name="support" pos="0 0 .492"><geom name="plate" type="box" size=".3 .3 .008"/></body>
<body name="obj" pos="{x0} 0 {0.5 + start}"><freejoint/>{obj_geoms}</body></worldbody></mujoco>"""
    mm = mujoco.MjModel.from_xml_string(xml)
    dd = mujoco.MjData(mm)
    mujoco.mj_forward(mm, dd)
    ob, sup = (mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("obj", "support"))
    tr = R.ThroughTracker(mm, dd, [([g for g in range(mm.ngeom) if mm.geom_bodyid[g] == ob], sup, 0.5)])
    n = steps or int(round((start + 0.12) / abs(dz))) + 1
    for _ in range(n):
        dd.qpos[2] += dz
        mujoco.mj_forward(mm, dd)
        tr.update(dd, np.array([ob]))
    return tr.verdict(0, dd.xipos[ob, :2], dd, dd.xipos[ob]), tr.trace[0]


# the bingo chip (bingo_marker_chip: cylinder r 9.5 mm, 4 mm, 2.1 g; light contact, inertia floor) dropped on a wooden board 0.5 x 0.5 m
# whose top is at z 0.5, under the home's physics header (roboaide.physics.model.head)
def light_board_drop(t_mm, height, tilt_deg, x0=0.0, vx=0.0):
    """(verdict, why), the chip's final centre height over the board top (m), whether the centre dipped below the top face."""
    from roboaide.physics import materials, model
    from tests.stress import room as R
    lc, m_, r_, hh = materials.LIGHT_CONTACT, 0.0021, 0.0095, 0.002
    i_ = [max(m_ * (3 * r_ ** 2 + 4 * hh ** 2) / 12, m_ * materials.LIGHT_RG ** 2)] * 2 + [max(m_ * r_ ** 2 / 2, m_ * materials.LIGHT_RG ** 2)]
    xml = model.head() + f"""<worldbody><geom name="floor" type="plane" size="3 3 .1"/>
<body name="support" pos="0 0 .5"><geom name="board" type="box" size=".25 .25 {t_mm / 2000:.5f}" pos="0 0 {-t_mm / 2000:.5f}"/></body>
<body name="chip" pos="{x0} 0 {0.5 + height:.4f}" euler="{tilt_deg} {tilt_deg / 2:.3f} 0"><freejoint/>
<inertial pos="0 0 0" mass="{m_}" diaginertia="{i_[0]:.4e} {i_[1]:.4e} {i_[2]:.4e}"/>
<geom type="cylinder" size="{r_} {hh}" solref="{lc['solref']}" solimp="{lc['solimp']}"/></body></worldbody></mujoco>"""
    mm = mujoco.MjModel.from_xml_string(xml)
    dd = mujoco.MjData(mm)
    dd.qvel[0] = vx
    mujoco.mj_forward(mm, dd)
    chip, sup = (mujoco.mj_name2id(mm, mujoco.mjtObj.mjOBJ_BODY, n) for n in ("chip", "support"))
    tr = R.ThroughTracker(mm, dd, [([g for g in range(mm.ngeom) if mm.geom_bodyid[g] == chip], sup, 0.5)])
    for _ in range(int((np.sqrt(2 * height / 9.81) + 0.6) / mm.opt.timestep)):
        mujoco.mj_step(mm, dd)
        tr.update(dd, np.array([chip]))
    return tr.verdict(0, dd.xipos[chip, :2], dd, dd.xipos[chip]), float(dd.xipos[chip, 2]) - 0.5, tr.dipped[0] is not None


# Each case is (room, support, point, height, object): the round is derived from the pair (round r drops object (i + r) % n over support
# point i), never stored as a round number. Round numbers are index-fragile: anything that adds geometry to a room build (for example the
# collision-only exterior ground widened S05's support grid and reordered its support list) re-pairs round r with another object
# and support. point = which of the support's points (0 = the one nearest its centre, 1 = the far one; Room.find_supports).
# The rounds these rows had on the build they were taken from: s01 r15, s02 r24, s05 r131.
CROWD = (("s01", "overbed_table_top", 0, 1.0, "spittoon", False, "once read as through -630 mm (grazing contact while passing below)"),
         ("s02", "high_chair_chair", 1, 1.0, "bowl_nv_e01", False, "once read as through -613 mm (the high chair's seat opening)"),
         )
# the old real-crossing row: valid only on an asset pack whose desk drawer bottoms are still 12 mm (current packs have >= 18 mm
# drawer bottoms). With those, the crowd gate's real-crossing calibration is the synthetic
# 12 mm board (light_board_drop, run first by crowd()); --crowd-pre24 still runs this row on an older pack.
CROWD_PRE24 = (("s05", "desk_drawer_right", 0, 1.0, "bingo_marker_chip", True, "a real crossing: the chip through desk_drawer_right's 12 mm bottom"),)
# The same rows in the round-number format (room, round, height, object, want, why): kept loadable
# (crowd_rows) for old packs and old reports; a round number is only valid on the build it was taken from.
CROWD_ROUNDS = (("s01", 15, 1.0, "spittoon", False, "once read as through -630 mm (grazing contact while passing below)"),
                ("s02", 24, 1.0, "bowl_nv_e01", False, "once read as through -613 mm (the high chair's seat opening)"),
                ("s05", 131, 1.0, "bingo_marker_chip", True, "a real crossing: the chip through desk_drawer_right's 12 mm bottom (12 mm packs only)"))


def crowd_rows(rows):
    """Both crowd-row formats as dicts: (room, support, point, height, object, want, why) -> pair rows (the round is derived from the
    build), (room, round, height, object, want, why) -> round rows (the round number is used as it is)."""
    out = []
    for row in rows:
        if len(row) == 7 and isinstance(row[1], str):
            rn, sup, pt, h, obj, want, why = row
            out.append(dict(room=rn, support=sup, point=int(pt), round=None, height=float(h), object=obj, want=bool(want), why=why))
        elif len(row) == 6 and isinstance(row[1], int):
            rn, r, h, obj, want, why = row
            out.append(dict(room=rn, support=None, point=None, round=r, height=float(h), object=obj, want=bool(want), why=why))
        else:
            raise ValueError(f"crowd row in neither format: {row!r}")
    return out


def crowd_round(room, support, point, obj):
    """The round that drops obj over the point-th point of support in this room build: (round, support index, (x, y, z)).
    Raises if the room has no such object or support point (the case must then be re-chosen, not silently skipped)."""
    objs = [o[0] for o in room.objects]
    pts = [i for i, s in enumerate(room.supports) if s[0] == support]
    if obj not in objs or len(pts) <= point:
        raise LookupError(f"crowd case {obj} over {support}[{point}]: object present {obj in objs}, support points {len(pts)}")
    i, n = pts[point], len(objs)
    r = (objs.index(obj) - i) % n
    assert objs[(i + r) % n] == obj and room.supports[i][0] == support
    return r, i, tuple(round(float(v), 4) for v in room.supports[i][1:])


def crowd(C, rows=CROWD):
    """Crowd-round regression: full rounds from a fixed base set, new rules, snapshot rounds."""
    from tests.stress import room as R
    v, z, _ = light_board_drop(12, 1.0, 15)               # the real-crossing calibration: must stay a through
    C.ok("crowd calibration: bingo chip through a synthetic 12 mm board at 1.0 m: through", v[0] == "through" and z < -0.012, (v, z))
    R.RULES, R.ROUND_RESET = "new", "snapshot"
    rooms = {}
    for row in crowd_rows(rows):
        rn, sup, pt, h, obj, want, why = (row[k] for k in ("room", "support", "point", "height", "object", "want", "why"))
        if rn not in rooms:
            R.ROOM, R.STATE = rn, None
            rooms[rn] = R.Room(rn)
        if row["round"] is None:
            r, i, xyz = crowd_round(rooms[rn], sup, pt, obj)
            print(f"   crowd case {rn} {obj} over {sup}[{pt}] at {h} m: round {r} (support index {i} of {len(rooms[rn].supports)}, point {xyz})",
                  flush=True)
        else:
            r = row["round"]
            sup = next((s_[0] for k, s_ in enumerate(rooms[rn].supports) if rooms[rn].objects[(k + r) % len(rooms[rn].objects)][0] == obj), None)
            print(f"   crowd round {rn} r{r} {obj} (round-number row: valid on its own build only) over {sup}", flush=True)
        n, found = rooms[rn].round(r, h)
        mine = [f for f in found if f.get("object") == obj]
        sups = {f.get("support") for f in mine if f.get("support")}
        thr = [f for f in mine if f["kind"] == "through"]
        other = [f["kind"] for f in mine if f["kind"] in ("left_support", "fell_through_gap")]
        C.ok(f"{rn} {obj} over {sup}[{pt}] {h} m: findings name only that support", sups <= {sup}, sorted(sups))
        C.ok(f"{rn} {obj} over {sup}[{pt}] {h} m: {'through' if want else 'not through'} ({why})", bool(thr) == want,
             [(f.get("why", "")[:60], f.get("trace")) for f in thr] or other)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default=None)
    ap.add_argument("--kinds", type=int, default=20)
    ap.add_argument("--json", default=None)
    ap.add_argument("--crowd", action="store_true", help="also the crowd-round regression (builds s01, s02, s05)")
    ap.add_argument("--crowd-pre24", action="store_true", help="also the old s05 r131 real-crossing row (a pack with 12 mm desk drawer bottoms)")
    a = ap.parse_args()
    C = Check("drop-test rules (new) and calibration")
    unit(C)
    if a.room:
        calibrate(C, a.room, a.kinds, a.json)
    if a.crowd:
        crowd(C)
    if a.crowd_pre24:
        crowd(C, CROWD_PRE24)
    C.done()
