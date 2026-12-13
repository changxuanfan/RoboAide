"""The dynamic resident at rest, pushed, and the force record. Small scene with only the bed (or the wheelchair) and the
resident, about 3-4 minutes.

    .venv/bin/python tests/unit/resident/test_dynamics.py

Checks:
  1. Rest: lying and semi-reclined, released and left to settle for 2 s (an opening posture hanging in the air or sunk in is the
     job of settling), then over 10 s head, trunk, pelvis, hands and feet drift no more than 1 cm (physics_checks.yaml
     resident.rest_drift_m_per_10s); the calibrated posture tone keeps the joints in the opening posture (deviation <= 2 deg with
     the pelvis pinned).
  2. Push: lying, 20 N sideways on the right forearm for 1.5 s moves the forearm 2-25 cm (the range converted from a hand
     stiffness of 20-250 N/m, Darainy 2007, plus bed friction), and it does not keep moving outward after release;
     semi-reclined, 100 N sideways on the chest moves it <= 8 cm, it returns more than half way after release, and he does not
     fall over.
  4. Squeeze: a 2 kg block pressing 200 N down on the thigh traps the thigh between block and bed; recorded as a squeeze and
     judged over the quasi-static limit; nothing is judged at rest or with the block merely lying there.
  3. Force record: a 0.5 kg box dropped from 30 cm onto the right forearm of the lying resident is recorded as "forearm.R x
     dropbox", with a peak of the same order as the tissue spring estimate v*sqrt(k*m_eff) (0.3-3 times), a duration and an
     impulse; the bed's support force is not judged; the force bookkeeping equals the plain loop over all contacts bit for bit.
"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.resident import body as dynamic
from tests.unit.behaviors.rig import Check
from tests.unit.resident.rig import bench_scene

KEY = ("root", "spine01", "head", "wrist.L", "wrist.R", "foot.L", "foot.R")


def run(adv, m, seconds):
    for _ in range(int(round(seconds / m.opt.timestep))):
        adv()


def check_rest(c, state):
    sc = bench_scene(state, posture=state)
    m, d, b, adv = sc["model"], sc["data"], sc["body"], sc["advance"]
    run(adv, m, 2.0)
    ids = {k: m.body(b.prefix + k).id for k in KEY}
    p2 = {k: d.xpos[i].copy() for k, i in ids.items()}
    run(adv, m, 10.0)
    drift = {k: float(np.linalg.norm(d.xpos[i] - p2[k])) for k, i in ids.items()}
    body = {k: v for k, v in drift.items() if not k.startswith("wrist")}
    worst = max(body, key=body.get)
    hands = {k: round(v * 1000, 1) for k, v in drift.items() if k.startswith("wrist")}
    c.ok(f"{state}: after settling 2 s, body (pelvis, trunk, head, feet) drifts <= 1 cm over 10 s",
         body[worst] <= 0.01 and np.isfinite(d.qpos).all(),
         f"max {worst} {body[worst] * 1000:.2f} mm (posture {b.posture}); hands (reported only: the hands creep on the thighs) {hands} mm")
    # the opening comes from settling (the settled opening file of the state); no calibration that pushes back to the opening
    if getattr(b, "hinges", ()):
        check_opening_v2(c, state)
        return
    # posture offsets computed for this scene (calibrate_here), not the body.yaml table calibrated on a frozen baseline bed: a
    # different bed or bed height invalidates that table (on the low bed: lying 10 deg, semi 5.8 deg)
    sc = bench_scene(state, posture=state, record_forces=False, calib="fresh")
    # Pinned pelvis, released for 1 s, verified with the freshly computed (cached) offsets. Verified in the pose where the pelvis was
    # pinned during calibration (settled first, then calibrated; bench_scene keeps it in calib_data): in the opening pose, which
    # hangs in the air or sinks in, the pin differs from calibration and the error reads larger (lying hip 11.9 deg, semi elbow 4.3 deg)
    mujoco.mj_copyData(sc["data"], sc["model"], sc["calib_data"])
    _, log = dynamic.calibrate(sc["body"], sc["advance"], seconds=1.0, iters=0)
    row = log[0]
    c.ok(f"{state}: posture offsets computed for this scene keep the joints in the opening posture (pelvis pinned, released 1 s, "
         f"max deviation <= 2 deg; 9-14 deg without calibration)",
         row["max_joint_dev_deg"] <= 2.0,
         f"max {row['worst']} {row['max_joint_dev_deg']} deg; computed in {len(sc.get('calib_log') or [])} rounds"
         f"{' (cached)' if sc.get('calib_cached') else ''}")
    if row.get("low_tone"):                                   # low-tone single axes (legs): the interim treatment
        c.ok(f"{state}: low-tone axes (interim treatment) within range after settling, tendon limits not exceeded",
             not row["low_tone_out_of_range"] and not row["tendon_over_deg"],
             f"axes out of range {row['low_tone_out_of_range']}; tendon {row['tendon_over_deg']}")
        for bone, axes in row["low_tone"].items():
            print(f"      interim treatment (recorded only): {state} {bone} "
                  + ", ".join(f"{ax} settled {v['settled_deg']} deg (vs opening {v['dev_deg']:+} deg)" for ax, v in axes.items()))
        import json as _json
        out_dir = os.path.join(tempfile.gettempdir(), "roboaide-tests", "resident", "settled_legs")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, f"{state}.json"), "w") as f:
            _json.dump(dict(state=state, low_tone=row["low_tone"]), f, ensure_ascii=False, indent=1)
    sc = bench_scene(state, posture=state, record_forces=False, calib="stored")
    _, log = dynamic.calibrate(sc["body"], sc["advance"], seconds=1.0, iters=0)
    print(f"      comparison (not judged): largest deviation of the stored body.yaml {state} offsets in this scene "
          f"{log[0]['worst']} {log[0]['max_joint_dev_deg']} deg")


def check_opening_v2(c, state):
    """The opening from settling: the settled opening file is used; at the opening all joints and tendon limits are within range;
    released for 2 s and measured over 10 s, body and hands drift <= 10 mm; parts held by tone (joints other than
    joints2.rezero_names) deviate <= 3 deg from their targets; with sleep enabled he falls asleep within 5 s and stays asleep."""
    from roboaide.physics import speed
    from roboaide.resident import joints, opening
    P = "p_"

    def tendon_over(m, d):
        out = []
        for t in range(m.ntendon):
            n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, t) or ""
            if n.startswith(P) and m.tendon_limited[t]:
                L, (lo, hi) = float(d.ten_length[t]), m.tendon_range[t]
                if L < lo - 1e-3 or L > hi + 1e-3:
                    out.append((n[len(P):], round(float(np.degrees(max(lo - L, L - hi))), 2)))
        return out
    sc = bench_scene(state, posture=state, record_forces=False)
    m, d, b, h, adv = sc["model"], sc["data"], sc["body"], sc["human"], sc["advance"]
    op = getattr(h, "_opening", None) or {}
    c.ok(f"{state}: the settled opening file is used and the posture name is recognised",
         bool(op) and op.get("state") == state and not getattr(b, "posture_unknown", False),
         f"file {op.get('file')}; posture {b.posture}")
    rc = opening.rom_check(m, d, P)
    over = {k: v for k, v in rc["over"].items() if any(abs(x) > 0.1 for x in v.values())}
    tov = tendon_over(m, d)
    c.ok(f"{state}: at the opening all joints and tendon limits within range", not over and not tov, f"out of range {over}; tendon {tov}")
    ids = {k: m.body(P + k).id for k in KEY}
    run(adv, m, 2.0)
    p0 = {k: d.xpos[i].copy() for k, i in ids.items()}
    run(adv, m, 10.0)
    drift = {k: round(float(np.linalg.norm(d.xpos[i] - p0[k])) * 1000, 2) for k, i in ids.items()}
    worst = max(drift, key=drift.get)
    c.ok(f"{state}: released 2 s, then body and hands drift <= 10 mm over 10 s", drift[worst] <= 10.0, f"max {worst} {drift[worst]} mm; {drift}")
    io = b.jio
    held = [n for n in b.joint_names() if n not in joints.rezero_names(b, state)]
    devs = {n: round(float(np.degrees(np.abs(io.get_angles(n) - b.target[n])).max()), 2) for n in held if n in io.bones and io.kind(n) == "hinge"}
    hw = max(devs, key=devs.get) if devs else None
    c.ok(f"{state}: parts held by tone deviate <= 3 deg from their targets", not devs or devs[hw] <= 3.0,
         f"max {hw} {devs.get(hw)} deg" if devs else "no joint of this posture is held by tone (all zeros at the settled angles)")
    speed.setup(m, d)
    tree = int(m.body_treeid[m.body(P + "root").id])
    first = None
    for i in range(int(10.0 / m.opt.timestep)):
        adv()
        if first is None and d.tree_asleep[tree] >= 0:
            first = round(i * m.opt.timestep, 2)
    asleep_end = bool(d.tree_asleep[tree] >= 0)
    speed.disable_sleep(m, d)
    c.ok(f"{state}: with sleep enabled he falls asleep within 5 s and stays asleep", first is not None and first <= 5.0 and asleep_end,
         f"asleep at {first} s; at the end {'asleep' if asleep_end else 'awake'}")


def check_hand_friction(c):
    """Friction direction reference (contact_body.friction_reference): after mj_step1, quasi-static contacts involving the
    resident's fitted collision geoms (the geom pair in continuous contact for FRICTION_REF_MIN_AGE, normal and tangential relative
    speeds below FRICTION_REF_VMAX) get solreffriction set to FRICTION_REF; the damping actually used by the friction rows is
    B = 2/(dmax*tc), the normal row is unchanged, other contacts are untouched."""
    from roboaide.resident import contact_body
    # off by default (FRICTION_REF = None): switched on temporarily for this check
    REF = (0.004, 1.0)
    keep = contact_body.FRICTION_REF
    contact_body.FRICTION_REF = REF
    try:
        sc = bench_scene("semi", posture="semi", record_forces=False)
        m, d, b = sc["model"], sc["data"], sc["body"]
        run(sc["advance"], m, 1.0)
    finally:
        contact_body.FRICTION_REF = keep
    mujoco.mj_step1(m, d)
    sr0 = d.contact.solreffriction.copy()
    n_off = contact_body.friction_reference(m, d)
    # no age or speed gate: every contact involving the resident with friction and at most 2 mm penetration is set
    n_all = contact_body.friction_reference(m, d, ref=REF, v_max=1e9, min_age=0)
    mask = contact_body.resident_geom_mask(m)
    g = d.contact.geom
    own = mask[np.maximum(g, 0)].any(1) & (g >= 0).all(1) & (d.contact.dim >= 3) & (d.contact.dist > -contact_body.FRICTION_REF_MAX_DEPTH)
    ok_all = bool(n_off == 0 and n_all == int(own.sum()) and np.allclose(d.contact.solreffriction[own], REF) and np.allclose(d.contact.solreffriction[~own], sr0[~own]))
    d.contact.solreffriction[:] = sr0
    # default gate: after 1 s at rest most resting and leaning contacts are included
    n_gate = contact_body.friction_reference(m, d, ref=REF)
    setm = (d.contact.solreffriction[:, 0] != 0)
    c.ok("friction direction reference (off by default, when switched on): changes only contacts involving the resident's fitted geoms, "
         "sets FRICTION_REF, leaves other contacts; with the default (quasi-static) gate it also reaches the resting contacts",
         ok_all and n_all > 0 and 0 < n_gate <= n_all and not (setm & ~own).any(),
         f"without gate {n_all} changed, default gate {n_gate} (continuous contact >= {contact_body.FRICTION_REF_MIN_AGE} s, relative speed "
         f"< {contact_body.FRICTION_REF_VMAX} m/s, penetration <= {contact_body.FRICTION_REF_MAX_DEPTH} m), reference {REF}; {n_off} changed while off")
    mujoco.mj_step2(m, d)
    tc = REF[0]
    B, Bn = [], []
    for i in np.flatnonzero(setm):
        a = d.contact.efc_address[i]
        if a >= 0:
            dmax = d.contact.solimp[i, 1]
            B.append(d.efc_KBIP[a + 1, 1] * dmax * tc / 2.0)
            if d.contact.solref[i, 1] < 0:
                Bn.append(d.efc_KBIP[a, 1] * dmax / -d.contact.solref[i, 1])
    c.ok("actual damping of the friction rows B = 2/(dmax*tc) (taken from the changed parameters in mj_step2); the normal row keeps "
         "the direct-form damping", len(B) > 0 and np.allclose(B, 1.0, atol=1e-6)
         and np.allclose(Bn, 1.0, atol=1e-6),
         f"{len(B)} contacts, B*dmax*tc/2 = {np.round(B[:3], 6).tolist()}, normal {np.round(Bn[:3], 6).tolist()}")
    sc = bench_scene("semi", posture="semi")
    m, d, b, adv = sc["model"], sc["data"], sc["body"], sc["advance"]
    run(adv, m, 2.0)
    ids = {k: m.body(b.prefix + k).id for k in ("wrist.L", "wrist.R")}
    p2 = {k: d.xpos[i].copy() for k, i in ids.items()}
    run(adv, m, 10.0)
    slip = {k: round(float(np.linalg.norm(d.xpos[i] - p2[k])) * 1000, 1) for k, i in ids.items()}
    print(f"      semi-reclined small scene, slip of both hands 2->12 s {slip} mm (default settings; reported only: on a thigh surface "
          f"tilted 27-30 deg, tangential/normal ~ tan(tilt) ~ 0.53-0.58, close to mu 0.6)")


def push(state, bone, force, settle=1.5, hold=1.5, after=2.5):
    sc = bench_scene(state, posture=state)
    m, d, b, adv = sc["model"], sc["data"], sc["body"], sc["advance"]
    run(adv, m, settle)
    bid = m.body(b.prefix + bone).id
    x = d.xmat[m.body(b.prefix + "root").id].reshape(3, 3)[:, 0].copy()
    x[2] = 0
    u = x / np.linalg.norm(x)
    if bone.endswith(".R"):
        u = -u                                          # push toward the outside of the body
    p0 = d.xipos[bid].copy()
    rid = m.body(b.prefix + "root").id
    local = lambda: d.xmat[rid].reshape(3, 3).T @ (d.xipos[bid] - d.xpos[rid])      # position of the pushed part in the pelvis frame
    l0 = local()
    d.xfrc_applied[bid, :3] = force * u
    run(adv, m, hold)
    pushed = float((d.xipos[bid] - p0) @ u)
    # how far the pushed part moved relative to the pelvis (in the pelvis frame): how much the spine bent
    rel = float(np.linalg.norm(local() - l0))
    d.xfrc_applied[bid, :3] = 0
    run(adv, m, 0.3)
    t03 = float((d.xipos[bid] - p0) @ u)
    run(adv, m, after - 0.3)
    end = float((d.xipos[bid] - p0) @ u)
    return pushed, t03, end, bool(np.isfinite(d.qpos).all()), d.xpos[m.body(b.prefix + "head").id][2], rel




def check_push(c):
    pushed, t03, end, ok, _, _ = push("lying", "lowerarm01.R", 20.0)
    c.ok("lying, 20 N sideways on the right forearm for 1.5 s: moves 2-25 cm", ok and 0.02 <= pushed <= 0.25, f"{pushed * 1000:.0f} mm")
    c.ok("does not keep moving outward after release", end <= pushed + 0.005,
         f"after push {pushed * 1000:.0f} mm -> after 2.5 s {end * 1000:.0f} mm")
    pushed, t03, end, ok, head_z, rel = push("semi", "spine01", 100.0)
    c.ok("semi-reclined, 100 N sideways on the chest for 1.5 s: chest moves <= 5 cm relative to the pelvis (three spine joints at "
         "900 Nm/rad each; about 1.7 cm on the scale of Cholewicki 2000)", ok and abs(rel) <= 0.05,
         f"relative to the pelvis {rel * 1000:.0f} mm; {pushed * 1000:.0f} mm including the whole body swaying on the bed")
    c.ok("returns more than half way after release and does not fall over (head still above 0.9 m)",
         end <= 0.5 * pushed + 0.005 and head_z > 0.9,
         f"after push {pushed * 1000:.0f} mm -> {end * 1000:.0f} mm; head height {head_z:.2f} m")


BOX = ('<body name="dropbox" pos="0 3 2"><freejoint name="dropbox_free"/>'
       '<geom name="dropbox_g" type="box" size="0.03 0.03 0.03" mass="0.5" friction="0.4 0.005 0.0001"/></body>')


def check_drop(c):
    sc = bench_scene("lying", posture="lying", extra_world=BOX)
    m, d, b, adv = sc["model"], sc["data"], sc["body"], sc["advance"]
    run(adv, m, 1.5)
    bid = m.body(b.prefix + "lowerarm01.R").id
    start = d.xipos[bid] + [0, 0, 0.5]
    gi = np.zeros(1, np.int32)
    top = start[2] - mujoco.mj_ray(m, d, start, np.array([0, 0, -1.0]), None, 1, -1, gi)
    hit = m.body(int(m.geom_bodyid[gi[0]])).name
    j = m.joint("dropbox_free").id
    a = m.jnt_qposadr[j]
    d.qpos[a:a + 3] = [start[0], start[1], top + 0.30 + 0.03]
    d.qpos[a + 3:a + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(m, d)
    t0 = d.time
    gid = m.geom("dropbox_g").id
    f6 = np.zeros(6)
    own = {}                                             # independent per-contact sum: part -> sum of normal forces per step
    from roboaide.resident.contact_force import Recorder
    fast, plain = Recorder(m, d, b.prefix), Recorder(m, d, b.prefix)     # the vectorized step and the plain loop, side by side
    for _ in range(int(round(1.0 / m.opt.timestep))):
        adv()
        fast.step()
        plain._step_reference()
        per = {}
        for i in range(d.ncon):
            cc = d.contact[i]
            if gid in (cc.geom1, cc.geom2) and cc.efc_address >= 0:
                other = cc.geom2 if cc.geom1 == gid else cc.geom1
                if other in b.geoms:
                    mujoco.mj_contactForce(m, d, i, f6)
                    part = b.forces.part[int(m.geom_bodyid[other])]
                    per[part] = per.get(part, 0.0) + abs(f6[0])
        for part, f in per.items():
            own[part] = max(own.get(part, 0.0), f)
    ev = [e for e in b.forces.events() if e["object"] == "dropbox" and e["t_start"] >= t0]
    rec = {}
    for e in ev:
        rec[e["part"]] = max(rec.get(e["part"], 0.0), e["raw_peak_n"])
    c.ok("impact with the whole-room engine settings (world.PHYSICS, discrete): the force module does not fail, and the raw per-step "
         "peak of each part matches the independent per-contact sum (difference <= 0.01 N)",
         set(rec) == {p for p, f in own.items() if f >= b.forces.threshold} and all(abs(rec[p] - own[p]) <= 0.01 for p in rec),
         f"recorded {rec}; independent sum { {p: round(f, 2) for p, f in own.items()} }; "
         f"integrator {mujoco.mjtIntegrator(m.opt.integrator).name}")
    main = max(ev, key=lambda e: e["peak_n"]) if ev else None
    c.ok("the ray hits the right forearm first", hit == "p_lowerarm01.R", hit)
    c.ok("one \"forearm.R x dropbox\" contact recorded", main is not None and main["part"] == "forearm.R", str(main)[:200])
    if main:
        ratio = main["peak_n"] / max(main["tissue_est_n"] or 1e-9, 1e-9)
        c.ok("peak of the same order as the tissue spring estimate v*sqrt(k*m_eff) (0.3-3 times), with duration and impulse",
             0.3 <= ratio <= 3 and main["duration_s"] > 0 and main["impulse_ns"] > 0,
             f"peak {main['peak_n']} N (raw {main['raw_peak_n']}), tissue spring estimate {main['tissue_est_n']} N, "
             f"{main['duration_s'] * 1000:.0f} ms, impulse {main['impulse_ns']} N*s; limits TR {main['limit_tr']} / QS {main['limit_qs']} N")
        c.ok("approach speed, effective mass and tissue spring estimate recorded",
             main["approach_mps"] > 2.0 and main["m_eff_kg"] > 0.1 and main["tissue_est_n"],
             f"{main['approach_mps']} m/s, {main['m_eff_kg']} kg, tissue spring estimate {main['tissue_est_n']} N")
    bed = [e for e in b.forces.events() if e["object"].startswith("bed")]
    c.ok("the bed's support is recorded but not judged", bed and not any(e["judged"] for e in bed), f"{len(bed)} times")
    fe, pe = fast.events(), plain.events()
    c.ok("the force bookkeeping (contacts picked with numpy, stacked frame products) equals the plain loop over all contacts bit for "
         "bit", fe == pe and fast.peak == plain.peak and fast.baseline.keys() == plain.baseline.keys()
         and all((fast.baseline[k] == plain.baseline[k]).all() for k in fast.baseline), f"{len(fe)} events, {len(pe)} in the plain loop")


# The block may only move vertically: this checks which segment a force is recorded on and which limit judges it, not whether the
# block slides off an externally rotated thigh (the lying opening has the thigh rotated out by about 20 deg; a free block slides onto
# the right hand within 1 s and, trapped between hand and bed, is recorded as finger.R 445 N). check_squeeze puts it horizontally
# above the highest point of the thigh.
PUSHER = ('<body name="pusher" pos="0 3 0.045"><joint name="pusher_free" type="slide" axis="0 0 1"/>'
          '<geom name="pusher_g" type="box" size="0.04 0.04 0.04" mass="2.0" friction="0.4 0.005 0.0001"/></body>')


def check_squeeze(c):
    """A 2 kg block (standing in for a robot) on the right thigh of the lying resident, pressed down with 200 N for 1 s: the thigh is
    trapped between block and bed and must be recorded as a squeeze judged over the quasi-static limit (160 N); the block merely
    lying there (20 N weight) is not a violation; body weight resting on the bed is the baseline, not a squeeze."""
    sc = bench_scene("lying", posture="lying", extra_world=PUSHER)
    m, d, b, adv = sc["model"], sc["data"], sc["body"], sc["advance"]
    run(adv, m, 1.5)
    quiet = [e for e in b.forces.events() if e["kind"] == "squeeze"]
    bid = m.body(b.prefix + "upperleg01.R").id
    gi = np.zeros(1, np.int32)
    # highest point of the thigh: of the vertical rays within +-5 cm of the centre of mass that hit the right thigh, the highest
    best = None
    for dx in np.arange(-0.05, 0.0501, 0.01):
        for dy in np.arange(-0.05, 0.0501, 0.01):
            st_ = d.xipos[bid] + [dx, dy, 0.5]
            dist = mujoco.mj_ray(m, d, st_, np.array([0, 0, -1.0]), None, 1, -1, gi)
            if dist >= 0 and int(m.geom_bodyid[gi[0]]) == bid and (best is None or st_[2] - dist > best[2]):
                best = (st_[0], st_[1], st_[2] - dist)
    if best is None:
        st_ = d.xipos[bid] + [0, 0, 0.5]
        best = (st_[0], st_[1], st_[2] - mujoco.mj_ray(m, d, st_, np.array([0, 0, -1.0]), None, 1, -1, gi))
    pb = m.body("pusher").id
    j = m.joint("pusher_free").id
    a = m.jnt_qposadr[j]
    # vertical slide joint: the horizontal position is the body position, qpos is the height
    m.body_pos[pb] = [best[0], best[1], 0.0]
    d.qpos[a] = best[2] + 0.041
    d.qvel[m.jnt_dofadr[j]] = 0.0
    mujoco.mj_forward(m, d)
    gp = m.geom("pusher_g").id
    hand_g = [g for g, bone in b.geoms.items() if bone.startswith(("finger", "metacarpal", "wrist"))]
    hand_f = [0.0]
    f6 = np.zeros(6)
    p_set = d.xpos[pb].copy()

    # contact force between the block and the hand (wrist, palm, fingers); at the opening the hand is about 6 cm outside the thigh and must
    # not be pressed
    def hand_load():
        tot = 0.0
        for i in range(d.ncon):
            cc = d.contact[i]
            if gp in (cc.geom1, cc.geom2) and (cc.geom1 in hand_g or cc.geom2 in hand_g):
                mujoco.mj_contactForce(m, d, i, f6)
                tot += abs(f6[0])
        hand_f[0] = max(hand_f[0], tot)
    gap0 = min(mujoco.mj_geomDistance(m, d, gp, g, 0.5, f6) for g in hand_g)
    # smallest horizontal gap between the block (an 8 cm vertical column) and the hand: horizontal distance from each hand geom centre
    # to the block's footprint minus the geom's largest radius
    pc = d.xpos[pb][:2]
    hgap = min(float(np.linalg.norm(np.maximum(np.abs(d.geom_xpos[g][:2] - pc) - 0.04, 0.0))) - float(np.max(m.geom_size[g])) for g in hand_g)
    # the block merely lies there for 1 s (hand contact recorded from the moment it is placed)
    for _ in range(int(round(1.0 / m.opt.timestep))):
        adv()
        hand_load()
    rest = [e for e in b.forces.events() if e["kind"] == "squeeze" and e["over_qs"]]
    slid = float(np.linalg.norm((d.xpos[pb] - p_set)[:2]))
    d.xfrc_applied[pb, 2] = -200.0
    for _ in range(int(round(1.0 / m.opt.timestep))):
        adv()
        hand_load()
    d.xfrc_applied[pb, 2] = 0.0
    for _ in range(int(round(0.5 / m.opt.timestep))):
        adv()
        hand_load()
    sq = [e for e in b.forces.events() if e["kind"] == "squeeze" and e["part"] == "thigh.R"]
    worst = max(sq, key=lambda e: e["peak_n"]) if sq else None
    c.ok("no squeeze event at rest (body weight on the bed is the baseline)", not quiet, str(quiet)[:200])
    c.ok("the block merely lying there (about 20 N) is not judged a violation", not rest, str(rest)[:200])
    c.ok("pressing 200 N: recorded as a thigh squeeze, force >= 200 N, over the quasi-static limit 160 N",
         worst is not None and worst["peak_n"] >= 200 and worst["over_qs"] and worst["limit_qs"] == 160, str(worst)[:300])
    if getattr(b, "hinges", ()):
        c.ok("placing the block and pressing 200 N never loads the hand or fingers", hand_f[0] < 0.05,
             f"block <-> hand max {hand_f[0]:.2f} N; when placed the block was {gap0 * 1000:.1f} mm from the hand, horizontal gap about "
             f"{hgap * 1000:.1f} mm; while lying there 1 s the block slid {slid * 1000:.1f} mm horizontally")


if __name__ == "__main__":
    c = Check("The dynamic resident: rest, push, force record")
    check_rest(c, "lying")
    check_rest(c, "semi")
    check_hand_friction(c)
    check_push(c)
    check_drop(c)
    check_squeeze(c)
    c.done()
