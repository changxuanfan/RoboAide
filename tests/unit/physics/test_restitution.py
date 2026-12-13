"""physics/restitution.py: impact-event restitution and its energy rules.

1. Bounce heights: primitives (sphere, box, capsule, cylinder) of rubber / hard plastic / wood / glass / ceramic / cardboard / fabric
   dropped from 0.5 and 1.0 m onto a laminate floor rebound to e^2 of the drop height (module docstring, E_OBJECT): the first apex of
   (v_out / v_in)^2 of the first impact (v_out: the largest upward speed in the 50 ms after it; the apex itself is lower by the climb
   out of the soft contact's penetration, the same with or without the module), within 10 % of e^2 (+ 0.003); for fabric (e = 0)
   the module gives nothing back.
2. Energy: in every drop, KE + PE of the body never exceeds its value when released (+ 1 mJ), and never exceeds its own highest value
   of the last 0.1 s (the drop rule island_peak) by more than max(0.1 J, 2 % KE)... strictly: + 1 mJ.
3. Off: ENABLED = False gives bit for bit the run without the module; a body resting on the floor opens no event.
Regression (one per defect found in whole-home drop runs):
4. No impulse at a distance (basin_spray s03 r283, serving tray s02 r25): a struck pair whose contact is gone when the event closes
   gets no impulse (the module used a "virtual" row at the struck point carried with the body, 15 steps after the bodies separated,
   and threw a resting bottle to 1.83 m/s).
5. Rows only from the struck pair (r283: five rows of the toy box against the basin sponge, a body outside the event treated as a
   fixed wall, one of them 58 mm apart): when an event closes, every row is a contact of a struck body pair.
6. Only touching, real contacts (toys_6x / glass / scissors: rows from contacts 19-47 mm apart, and from the engine's predicted
   contacts with a false depth of 25-69 mm): no row is apart (dist > includemargin), virtual, or deeper than the true distance.
8. Release only while bouncing, and only alone (first-aid box s04 r38): a contact gets the minimum impedance only while it separates
   faster than half the rebound speed it was given, and never while its body has another contact that is not released (a wedge).
9. An isolated bounce is still released.
7. The impulse's energy is bounded by the measured approach energy of the struck pairs (sum of e^2 x 1/2 v_in^2 / A_nn), not by the
   energy the whole group lost to anything (r283: the toy box's loss against the sponge paid for the bottle's 0.53 J).
10. A driven body pushes what it strikes (s01 side_table, s02 run_west_oak drawer_a1 slammed at 250 N: the guard held the soap and
   the cutlery it pushed at their pre-event energy, so the box walls went through them): a 3 kg plate on a slide joint driven at 250 N
   strikes a 0.3 kg box and carries it along (box speed >= 95 % of the plate's 150 ms on, plate-box penetration <= 5 mm).
11. The guard still takes back energy no outside body supplied: the box struck by the driven plate gets a spurious +2 m/s upward kick
   inside its open event (as a recovered penetration would give it); the guard trips and the kick is gone (|vz| <= 0.05 m/s after).

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_restitution.py
"""
import math
import sys

import mujoco
import numpy as np

from roboaide.physics import materials, model, restitution, step

FAILS = []


def check(ok, what):
    print(("PASS " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILS.append(what)


SHAPES = dict(sphere='type="sphere" size="0.04"', box='type="box" size="0.05 0.04 0.03"',
              capsule='type="capsule" size="0.03 0.06" euler="0 90 0"', cylinder='type="cylinder" size="0.04 0.03"')
MATS = ("rubber", "plastic_hard", "wood_finished", "glass", "ceramic", "cardboard", "fabric")


def _xml(bodies, floor="laminate_floor", extra=""):
    return (model.HEAD + f'<worldbody><geom name="floor" type="plane" size="3 3 0.1" {materials.geom_attr(floor)}/>' + bodies + extra
            + "</worldbody></mujoco>")


def _body(name, shape, mat, pos, mass=0.3, euler=None, margin=None):
    e = f' euler="{euler}"' if euler else ""
    mg = f' margin="{margin}"' if margin is not None else ""
    return (f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}"{e}><freejoint name="{name}_j"/>'
            f'<geom name="{name}" {SHAPES[shape]} mass="{mass}" {materials.geom_attr(mat)}{mg}/></body>')


def _make(xml, mats):
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    restitution.uninstall()
    restitution.install(m, d, geom_material=mats)
    mujoco.mj_forward(m, d)
    return m, d


def _low(m, d, g):
    """Lowest point of geom g above z = 0 (support function along -z)."""
    t, s = int(m.geom_type[g]), m.geom_size[g]
    Rm = d.geom_xmat[g].reshape(3, 3)
    z = d.geom_xpos[g][2]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return z - s[0]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return z - float(np.abs(Rm[2]) @ s)
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return z - s[0] - abs(Rm[2, 2]) * s[1]
    if t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        return z - abs(Rm[2, 2]) * s[1] - math.hypot(Rm[2, 0], Rm[2, 1]) * s[0]
    raise ValueError(t)


def _energy(m, d):
    return float(d.energy[0] + d.energy[1])


def drop(shape, mat, h, T=1.6):
    xml = _xml(_body("o", shape, mat, (0, 0, 1.0)))
    m, d = _make(xml, {"o": mat, "floor": "laminate_floor"})
    m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_ENERGY)
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "o")
    d.qpos[2] += h - _low(m, d, g)
    mujoco.mj_forward(m, d)
    E0 = _energy(m, d)
    hist, Emax_over, peak_over = [E0], 0.0, 0.0
    v_in = v_out = None
    vz_prev = 0.0
    nwin = int(round(0.1 / m.opt.timestep))
    for k in range(int(T / m.opt.timestep)):
        step.step(m, d)
        mujoco.mj_forward(m, d)
        E = _energy(m, d)
        Emax_over = max(Emax_over, E - E0)
        peak_over = max(peak_over, E - max(hist[-nwin:]))
        hist.append(E)
        vz = float(d.qvel[2])
        if v_in is None and d.ncon:
            v_in = -vz_prev                                 # the speed just before the first contact
            k_in = k
        if v_in is not None and k - k_in < int(0.05 / m.opt.timestep):
            v_out = max(v_out or 0.0, vz)                   # the rebound speed: largest upward speed in the 50 ms after the impact
        vz_prev = vz
    rr = restitution.room(d)
    ratio = (v_out / v_in) ** 2 if v_in and v_out else 0.0
    return dict(ratio=ratio, E_over=Emax_over, peak_over=peak_over, stats=dict(rr.stats) if rr else None)


def test_bounce():
    rows, bad = [], []
    for shape in SHAPES:
        for mat in MATS:
            for h in (0.5, 1.0):
                r = drop(shape, mat, h)
                e = restitution.e_object(mat)
                want = e * e
                if e > 0:
                    ok = abs(r["ratio"] - want) <= 0.10 * want + 0.003
                else:                                       # e = 0: the module gives nothing back (the soft fabric contact's own
                    ok = r["stats"]["impulse_J"] == 0.0     # small rebound, about 0.09 of the height, is the engine's)
                rows.append((shape, mat, h, round(r["ratio"], 4), round(want, 4), ok, round(r["E_over"], 5), round(r["peak_over"], 5)))
                if not ok:
                    bad.append(rows[-1])
    n = len(rows)
    good = n - len(bad)
    for b in bad:
        print("   off e^2:", b)
    check(good == n, f"bounce: {good}/{n} drops rebound to e^2 within 10 % (+0.003)")
    worst = max(rows, key=lambda x: x[6])
    check(worst[6] <= 1e-3, f"energy: KE + PE never above its release value (+1 mJ); worst {worst[6]:.5f} J ({worst[:3]})")
    worst = max(rows, key=lambda x: x[7])
    check(worst[7] <= 1e-3, f"energy: never above its own peak of the last 0.1 s (+1 mJ); worst {worst[7]:.5f} J ({worst[:3]})")


def test_off_identical_and_rest():
    xml = _xml(_body("o", "box", "plastic_hard", (0, 0, 0.6)))
    out = []
    for mode in ("none", "off"):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        restitution.uninstall()
        if mode == "off":
            restitution.install(m, d, geom_material={"o": "plastic_hard"})
            restitution.ENABLED = False
        try:
            for _ in range(600):
                step.step(m, d)
        finally:
            restitution.ENABLED = True
        out.append(d.qpos.copy())
    check(np.array_equal(out[0], out[1]), "off: ENABLED = False is bit for bit the run without the module")
    # resting: placed on the floor (lowest point at 0), 2 s: no event, and bit for bit as without the module
    xml = _xml(_body("o", "box", "plastic_hard", (0, 0, 0.03)))
    res = []
    for on in (False, True):
        m = mujoco.MjModel.from_xml_string(xml)
        d = mujoco.MjData(m)
        restitution.uninstall()
        if on:
            restitution.install(m, d, geom_material={"o": "plastic_hard"})
        for _ in range(1000):
            step.step(m, d)
        res.append((d.qpos.copy(), restitution.room(d).stats["opened"] if on else 0))
    check(res[1][1] == 0 and np.array_equal(res[0][0], res[1][0]), f"rest: a box resting on the floor opens no event "
          f"({res[1][1]}) and runs bit for bit as without the module")


class Spy:
    """Records, per module post hook call, which dofs it changed and by how much KE per tree; and the rows of every close."""

    def __init__(self, check_true=False):
        self.post_dq = []
        self.rows = []
        self.logs = []
        self._post, self._rows = restitution.Room.post, restitution.Room._rows
        spy = self

        def post(room, m, d):
            q0 = d.qvel.copy()
            spy._post(room, m, d)
            spy.post_dq.append((float(d.time), d.qvel - q0))

        def rows(room, m, d, evt):
            r = spy._rows(room, m, d, evt)
            if r is not None:
                pairs = {tuple(sorted((int(p["b1"]), int(p["b2"])))) for p in evt["pts"]}
                ng = room.ngeom
                gg = [divmod(int(k), ng) for k in r["key"].tolist()]
                con = d.contact
                imargin = []
                for (g1, g2), x in zip(gg, r["dist"].tolist()):              # includemargin of the contact the row was made from
                    hit = [i for i in range(d.ncon) if int(con.geom[i, 0]) == g1 and int(con.geom[i, 1]) == g2]
                    imargin.append(float(con.includemargin[hit[0]]) if hit else 0.0)
                true = [float(mujoco.mj_geomDistance(m, d, g1, g2, 0.2, None)) for g1, g2 in gg] if check_true else []
                spy.rows.append(dict(t=float(d.time), pairs=pairs, b=[tuple(sorted(x)) for x in zip(r["b1"].tolist(), r["b2"].tolist())],
                                     dist=r["dist"].tolist(), nvirt=int(r.get("nvirt", 0)), imargin=imargin, true=true))
            return r
        restitution.Room.post, restitution.Room._rows = post, rows

    def close(self):
        restitution.Room.post, restitution.Room._rows = self._post, self._rows


def test_no_impulse_at_distance():
    """4: A (1.4 kg box) strikes B (0.45 kg capsule resting on the floor); right after the event opens, A is moved away (0.5 m
    sideways, 4 cm lower: no contact with B any more, and its PE drop is energy the group 'lost'). B must get nothing from the module."""
    bodies = (_body("B", "capsule", "plastic_hard", (0, 0, 0.03), mass=0.45)
              + _body("A", "box", "plastic_hard", (0, 0, 0.06 + 0.03 + 0.0005), mass=1.4))
    m, d = _make(_xml(bodies), {"A": "plastic_hard", "B": "plastic_hard", "floor": "laminate_floor"})
    ja = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "A_j")]
    qa = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "A_j")]
    jb = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "B_j")]
    for _ in range(200):                                     # B settles on the floor, A held above it
        d.qpos[qa:qa + 7] = [0, 0, 0.06 + 0.03 + 0.0005, 1, 0, 0, 0]
        d.qvel[ja:ja + 6] = 0
        step.step(m, d)
    d.qvel[ja + 2] = -1.5                                    # A comes down on B at 1.5 m/s
    spy = Spy()
    try:
        rr = restitution.room(d)
        moved = False
        for k in range(60):
            step.step(m, d)
            if not moved and rr.events:
                d.qpos[qa:qa + 3] += (0.5, 0.0, -0.04)
                mujoco.mj_forward(m, d)
                moved = True
        dqB = max((float(np.abs(dq[jb:jb + 6]).max()) for t, dq in spy.post_dq), default=0.0)
    finally:
        spy.close()
    check(moved, "distance: the strike opened an event")
    check(dqB < 1e-9, f"distance: B (no longer touched by A) gets no velocity from the module (largest |dv| {dqB:.4f})")


def test_rows_struck_pair():
    """5: a box A falls onto the floor next to a light foam block C (e = 0: never struck) that touches A's side; when its event
    closes, every row is a contact of a struck body pair (A-floor), none of A-C."""
    bodies = (_body("C", "box", "foam", (0.10 - 0.0005, 0, 0.03), mass=0.05)
              + _body("A", "box", "plastic_hard", (0, 0, 0.032), mass=0.6))
    m, d = _make(_xml(bodies), {"A": "plastic_hard", "C": "foam", "floor": "laminate_floor"})
    ja = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "A_j")]
    d.qvel[ja + 2] = -2.0
    spy = Spy()
    try:
        for _ in range(150):
            step.step(m, d)
    finally:
        spy.close()
    rows = spy.rows
    check(len(rows) > 0, f"rows: the drop closed {len(rows)} event step(s) with rows")
    foreign = sum(1 for r in rows for b in r["b"] if b not in r["pairs"])
    check(foreign == 0, f"rows: every row belongs to a struck body pair ({foreign} rows of other pairs)")


def test_rows_touching_not_predicted():
    """6: boxes hit a 10 mm board at 6 m/s: the engine's predicted contacts claim 55-90 mm depth where the true penetration is a few
    mm. No row is a contact apart (dist > includemargin), none is a virtual row, and none claims more depth than the true distance
    between its geoms (mj_geomDistance, the deepest point of the pair) + 1 mm."""
    plate = f'<geom name="plate" type="box" size="0.3 0.3 0.005" pos="0 0 0.3" {materials.geom_attr("wood_finished")}/>'
    apart = virt = pred = n = 0
    for euler in ("0 12 20", "5 30 0", "20 8 45", "0 0 0", "40 10 10"):
        bodies = _body("A", "box", "plastic_hard", (0, 0, 0.36), mass=0.6, euler=euler)
        m, d = _make(_xml(bodies, extra=plate), {"A": "plastic_hard", "floor": "laminate_floor", "plate": "wood_finished"})
        d.qvel[2] = -6.0
        spy = Spy(check_true=True)
        try:
            for _ in range(100):
                step.step(m, d)
        finally:
            spy.close()
        for r in spy.rows:
            nreal = len(r["dist"]) - r["nvirt"]
            n += nreal
            virt += r["nvirt"]
            apart += sum(1 for x, im in zip(r["dist"][:nreal], r["imargin"][:nreal]) if x > im)
            pred += sum(1 for x, tr in zip(r["dist"][:nreal], r["true"][:nreal]) if x < tr - 0.001)
    check(n > 0, f"touching: {n} rows in 5 board hits")
    check(apart == 0 and virt == 0, f"touching: only touching contacts ({apart} rows apart, {virt} virtual rows)")
    check(pred == 0, f"touching: no predicted contact (false depth) is a row ({pred} rows)")


def _pushed_box(floor, press=0.0):
    wall = f'<geom name="wall" type="box" size="0.01 0.3 0.3" pos="0.2 0 0.3" {materials.geom_attr("painted_wall")}/>'
    restitution.LOG = True
    slow = n_rel = n_wedge = n_rel_wedged = 0
    vmin = None
    try:
        m, d = _make(_xml(_body("A", "box", "plastic_hard", (0.2 - 0.01 - 0.05 - 0.002, 0, 0.031), mass=0.3), floor=floor, extra=wall),
                     {"A": "plastic_hard", "wall": "painted_wall", "floor": floor})
        for _ in range(100):
            step.step(m, d)
        d.qvel[0] = 1.0
        rr = restitution.room(d)
        rel0 = restitution.Room._release

        gf, gw = m.geom("floor").id, m.geom("wall").id

        def rel(room, m_, d_):
            nonlocal slow, n_rel, n_rel_wedged
            rel0(room, m_, d_)
            con = d_.contact
            act = [i for i in range(d_.ncon) if con.efc_address[i] >= 0]
            held = any(gf in con.geom[i] and con.solimp[i, 0] != restitution.MINIMP for i in act)   # an unreleased floor contact
            for i in act:
                if con.solimp[i, 0] == restitution.MINIMP and vmin is not None:
                    n_rel += 1
                    n_rel_wedged += int(held)
                    if float(d_.efc_vel[con.efc_address[i]]) <= vmin:
                        slow += 1
        restitution.Room._release = rel
        try:
            for _ in range(400):
                d.qfrc_applied[0] = 20.0
                d.qfrc_applied[2] = -press                          # pressed onto the floor too (the foam case: keeps the floor contact)
                step.step(m, d)
                act = [i for i in range(d.ncon) if d.contact.efc_address[i] >= 0]
                n_wedge += int(any(gf in d.contact.geom[i] for i in act) and any(gw in d.contact.geom[i] for i in act))   # wall and floor
                if vmin is None and rr.log:
                    L = rr.log[0]
                    vmin = 0.5 * L["scale"] * min(L["e"]) * L["v_in"]
        finally:
            restitution.Room._release = rel0
    finally:
        restitution.LOG = False
    return vmin, slow, n_rel, n_wedge, n_rel_wedged


def test_release_only_while_bouncing():
    """8: a released contact (minimum impedance) separates at a bounce speed, and its body touches nothing else: a box pushed into a
    wall with 20 N bounces off it at e v_in and is pushed back. On a laminate floor (whose contacts are struck and released too) the
    wall contacts get the minimum impedance only while they separate faster than half the rebound speed given; on a foam floor
    (e = 0: never struck, never released), pressed onto it with 30 N, the box touches another body that keeps pressing, a wedge:
    nothing is released while the floor holds it (first-aid box s04 r38: wall contacts released at 1 cm/s while a shower bar
    pressed it against the wall, +0.40 J). The wall impact lifts the box off the foam for a few steps (7 ms at 1 ms; with the
    module off too), and its wall contacts, then alone, may be released: only steps with an unreleased floor contact count, and
    the wedge must have happened."""
    vmin, slow, n_rel, _, _ = _pushed_box("laminate_floor")
    check(vmin is not None, f"release: the box bounced off the wall (rebound target {2 * (vmin or 0):.3f} m/s)")
    check(slow == 0, f"release: {n_rel} released contact-steps, {slow} of them separating slower than half the rebound speed")
    vmin, slow, n_rel, n_wedge, n_rel_wedged = _pushed_box("foam", press=30.0)
    check(vmin is not None and n_wedge > 0 and n_rel_wedged == 0, f"release: on a foam floor (another, unreleased contact: a wedge, "
          f"{n_wedge} steps) no contact is released while the floor holds the box ({n_rel_wedged} of {n_rel} released contact-steps)")


def test_release_isolated_bounce():
    """9: an isolated bounce (a ball onto the floor, nothing else touching) still gets its contacts released while it separates."""
    m, d = _make(_xml(_body("o", "sphere", "rubber", (0, 0, 0.1))), {"o": "rubber", "floor": "laminate_floor"})
    for _ in range(500):
        step.step(m, d)
    w = restitution.room(d).stats["released_writes"]
    check(w > 0, f"release: an isolated rubber ball bounce releases its floor contact ({w} writes)")


def test_bound_by_approach():
    """7: every impulse's energy <= sum over struck pairs of e^2 x 1/2 v_in^2 / A_nn (logged per close as allowed_pairs)."""
    restitution.LOG = True
    worst = 0.0
    n = 0
    try:
        for shape, mat in (("box", "rubber"), ("capsule", "glass"), ("sphere", "rubber"), ("cylinder", "wood_finished")):
            xml = _xml(_body("o", shape, mat, (0, 0, 0.8), euler="10 20 0"))
            m, d = _make(xml, {"o": mat, "floor": "laminate_floor"})
            for _ in range(800):
                step.step(m, d)
            for L in restitution.room(d).log:
                n += 1
                ap = L.get("allowed_pairs")
                if ap is None:
                    worst = float("inf")
                else:
                    worst = max(worst, L["dKE"] - ap)
    finally:
        restitution.LOG = False
    check(n > 0 and worst <= 1e-9, f"bound: {n} impulses, each within e^2 x the struck pairs' approach energy "
          f"(largest excess {worst if math.isfinite(worst) else 'no allowed_pairs logged'})")


def _plate_and_box():
    plate = (f'<body name="P" pos="0 0 0.06"><joint name="px" type="slide" axis="1 0 0"/>'
             f'<geom name="P" type="box" size="0.01 0.1 0.05" mass="3" {materials.geom_attr("wood_finished")}/></body>')
    m, d = _make(_xml(plate + _body("B", "box", "plastic_hard", (0.075, 0, 0.031), mass=0.3)),
                 {"P": "wood_finished", "B": "plastic_hard", "floor": "laminate_floor"})
    for _ in range(200):
        step.step(m, d)
    return m, d


def test_driven_push_carries():
    """10: a plate driven at 250 N strikes a box 5 mm ahead of it and carries it along; nothing holds the box back."""
    m, d = _plate_and_box()
    gP, gB = m.geom("P").id, m.geom("B").id
    deep = 0.0
    for _ in range(150):
        d.qfrc_applied[0] = 250.0
        step.step(m, d)
        for c in d.contact[:d.ncon]:
            if {int(c.geom1), int(c.geom2)} == {gP, gB}:
                deep = max(deep, -float(c.dist))
    ratio = float(d.qvel[1] / d.qvel[0])
    check(ratio >= 0.95 and deep <= 0.005, f"driven push: box speed {ratio:.3f} of the plate's, plate-box penetration {1000 * deep:.2f} mm")


def test_guard_takes_back_injection():
    """11: a spurious +2 m/s upward kick given to the struck box inside its open event is taken back by the guard."""
    m, d = _plate_and_box()
    post0 = restitution.Room.post
    kick = {}

    def post(room, m_, d_):
        if not kick and room.events:
            kick["g0"] = room.stats["guarded"]
            d_.qvel[3] += 2.0                                       # the box's free-joint vz (dof 0 is the plate's slide)
        post0(room, m_, d_)
    restitution.Room.post = post
    vz = []
    try:
        for _ in range(150):
            d.qfrc_applied[0] = 250.0
            step.step(m, d)
            if kick and len(vz) < 30:
                vz.append(abs(float(d.qvel[3])))
    finally:
        restitution.Room.post = post0
    g = restitution.room(d).stats["guarded"] - kick.get("g0", 0)
    check(bool(kick) and g > 0 and max(vz) <= 0.05, f"guard: a spurious kick inside an open event tripped the guard {g} times, "
          f"|vz| after <= {max(vz) if vz else float('nan'):.3f} m/s")


if __name__ == "__main__":
    only = sys.argv[1:]
    for name, fn in list(globals().items()):
        if name.startswith("test_") and (not only or name in only):
            fn()
    restitution.uninstall()
    print(f"{'FAIL' if FAILS else 'PASS'} test_restitution: {len(FAILS)} failed", flush=True)
    sys.exit(1 if FAILS else 0)
