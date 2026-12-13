"""Household members (roboaide/resident/household.py, household_poses.py): bodies, published contact shapes, openings, the
backend's view of several people. Small scenes only, a few minutes.

    PYTHONPATH=. .venv/bin/python tests/unit/resident/test_household.py [part ...]

Parts (default: all four, in this order, one process): members | openings | openings:K/N | three | backend. The parts are
independent (each builds its own small scenes), so they can run as separate lanes: members, the openings in 8 shares
(openings:K/8 = the published openings whose names, sorted, have index i with i % 8 == K; an opening takes ~7-35 s), and three +
backend; the verdict lines are the same as in one process (all PASS/FAIL lines, details included).

(Results do not depend on PYTHONHASHSEED: tests/unit/resident/test_household_determinism.py proves it.)

Checks:
  1. Each member alone: builds from its published contact shapes (no fit at run time; the S01 resident's published file is not
     written), stature and mass against the role's targets, head share of the mass in range for children and infants, every hinge
     inside its range at rest, the collision shapes are the published ones (quantized hash).
  2. Every published opening, rebuilt from its record in its small scene and released for 5 s: no joint moves more than 1 deg, no
     collision shape is more than 3 mm inside furniture or another person, no hand more than 3 mm inside anything.
  3. Three people in one small scene: the carer seated on a chair with the baby on her lap (the published lap opening) and the
     child standing beside them; settled 5 s with the same checks; the people collide with each other (contacts between the carer and
     the baby carry force) and not through each other; ms/step with three people is reported.
  4. MujocoBackend with members: every member's body counts as a person (never an object), the robot's contact force on a member is
     recorded under that member's name and not in the resident's record.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.resident import contact_body, household, household_poses
from tests.unit.behaviors.rig import Check

# targets (role table) and how far the built body may be from them
STATURE_TOL_M, MASS_TOL_KG = 0.02, 0.01
HEAD_SHARE = {"child": (0.08, 0.14), "baby": (0.13, 0.22)}      # Jensen 1989 (8 y about 0.10), infant about 0.17


def check_members(c):
    s01_file = contact_body.SHAPES
    t0 = os.path.getmtime(s01_file)
    targets = {"mother": 1.60, "child": 1.28, "baby": 0.69}
    for role in household.ROLES:
        sc = household_poses.small_scene("stand", [role])
        m, d = sc["model"], sc["data"]
        h = sc["people"][0][0]
        where, _ = contact_body._files(h)            # SHAPES (the S01 resident's file) or (BODIES, <quantized hash>): its row
        path, key = (where, None) if isinstance(where, str) else where
        c.ok(f"{role}: published contact shapes", os.path.exists(path) and contact_body._stored(h, "rest", contact_body.VERSION) is not None,
                [os.path.basename(path), key])
        H = household.stature(h)
        c.ok(f"{role}: stature {H:.3f} m (target {targets[role]:.2f})", abs(H - targets[role]) <= STATURE_TOL_M)
        b = household.member_body(m, d, h, "m_stand", record_forces=False)
        c.ok(f"{role}: mass {b.total_mass:.2f} kg (role {household.ROLES[role]['mass_kg']})", abs(b.total_mass - household.ROLES[role]["mass_kg"]) <= MASS_TOL_KG)
        if role in HEAD_SHARE:
            lo, hi = HEAD_SHARE[role]
            f = h.segment_fractions["head_neck"]
            c.ok(f"{role}: head-neck share {f:.3f}", lo <= f <= hi)
        rom = b.rom_report()
        bad = [n for n, r in rom.items() if not r["within"]]
        c.ok(f"{role}: hinges within range at rest", not bad, bad[:5])
    c.ok("S01 published contact shapes untouched", os.path.getmtime(s01_file) == t0)
    # the child's pyjamas variant builds
    pj = household.make_member("child", "mc_", variant="pyjamas")
    c.ok("child pyjamas variant: same body, own clothes", contact_body._skin_qhash(pj) == contact_body._skin_qhash(household.make_member("child", "md_"))
         and "pants" in [p["name"] for p in pj.parts])


def check_openings(c, only=None):
    recs = household_poses.load_openings()
    done = set()
    for key, rec in sorted(recs.items()):
        role, op = key.split("/")
        spec = household_poses.OPENINGS[op]
        roles = tuple(spec["roles"]) if spec.get("pair") else (role,)
        if (op, roles) in done or (only and op not in only):
            continue
        done.add((op, roles))
        sc = household_poses.opening_scene(op, list(roles))
        rep = household_poses.check(sc["model"], sc["data"], sc["people"], sc["advance"])
        for h, _ in sc["people"]:
            r = rep[h.prefix]
            ok = r["drift_deg"] <= 1.0 and r["pen_furniture_mm"] <= 3.0 and r["pen_person_mm"] <= 3.0 and r["hand_clip_mm"] <= 3.0
            c.ok(f"opening {op} / {h.role}: still and clear", ok, json.dumps(r))


def three_people(c):
    """Three people in one small scene, each from its published opening: with the lap opening published, the carer on the chair with
    the baby on her lap and the child standing beside them (the brief's scene); otherwise the woman seated on the chair, the
    infant on the play mat in front of her and the child standing beside them. The child is the room's main resident (slot None:
    the resident's collision bits), the other two the two member slots. Released 5 s with the opening checks; ms/step reported."""
    from roboaide.physics.model import build
    recs = household_poses.load_openings()
    lap = "mother/lap" in recs and "baby/lap" in recs
    chair_xml, chair = household_poses.furniture_xml(household_poses.OPENINGS["lap"]["furniture"][0][0] if lap else "chair", (0.0, 0.0), 0.0)
    mat_xml, mat = household_poses.furniture_xml("mat", (0.0, -1.15), 0.0)
    if lap:
        a = household.make_member("mother", "ma_")
        i = household.make_member("baby", "mb_")
        plan = [(a, "mother/lap", chair, "m_sit"), (i, "baby/lap", chair, "m_lap")]
        world = household_poses.FLOOR + chair_xml
    else:
        a = household.make_member("mother", "ma_")
        i = household.make_member("baby", "mb_")
        plan = [(a, "mother/sit_chair", chair, "m_sit"), (i, "baby/mat", mat, "m_lie")]
        world = household_poses.FLOOR + chair_xml + mat_xml
    child = household.make_member("child", "mc_")
    plan.append((child, "child/stand", ((0.9, 0.0, 0.0), 0.0), "m_stand"))
    model, data = build(dict(assets="", world=world), [p[0] for p in plan])
    for h, key, frame, _ in plan:
        household_poses.apply_member_opening(h, key, frame)
    mujoco.mj_forward(model, data)
    people = [(h, posture) for h, _, _, posture in plan]
    bodies = [household.member_body(model, data, h, p, slot=k if k < 2 else None) for k, (h, p) in enumerate(people)]
    adv = household_poses._stepper(model, data, bodies)
    t = time.time()
    rep = household_poses.check(model, data, people, adv)
    ms = (time.time() - t) / (5.0 / model.opt.timestep) * 1000
    for h, _ in people:
        r = rep[h.prefix]
        ok = r["drift_deg"] <= 1.0 and r["pen_furniture_mm"] <= 3.0 and r["pen_person_mm"] <= 3.0 and r["hand_clip_mm"] <= 3.0
        c.ok(f"three people ({'lap' if lap else 'chair + mat'}): {h.role} still and clear", ok, json.dumps(r))
    if lap:
        gc, gi = set(contact_body.geoms_of(model, a.prefix)), set(contact_body.geoms_of(model, i.prefix))
        f6, total = np.zeros(6), 0.0
        for k in range(data.ncon):
            g1, g2 = int(data.contact[k].geom[0]), int(data.contact[k].geom[1])
            if (g1 in gc and g2 in gi) or (g1 in gi and g2 in gc):
                mujoco.mj_contactForce(model, data, k, f6)
                total += abs(f6[0])
        c.ok(f"three people: the baby rests on the carer ({total:.1f} N between them)", total > 0.3 * 8.0 * 9.81, f"{total:.1f} N")
    # people collide with each other: a member's block and the main resident's block meet through the collision bits
    ga = next(iter(contact_body.geoms_of(model, a.prefix)))
    gm = next(iter(contact_body.geoms_of(model, child.prefix)))
    gi_ = next(iter(contact_body.geoms_of(model, i.prefix)))
    meet = lambda x, y: bool((int(model.geom_contype[x]) & int(model.geom_conaffinity[y])) or (int(model.geom_contype[y]) & int(model.geom_conaffinity[x])))
    c.ok("three people: collision bits pair every two people", meet(ga, gm) and meet(gi_, gm) and meet(ga, gi_))
    print(f"INFO three people: {ms:.2f} ms/step ({model.nv} dof, {model.ngeom} geoms)", flush=True)
    return ms


def backend(c):
    """MujocoBackend with one member: the member's bodies are people, its contact force is its own."""
    from roboaide.harness.backend import MujocoBackend, Registry

    class Sim:
        behaviors, k = {}, 0

        def observables(self):
            return {}

    class Res:
        def after_physics(self):
            pass

        def set_robot_geoms(self, ids):
            pass

        def proximity(self):
            return dict(min_dist=None, closing=0.0, part=None)

        def state(self):
            return {}
    sc = household_poses.opening_scene("mat")
    m, d = sc["model"], sc["data"]
    h, posture = sc["people"][0]
    port = household.MemberPort("baby", m, d, h, sc["bodies"][0], posture, support=None)
    b = MujocoBackend("test", m, d, Sim(), Res(), Registry(), human_prefix="p_", members=[port])
    mine = b.person_bodies["baby"]
    c.ok("backend: the member's bodies are people", mine and mine <= b.human and not any(o["body"] in mine for o in b.objects.values()))
    # a contact between a robot geom and the member: pretend the mat is the robot
    mat = [g for g in range(m.ngeom) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("mat_")]
    b._rob[mat] = True
    for _ in range(5):
        mujoco.mj_step(m, d)
        b._scan_member_contacts()
        if b.force_contacts:
            b._scan_contacts()
    ppl = b.people()
    c.ok("backend: force on the member recorded under its name", ppl["baby"]["force"] is not None and ppl["baby"]["force"] > 1.0,
            json.dumps({k: round(v, 1) for k, v in ppl["baby"]["forces"].items()}))
    c.ok("backend: nothing in the resident's own record", not b._force_hist)


def opening_share(part):
    """openings:K/N -> the set of opening names of share K (sorted names, index i % N == K); openings -> None (all)."""
    if ":" not in part:
        return None
    k, n = (int(x) for x in part.split(":", 1)[1].split("/"))
    ops = sorted({key.split("/")[1] for key in household_poses.load_openings()})
    return {op for i, op in enumerate(ops) if i % n == k}


if __name__ == "__main__":
    parts = sys.argv[1:] or ["members", "openings", "three", "backend"]
    bad = [p for p in parts if p.split(":", 1)[0] not in ("members", "openings", "three", "backend")]
    if bad:
        raise SystemExit(f"unknown part(s) {bad}: members | openings | openings:K/N | three | backend")
    c = Check("household members")
    for part in parts:
        if part == "members":
            check_members(c)
        elif part.startswith("openings"):
            check_openings(c, only=opening_share(part))
        elif part == "three":
            three_people(c)
        else:
            backend(c)
    sys.exit(c.done())
