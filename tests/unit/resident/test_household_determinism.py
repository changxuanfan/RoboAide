"""Determinism of the household people: the same results under any PYTHONHASHSEED.

Marginal openings can change with the hash seed (set iteration order feeding the contacts). Every set that feeds the model
or the settle is therefore ordered (contact_body.apply_contact sorts its exclusion variants, household.self_contact_table sorts
geoms and pairs, the opening tools iterate dicts and sorted lists only), and this test proves it: one worker per seed
(0, 1, and unset = random) builds several published openings from their records and a freshly made opening, and fingerprints
  - the model arrays that decide contacts and dynamics (collision bits, geom poses and sizes, contact parameters, masses, stiffness,
    spring zeros, damping);
  - the state after 1 s of simulation (qpos, bit for bit) and the contacts at the start;
  - the record of a freshly made opening (pose, settle2, record: household_poses.make_opening, not published);
and the test requires identical fingerprints across the seeds.

    PYTHONPATH=. .venv/bin/python tests/unit/resident/test_household_determinism.py [--openings lap sit_chair ...] [--make lap]
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

ARRAYS = ("geom_contype", "geom_conaffinity", "geom_pos", "geom_quat", "geom_size", "geom_solref", "geom_solimp", "geom_friction",
          "geom_priority", "geom_condim", "body_mass", "body_ipos", "body_inertia", "jnt_stiffness", "jnt_range", "qpos_spring",
          "dof_damping", "dof_armature", "geom_sameframe", "tendon_stiffness", "tendon_range", "eq_data")
DEFAULT_OPENINGS = [("lap", None), ("sit_chair", "child"), ("changing_hand", None), ("glider_rx", None), ("old_person:wc_table_rx", None),
                    # a carried object with the held-object grips, a seat anchor, the held-baby grip
                    ("standing_basket", None), ("floor_cross_sofa", None), ("glider_shoulder_rx", None)]


def _h(a):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def worker(openings, make):
    import mujoco
    import numpy as np

    from roboaide.resident import household_poses
    out = {}
    for op, role in openings:
        if op.startswith("old_person:"):
            from roboaide.resident import resident_in_home
            from tests.unit.resident import old_person_scene
            name = op.split(":", 1)[1]
            if f"old_person/{name}" not in resident_in_home.load_openings():
                continue
            sc = old_person_scene.opening_scene(name)
        else:
            spec = household_poses.OPENINGS[op]
            roles = list(spec["roles"]) if spec.get("pair") else [role or spec["roles"][0]]
            recs = household_poses.load_openings()
            if not all(f"{r}/{op}" in recs for r in roles):
                continue
            sc = household_poses.opening_scene(op, roles)
        m, d = sc["model"], sc["data"]
        fp = {k: _h(getattr(m, k)) for k in ARRAYS if hasattr(m, k)}
        mujoco.mj_forward(m, d)
        fp["contacts0"] = _h(np.array([[c.geom[0], c.geom[1]] for c in d.contact[:d.ncon]], dtype=np.int64))
        fp["eq"] = _h(np.concatenate([m.eq_data.ravel(), d.eq_active.astype(float)]))      # the grips made from the records
        for _ in range(int(round(1.0 / m.opt.timestep))):
            sc["advance"]()
        fp["qpos_1s"] = _h(d.qpos)
        out[f"{op}/{role}"] = fp
    for op in make or []:
        sc, recs = household_poses.make_opening(op, verbose=False)
        out[f"make:{op}"] = {k: hashlib.sha256(json.dumps(dict(r=v["root_rel"], j=v["joints_deg"], s=v["spring_deg"]), sort_keys=True).encode()).hexdigest()[:16]
                             for k, v in sorted(recs.items())}
    return out


def run(openings, make, seeds=("0", "1", None)):
    res = {}
    for s in seeds:
        env = dict(os.environ, PYTHONPATH=ROOT, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
        if s is None:
            env.pop("PYTHONHASHSEED", None)
        else:
            env["PYTHONHASHSEED"] = s
        arg = json.dumps(dict(openings=openings, make=make))
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", arg], env=env, capture_output=True, text=True, cwd=ROOT)
        line = [x for x in p.stdout.splitlines() if x.startswith("FP ")]
        if p.returncode != 0 or not line:
            raise RuntimeError(f"worker (seed {s}) failed:\n{p.stderr[-3000:]}")
        res["random" if s is None else s] = json.loads(line[-1][3:])
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker")
    ap.add_argument("--openings", nargs="*")
    ap.add_argument("--make", nargs="*", default=["lap"])
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.worker:
        w = json.loads(a.worker)
        print("FP " + json.dumps(worker([tuple(x) for x in w["openings"]], w["make"])), flush=True)
        sys.exit(0)
    from tests.unit.behaviors.rig import Check
    c = Check("household determinism")
    ops = [tuple(x.split("/")) if "/" in x else (x, None) for x in a.openings] if a.openings else DEFAULT_OPENINGS
    res = run(ops, a.make)
    seeds = list(res)
    keys = sorted(set().union(*[set(v) for v in res.values()]))
    for k in keys:
        fps = [json.dumps(res[s].get(k), sort_keys=True) for s in seeds]
        diff = sorted({f for s in seeds for f, v in (res[s].get(k) or {}).items() if v != (res[seeds[0]].get(k) or {}).get(f)})
        c.ok(f"{k}: identical under PYTHONHASHSEED {', '.join(seeds)}", len(set(fps)) == 1 and res[seeds[0]].get(k) is not None,
             "differs: " + ", ".join(diff) if diff else json.dumps(res[seeds[0]].get(k))[:200])
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    sys.exit(c.done())
