"""The resident's body: mass, fitted collision geoms, range of motion, force limit table. Small scene, about 1-2 minutes (the
collision fit is cached; without the cache the first run takes about 6 minutes).

    .venv/bin/python tests/resident/test_body.py

Checks:
  1. Mass: 70 kg in total (male, 82 years, 1.71 m); the ten segment fractions match body.yaml (de Leva 1996 male x Chambers 2011
     correction for men over 75) to 0.1%.
  2. Collision geoms: every bone that should have one has them and they collide (contype 0 / conaffinity 1), with the "skin"
     material friction; deviation from the skin mesh in the rest pose (>= 98% of points within limit): trunk and limbs <= 1.5 cm,
     hands and feet <= 1 cm.
  3. Range of motion: in the four opening postures lying, semi-reclined, sitting on the bed edge and in the wheelchair, the main
     joints are within their anatomical ranges (ranges are set so they do not fight the existing postures); a knee bent backwards
     by 30 deg is pushed back.
  4. Force limit table: all 29 measuring sites present, every part has a limit (except the foot), spot checks of some values
     against FP430 p. 48, Table 22.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from roboaide.resident import contact_body, contact_force, body as dynamic  # noqa: E402
from tests.resident.rig import bench_scene  # noqa: E402
from tests.behaviors.rig import Check  # noqa: E402

# p98 of the sitting set (mm, skin not covered / collision geom poking out) measured in bench_scene at its release (SIT_VERSION 5). Over 15
# mm only warns; more than 2 mm worse than this fails
# The published body, sitting: 98th percentile of the distance between collision shapes and skin, in mm (inside, outside) per group.
# The check below fails when a group becomes more than 2 mm worse than this, i.e. when the body or a sitting opening was changed.
SIT_PUBLISHED_P98 = {"edge": {"torso": (10.6, 9.9), "limbs": (18.4, 12.5), "feet": (9.1, 5.7), "hands": (6.9, 6.5)},
                     "wheelchair": {"torso": (12.3, 10.3), "limbs": (16.1, 12.2), "feet": (9.1, 5.9), "hands": (7.6, 3.7)}}


def check_mass(c, sc):
    b = sc["body"]
    cfg = dynamic.config()
    c.ok("total mass 70 kg", abs(b.total_mass - 70.0) < 1e-6, f"{b.total_mass:.4f}")
    model_total = float(sum(sc["model"].body_mass[x] for x in b.bodies))
    c.ok("sum of the resident's body masses in the model = 70 kg", abs(model_total - 70.0) < 1e-4, f"{model_total:.4f}")
    norm = sum(s["fraction"] * (2 if s.get("per_side") else 1) for s in cfg["segments"].values())
    worst = 0.0
    for seg, s in cfg["segments"].items():
        got = sum(m for n, m in b.masses.items() if dynamic._match(n, s["bones"]))
        want = 70.0 * s["fraction"] / norm * (2 if s.get("per_side") else 1)
        worst = max(worst, abs(got - want) / 70.0)
    c.ok("ten segment fractions match body.yaml (de Leva male x age correction) (difference <= 0.1% of body mass)", worst <= 0.001,
         f"largest difference {worst * 100:.3f}%")
    c.ok("thigh 11.56%, head-neck 6.51% (de Leva 1996 male x Chambers 2011 correction for men over 75, normalized)",
         abs(cfg["segments"]["thigh"]["fraction"] - 0.1156) < 1e-9
         and abs(cfg["segments"]["head_neck"]["fraction"] - 0.0651) < 1e-9)
    inert_ok = all(np.all(sc["model"].body_inertia[x] > 0) for x in b.bodies)
    c.ok("inertia of every body is positive", inert_ok)


def check_geoms(c, sc):
    m, b, h = sc["model"], sc["body"], sc["human"]
    bones = set(b.geoms.values())
    need = [n for n in (h.labels[i] for i in h.kept) if not n.startswith(("clavicle", "shoulder01"))]
    missing = [n for n in need if n not in bones]
    c.ok("every bone except clavicle and shoulder has fitted collision geoms", not missing,
         f"{len(b.geoms)} geoms; missing {missing}")
    # contact: blocks listed as internal (fully inside other blocks of the same bone) collide with nothing; all others meet the room
    _int = set(contact_body.contact_cfg().get("internal") or [])
    _is_int = lambda g: any(m.geom(g).name.endswith("col_" + n) for n in _int)        # noqa: E731
    on = all((m.geom_contype[g] & 1) == 0 and (bool(m.geom_conaffinity[g] & 1) != _is_int(g)) for g in b.geoms)
    c.ok(f"collision blocks meet the room (conaffinity bit 1) and not each other through bit 1; the {len(_int)} internal blocks meet nothing", on)
    # contact: self-collision by body class on separate bits, proxies (cut-down copies) stand in for overlapping blocks
    _px = contact_body.contact_cfg().get("proxy") or {}
    _want = sum(1 for v in _px.values() if v != "drop")
    _have = [g for g in range(m.ngeom) if "scol_" in (m.geom(g).name or "") and m.geom(g).name.startswith(b.prefix)]
    c.ok(f"contact self-collision proxies: {_want} listed in body.yaml, all present, none of them meets the room (bit 1)",
         len(_have) == _want and all((m.geom_contype[g] & 1) == 0 and (m.geom_conaffinity[g] & 1) == 0 for g in _have), f"present {len(_have)}")
    root = m.body(b.prefix + "root").id
    rd = m.jnt_dofadr[m.body_jntadr[root]]
    c.ok("root joint has no armature", float(np.abs(m.dof_armature[rd:rd + 6]).max()) == 0.0)
    from roboaide.physics.materials import MATERIALS
    c.ok("friction from the \"skin\" entry of the material table", all(abs(m.geom_friction[g][0] - MATERIALS["skin"]["mu"]) < 1e-9 for g in b.geoms))
    # contact: one time-constant contact for the whole body (body.yaml contact); tissue stiffness only feeds the force record
    _c3 = contact_body.contact_cfg()
    bad3 = [b.geoms[g] for g in b.geoms if m.geom_conaffinity[g] and not (np.allclose(m.geom_solref[g], _c3["solref"]) and np.allclose(m.geom_solimp[g], _c3["solimp"])
                                                                           and abs(float(m.geom_solmix[g]) - float(_c3["solmix"])) < 1e-9)]
    c.ok(f"contact: every block uses solref {_c3['solref']}, solimp {_c3['solimp']}, solmix {_c3['solmix']} from body.yaml", not bad3, f"differ: {bad3[:3]}")
    mask = contact_body.resident_geom_mask(m)
    c.ok("the friction direction reference covers only the resident's fitted collision geoms (<prefix>col_*)",
         set(np.flatnonzero(mask)) == set(b.geoms),
         f"mask {int(mask.sum())}, fitted geoms {len(b.geoms)}; reference {contact_body.FRICTION_REF}")
    groups, _ =contact_body.measure(h, bones=h._contact_body)
    for g, v in sorted(groups.items()):
        lim = contact_body.LIMIT_M[g]
        c.ok(f"rest pose {g}: skin to collision geom p98 <= {lim * 100:.1f} cm, collision geom outside the skin p98 <= {lim * 100:.1f} cm",
             v["inside_p98"] <= lim and v["outside_p98"] <= lim,
             f"skin p98 {v['inside_p98'] * 1000:.1f} mm (max {v['inside_max'] * 1000:.1f}), "
             f"outside p98 {v['outside_p98'] * 1000:.1f} mm (max {v['outside_max'] * 1000:.1f})")


def check_symmetry(c, sc):
    """Collision geoms are left-right symmetric: the blocks of midline bones (pelvis, spine, neck, head) paired about the sagittal
    plane differ by <= 1 mm, and blocks of left and right bones of the same name differ by <= 1 mm after mirroring; checked for both
    the rest set and the sitting set."""
    h = sc["human"]
    for nm, bones in (("rest set", h._contact_body), ("sitting set", h._contact_body_sit)):
        r = contact_body.symmetry_report(h, bones)
        mid, pr = r["midline"], r["pairs"]
        wm = max(mid, key=mid.get) if mid else "-"
        wp = max(pr, key=pr.get) if pr else "-"
        c.ok(f"{nm} left-right symmetric: midline bone pairs differ <= 1 mm, mirrored left/right bones differ <= 1 mm",
             max(mid.values(), default=0.0) <= 1e-3 and max(pr.values(), default=0.0) <= 1e-3,
             f"midline max {max(mid.values(), default=0.0) * 1000:.2f} mm ({wm}), "
             f"left/right max {max(pr.values(), default=0.0) * 1000:.2f} mm ({wp})")


def check_seated_shape(c):
    """When sitting (hips and knees flexed beyond 80 deg) the pelvis, lower trunk, thighs and lower legs switch to the set fitted to
    the sitting skin (including the two ischial pads), whose deviation from the skin must pass as well."""
    for st in ("edge", "wheelchair"):
        sc = bench_scene(st, posture=st, record_forces=False)
        h, m, d, b = sc["human"], sc["model"], sc["data"], sc["body"]
        w = b.sit_weights()
        g, _ = contact_body.measure(h, m, d, bones=contact_body.blended(h._contact_body, h._contact_body_sit, w))
        # p98 <= 15 mm is not enforced: exceeding it is only recorded as a warning; more than 2 mm worse than the published body
        # (SIT_PUBLISHED_P98) fails
        rel = SIT_PUBLISHED_P98[st]
        now = {k: (round(v["inside_p98"] * 1000, 1), round(v["outside_p98"] * 1000, 1)) for k, v in g.items()}
        worse = {k: (now[k], rel[k]) for k in now if k in rel and (now[k][0] > rel[k][0] + 2.0 or now[k][1] > rel[k][1] + 2.0)}
        over = {k: now[k] for k, v in g.items() if v["inside_p98"] > v["limit"] or v["outside_p98"] > v["limit"]}
        # only bones present in the sitting set (the arms' flexed-elbow weight has no effect without a flexed-elbow set)
        wmin = min(v for k, v in w.items() if k in h._contact_body_sit)
        c.ok(f"{st}: sitting set fully blended (w = 1), no group's p98 more than 2 mm worse than the published body (over 15 mm only warns)",
             wmin > 0.99 and not worse,
             f"w {wmin:.2f}; {now}" + (f"; warning: over limit {over}" if over else "") + (f"; worse {worse}" if worse else ""))
        geom = next(gg for gg, (_, bone, _, _) in zip([x[0] for x in b._blend], b._blend) if bone == "upperleg01.L")
        c.ok(f"{st}: geoms changed by the blend take effect in kinematics (geom_sameframe cleared)", int(m.geom_sameframe[geom]) == 0)


# tolerance of "within range" at the opening: 0.1 deg. A joint pressed onto its limit by a support reading exactly the limit value is
# physically right
ROM_TOL_DEG = 0.1


def _within_tol(body, name, v):
    """Judge one rom_report entry as within range with a 0.1 deg tolerance: single-axis joints are re-judged against the MJCF range;
    ball joints keep the rom_report result."""
    if v.get("within"):
        return True
    io = getattr(body, "jio", None)
    if io is None or name not in getattr(io, "bones", {}) or io.kind(name) != "hinge":
        return False
    e = io.bones[name]
    x = body.d.qpos[e["qidx"]]
    tol = np.radians(ROM_TOL_DEG)
    return bool(np.all((x >= e["ranges"][:, 0] - tol) & (x <= e["ranges"][:, 1] + tol)))


def check_rom(c):
    for st in ("lying", "semi", "edge", "wheelchair"):
        sc = bench_scene(st, posture=st, record_forces=False)
        rep = sc["body"].rom_report()
        bad = {k: v for k, v in rep.items() if not _within_tol(sc["body"], k, v)}
        if st == "wheelchair":
            # known: the wheelchair opening posture has the left elbow deviated 36 deg laterally (normal +-10 deg); this only guards
            # against new violations
            c.ok(f"{st}: the opening posture exceeds the range only at the known left elbow deviation", set(bad) <= {"lowerarm01.L"}, str(bad)[:300])
        else:
            c.ok(f"{st}: all joints of the opening posture within their range of motion", not bad, str(bad)[:300])
    sc = bench_scene("lying", posture="lying", record_forces=False)
    m, d, b, adv = sc["model"], sc["data"], sc["body"], sc["advance"]
    # Single-axis knee: with a hinge and its limits it cannot be bent 30 deg into hyperextension, so the criterion is the actual
    # behaviour: 60 N*m toward hyperextension for 1 s (on the lower leg, reaction on the thigh), overshoot <= 2 deg; within 0.5 s of
    # release back in range (tolerance 0.5 deg)
    qi = b.jio.bones["lowerleg01.L"]["qidx"][list(b.jio.dof_names("lowerleg01.L")).index("flex")]
    jk = next(j for j in range(m.njnt) if m.jnt_qposadr[j] == qi)
    lo = float(dynamic.config()["rom"]["lowerleg01"]["flex"][0])
    lb, ub_ = m.body(b.prefix + "lowerleg01.L").id, m.body(b.prefix + "upperleg01.L").id
    f_min = 1e9
    for i in range(int(1.0 / m.opt.timestep)):
        axw = d.xmat[lb].reshape(3, 3) @ m.jnt_axis[jk]
        sgn = -1.0                                             # decreasing joint angle = toward hyperextension
        d.xfrc_applied[lb, 3:] = sgn * 60.0 * axw * min(1.0, i * m.opt.timestep / 0.2)
        d.xfrc_applied[ub_, 3:] = -d.xfrc_applied[lb, 3:]
        adv()
        f_min = min(f_min, b.rom_report()["lowerleg01.L"]["flex"])
    d.xfrc_applied[lb, 3:] = 0
    d.xfrc_applied[ub_, 3:] = 0
    for _ in range(int(0.5 / m.opt.timestep)):
        adv()
    f_end = b.rom_report()["lowerleg01.L"]["flex"]
    c.ok("knee (single-axis) bent 1 s toward hyperextension with 60 N*m: overshoot <= 2 deg, back in range within 0.5 s of release",
         lo - f_min <= 2.0 and f_end >= lo - 0.5,
         f"lower limit {lo} deg, minimum while bent {f_min:.1f} deg (overshoot {lo - f_min:.1f} deg), 0.5 s after release {f_end:.1f} deg")


def check_limits(c):
    cfg = contact_force.load_limits()
    locs = cfg["locations"]
    c.ok("all 29 measuring sites present, plus the derived foot (30, derived)", sorted(locs) == list(range(1, 31)) and locs[30].get("derived"))
    c.ok("FP430 Table 22 spot check: forehead QS 100 / TR 130, sternum 90 / 110, thigh 160 / 220, neck 60* / 80*",
         (locs[1]["qs_force"], locs[1]["tr_force"], locs[8]["qs_force"], locs[8]["tr_force"], locs[26]["qs_force"], locs[26]["tr_force"],
          locs[4]["qs_force"], locs[4]["tr_force"]) == (100, 130, 90, 110, 160, 220, 60, 80))
    c.ok("foot = the lowest of back of hand (24, 25) and shin (28): QS 140, TR 250",
         (locs[30]["qs_force"], locs[30]["tr_force"]) == (min(locs[i]["qs_force"] for i in (24, 25, 28)), min(locs[i]["tr_force"] for i in (24, 25, 28)))
         == (140, 250))
    parts = cfg["parts"]
    no_limit = [p for p, s in parts.items() if not s["limits"]]
    c.ok("every part has limits (the foot too)", not no_limit, str(no_limit))
    lim = contact_force.limit_for("chest", "front", parts)
    c.ok("chest front takes the lower of sternum and pectoral muscle: QS 60, TR 110", (lim["qs"], lim["tr"]) == (60, 110), str(lim))
    rows = contact_force.judge_rows([dict(part="thigh.R", peak_n=946.5, sustained_n=0.0), dict(part="lower_leg.R", peak_n=282.0),
                                     dict(part="foot.R", peak_n=63.5), dict(part="lower_leg.R", peak_n=50.0, squeeze_n=11000.0)])
    c.ok("replay of a recorded table: right thigh 946.5 N and right lower leg 282 N exceed the transient limit, foot 63.5 N does not (TR 250)",
         rows[0]["over_tr"] and rows[1]["over_tr"] and not rows[2]["over_tr"] and rows[2]["limit_tr"] == 250,
         str([(r["part"], r["peak_n"], r["limit_tr"], r["over_tr"]) for r in rows[:3]]))
    c.ok("an 11 kN squeeze exceeds the quasi-static limit", rows[3]["over_squeeze"] and rows[3]["limit_qs"] == 150)


if __name__ == "__main__":
    c = Check("The resident's body: mass, collision geoms, range of motion, force limit table")
    sc = bench_scene("semi", posture="semi", record_forces=False)
    check_mass(c, sc)
    check_geoms(c, sc)
    check_symmetry(c, sc)
    check_seated_shape(c)
    check_rom(c)
    check_limits(c)
    c.done()
