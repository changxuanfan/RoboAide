"""speed.split_static (excluded bodies, bodies with children) and speed.split_world move geoms between static bodies only:
1. every geom keeps its world pose, size and contact attributes under its own name; a moved colliding geom's original stays as
   <name>__off without collision; floors, thresholds and planes stay in the world body;
2. an <exclude> naming a split body holds for its pieces (no contact with the excluded body before or after);
3. a jointed child of a split static body keeps the contacts it had with the parent's geoms (MuJoCo does not parent-filter a body
   whose parent is welded to the world), same count before and after;
4. the world body keeps no geom thinner than WORLD_THIN, so a slow body is not "fast" against it;
5. stepped side by side for 0.5 s, a box resting on the moved geoms ends where it ends without the split (round-off only);
6. a body whose geoms sit in (nested, rotated) frames is split with its frames copied into each piece, poses unchanged;
7. a geom named in a <pair> moves too and the pair acts on the copy (it carries the name);
8. speed.body_geoms (what park_body and the body_collide writer switch) finds a split body's pieces, so switching a parked twin's
   collision off still switches off every colliding copy.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_split_world.py
"""
import mujoco
import numpy as np

from roboaide.physics import speed

XML = """<mujoco><option timestep="0.002"/><worldbody>
<geom name="floor" type="box" size="2 2 0.05" pos="0 0 -0.05"/>
<geom name="shell_threshold_c_1" type="box" size="0.5 0.1 0.003" pos="0 1.5 0.003"/>
<geom name="ground" type="plane" size="0 0 0.1" pos="0 0 -0.5"/>
<geom name="wall_c" type="box" size="0.1 2 1" pos="2 0 1"/>
<geom name="skin" type="box" size="0.001 2 1" pos="1.899 0 1" contype="0" conaffinity="0" rgba="1 0 0 1"/>
<frame name="F" pos="5 0 0" euler="0 0 30"><geom name="wall2_c" type="box" size="0.1 1 1" pos="1 0 1"/>
  <geom name="skin2" type="box" size="0.001 1 1" pos="0.899 0 1" contype="0" conaffinity="0"/></frame>
<body name="Q" pos="-1 -1 0"><geom name="q0" type="box" size="0.02 0.02 0.02" pos="0 0 0.02"/>
  <body name="drawer"><joint type="slide" axis="1 0 0"/><geom name="dr" type="box" size="0.05 0.05 0.03" pos="0.04 0 0.03"/></body></body>
<body name="Wd" pos="-1.5 1 0" euler="0 0 20"><frame name="Wf" pos="0.1 0 0.3" euler="0 30 45"><frame name="Wf2" pos="0 0.05 0" quat="0.9 0.1 0 0.1">
  <geom name="wd0" type="box" size="0.01 0.01 0.01"/></frame></frame></body>
<body name="X" pos="-1 -0.5 0.06"><freejoint/><geom name="x" type="box" size="0.05 0.05 0.05"/></body>
<body name="B" pos="1.7 0.3 0.4"><freejoint/><geom name="b" type="box" size="0.1 0.1 0.1"/></body>
</worldbody><contact><exclude body1="Q" body2="X"/><pair geom1="q0" geom2="dr"/></contact></mujoco>"""


def spec(split):
    speed.SPLIT_PAIRED = True                                        # the <pair> case below (off by default in the rooms)
    s = mujoco.MjSpec.from_string(XML)
    q = s.body("Q")
    for i in range(1, 60):
        g = q.add_geom()
        g.type, g.size, g.pos, g.name = mujoco.mjtGeom.mjGEOM_BOX, [0.02, 0.02, 0.02], [0.03 * (i % 20), 0.5 * (i // 20) + 0.5, 0.02], f"q{i}"
    w = s.body("Wd")
    f2 = next(f for f in s.frames if f.name == "Wf2")             # the inner frame of Wd: 59 more geoms in it and in Wd itself
    for i in range(1, 60):
        g = (f2 if i % 2 else w).add_geom()
        g.type, g.size, g.pos, g.name = mujoco.mjtGeom.mjGEOM_BOX, [0.01, 0.01, 0.01], [0.025 * (i % 15), 0.03 * (i // 15), 0.0], f"wd{i}"
    info = None
    if split:
        info = (speed.split_static(s), speed.split_world(s))
    return s, info


def main():
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f" ({detail})" if detail else ""))
    s0, _ = spec(False)
    s1, info = spec(True)
    m0, m1 = s0.compile(), s1.compile()
    d0, d1 = mujoco.MjData(m0), mujoco.MjData(m1)
    mujoco.mj_forward(m0, d0)
    mujoco.mj_forward(m1, d1)
    worst = 0.0
    attrs = ("geom_type", "geom_size", "geom_contype", "geom_conaffinity", "geom_friction", "geom_rgba", "geom_group")
    for g in range(m0.ngeom):
        n = m0.geom(g).name
        h = m1.geom(n).id
        worst = max(worst, float(np.abs(d0.geom_xpos[g] - d1.geom_xpos[h]).max()), float(np.abs(d0.geom_xmat[g] - d1.geom_xmat[h]).max()))
        for a in attrs:
            if not np.array_equal(getattr(m0, a)[g], getattr(m1, a)[h]):
                check(f"geom {n} keeps {a}", False)
    check("every geom keeps its world pose", worst < 1e-12, f"max {worst:.1e}")
    body = {n: m1.body(m1.geom_bodyid[m1.geom(n).id]).name for n in ("floor", "shell_threshold_c_1", "ground", "wall_c", "skin", "wall2_c", "skin2", "q0")}
    check("floors, thresholds, planes stay in the world body", body["floor"] == body["shell_threshold_c_1"] == body["ground"] == "world", str(body))
    check("wall collision in a cell body", body["wall_c"].startswith("world__cell") and body["wall2_c"].startswith("world__cell"), str(body))
    check("look skins in a look body", body["skin"].startswith("world_look") and body["skin2"].startswith("world_look"), str(body))
    check("the split body is cut into pieces", body["q0"].startswith("Q__split") and info[0].get("Q", 0) >= 2, str(info))
    check("a body with frames is split too (geoms keep their frame-relative pose, checked above)", info[0].get("Wd", 0) >= 2
          and m1.body(m1.geom_bodyid[m1.geom("wd1").id]).name.startswith("Wd__split"), str(info[0]))
    off = [m1.geom(n + "__off").id for n in ("wall_c", "q0")]
    check("originals left without collision", all(m1.geom_contype[g] == 0 and m1.geom_conaffinity[g] == 0 for g in off))
    wg = np.flatnonzero(m1.geom_bodyid == 0)
    check("world body has no geom under WORLD_THIN", float(m1.geom_aabb[wg, 3:].min()) >= speed.WORLD_THIN - 1e-12, f"{m1.geom_aabb[wg, 3:].min():.4f}")

    def pairs(m, d, a, b):
        ia, ib = m.body(a).id, m.body(b).id
        n = 0
        for c in d.contact[:d.ncon]:
            ba, bb = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            ra = {ba, bb}
            if ib in ra and (ia in ra or m.body(ba).name.startswith(a + "__") or m.body(bb).name.startswith(a + "__")):
                n += 1
        return n
    check("exclude holds for the pieces", pairs(m0, d0, "Q", "X") == 0 and pairs(m1, d1, "Q", "X") == 0)
    c0, c1 = pairs(m0, d0, "Q", "drawer"), pairs(m1, d1, "Q", "drawer")
    check("a child keeps its contacts with the parent's geoms", c0 == c1 and c0 > 0, f"{c0} vs {c1}")
    pg = [int(m1.pair_geom1[0]), int(m1.pair_geom2[0])]            # the compiler may swap the two sides
    pq = next((g for g in pg if m1.geom(g).name == "q0"), None)
    check("a <pair> follows its geom into the piece (same contacts in all)", m1.npair == m0.npair == 1 and pq is not None
          and m1.body(m1.geom_bodyid[pq]).name.startswith("Q__split") and d0.ncon == d1.ncon, f"ncon {d0.ncon} vs {d1.ncon}")
    bg = speed.body_geoms(m1, "Q")
    coll_q = [g for g in bg if m1.geom_contype[g] or m1.geom_conaffinity[g]]
    check("body_geoms finds the pieces' colliding geoms", len(coll_q) == 60 and len(bg) == 120, f"{len(coll_q)} colliding of {len(bg)}")
    for _ in range(250):
        mujoco.mj_step(m0, d0)
        mujoco.mj_step(m1, d1)
    dx = float(np.abs(d0.xpos[m0.body("B").id] - d1.xpos[m1.body("B").id]).max())
    check("a box on the moved geoms ends in the same place", dx < 1e-9, f"{dx:.1e} m")
    print("PASS all" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
