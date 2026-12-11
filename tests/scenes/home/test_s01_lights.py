"""Every S01 room light has its fixture in the home build.

benchmark/s01/data/lights.json lists S01's lights; roboaide/render/presets.py hangs each light object on a fixture body
(S01_LAMP_LIGHTS parent) and glows a part of it (S01_TARGETS body). An earlier S01 decor change regenerated
benchmark/s01/data/layout.json without the `lamp0` row (the ceiling_lamp_flush of ceiling_main, 4800 lm), so the home build had no
lamp0_lamp body: the main ceiling lamp was neither drawn nor lit and every render said "ceiling_main (the object named in the table
was not found)". Checks (home build with S01 only, night):
- every lights.json light that S01's look tables bind to a body has that body (light parent and glow targets) in the model;
- the restored lamp0 hangs at the layout's spot under the ceiling (x 0.1, y -0.9, top at 2.60 m).
Run: PYTHONPATH=. .venv/bin/python tests/scenes/home/test_s01_lights.py"""
import fnmatch
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import mujoco

from tests.helpers import Check


def main():
    c = Check("s01_lights")
    from benchmark.home import build as HB
    from roboaide.render import presets
    lights = json.load(open(os.path.join(ROOT, "benchmark", "s01", "data", "lights.json")))["lights"]
    H = HB.build(time="night", people=None, behaviours=False, rooms=("s01",))
    m, d = H["model"], H["data"]
    mujoco.mj_forward(m, d)
    bodies = [m.body(i).name for i in range(m.nbody)]

    def has(pattern):
        return any(fnmatch.fnmatchcase(b, pattern) for b in bodies)
    parents = {L["name"]: L.get("parent") for L in presets.S01_LAMP_LIGHTS}
    need, missing = {}, []
    for name in lights:
        want = [parents[name]] if parents.get(name) else []
        for key, rows in presets.S01_TARGETS.items():
            if any(r.get("light") == name for r in rows):
                want += [r["body"] for r in rows if r.get("body")]
        if want:
            need[name] = sorted(set(want))
            missing += [(name, b) for b in need[name] if not has(b)]
    c.ok("every S01 light bound to a body in the look tables has that body in the home build", not missing and len(need) >= 5,
         missing or {k: v for k, v in need.items()})
    c.ok("ceiling_main (4800 lm) hangs on lamp0_lamp", "lamp0_lamp" in bodies and need.get("ceiling_main") == ["lamp0_lamp"],
         need.get("ceiling_main"))
    if "lamp0_lamp" not in bodies:
        return c.done()
    b = bodies.index("lamp0_lamp")

    def under(i):                                    # lamp0_lamp or one of its child bodies
        while i > 0:
            if i == b:
                return True
            i = m.body_parentid[i]
        return False
    gids = [g for g in range(m.ngeom) if under(m.geom_bodyid[g])]
    x, y, z = (float(v) for v in d.xpos[b])
    low = min(float(d.geom_xpos[g][2]) for g in gids) if gids else None
    c.ok("lamp0 at the layout's spot under the ceiling (x 0.1, y -0.9 within 2 cm; body at 2.45-2.62 m; its geoms' centres below the "
         "2.60 m ceiling)", abs(x - 0.1) < 0.02 and abs(y + 0.9) < 0.02 and 2.45 < z < 2.62 and bool(gids) and low < 2.60,
         dict(x=round(x, 4), y=round(y, 4), z=round(z, 4), ngeom=len(gids), lowest_geom_centre=low and round(low, 4)))
    # with lamp0 missing, s01_look kept the scene's own fallback ceiling lights (room.py: 0.3 m squares of 55 W / 40 W, no
    # parent, ~6x the calibrated lamp), and S01 was lit and metered by them. With lamp0 present every S01 light must be one of
    # S01_LAMP_LIGHTS (parented, calibrated) or an outdoor/sky light, and ceiling_main must carry the calibrated power
    look = H["look"]
    mine = {L["name"] for L in presets.S01_LAMP_LIGHTS}
    outdoor = {"sky_portal"} | {L["name"] for L in presets.NIGHT_STREET_LAMPS}
    s01 = [L for L in look.get("lights", []) if "/" not in str(L.get("name", "")) and L.get("name") not in outdoor]
    fallback = [dict(name=L.get("name"), power=L.get("power"), parent=L.get("parent")) for L in s01
                if L.get("name") not in mine or not L.get("parent")]
    cm = [L for L in s01 if L.get("name") == "ceiling_main"]
    ok_cm = len(cm) == 1 and cm[0].get("parent") == "lamp0_lamp" and abs(cm[0]["power"] - presets.lamp_power("ceiling_main")) < 1e-6
    c.ok("no fallback light in S01 when lamp0 is present: every S01 light is a calibrated lamp light on its body, ceiling_main once at "
         "lamp_power", not fallback and ok_cm, fallback or [dict(power=round(L["power"], 3), parent=L.get("parent")) for L in cm])
    return c.done()


if __name__ == "__main__":
    sys.exit(main())
