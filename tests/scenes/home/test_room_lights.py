"""Every room light of s01..s06 is built, bound to its fixture and lit under lights=all_on, in the home build.

Design rule: every room has one main ceiling light, and with lights=all_on every light is actually on. Failures this guards against: a
main dome built but dark (S05's ceiling_main) or not built at all (a layout without its lamp0 row; tests/scenes/home/test_s01_lights.py).
S05 and S06 give home mode their glow targets without a visual state, and the renderer starts such a target dark
(benchmark/home/rooms.glow_state lights the glows of every lit light). Checks, night, lights=all_on, the whole home and each room
built alone with S01:
- every light of benchmark/<room>/data/lights.json has a light object with power > 0 in the look (room-scoped name: "<room>/<light>",
  S01's own names unprefixed), is bound to a body of the model (the light's parent or a glow target's body) and every glow target
  bound to it starts lit (look state0 emission > 0);
- no look target names a body the model does not have (the renderer's "not found");
- each room's lights.json has exactly one row tagged main, and it is round: tagged shape "round" and its fixture's geoms span the same
  in x and y (within 5 %); warm, 2700-3000 K (one family);
- S02: no wall washer, every downlight straight down; no ceiling hood (body, light or row);
- the porch lantern has a fixture (wall_light_outdoor over the front door), clear of the door and the bell;
- the flush main lamps hang at the ceiling (top within 1 cm of the room's ceiling height) with nothing else in the 30 cm below them;
- local lamps' shades (table, floor and wall lamps, SHADE_TARGETS) glow at an explicit strength of at most
  presets.SHADE_GLOW_MAX (0.4; the S03 pendant's cap is 0.35). The clip itself (< 2 % of a shade's pixels >= 240 at the metered night
  exposure) needs renders and is measured from them (a development tool, not in this repository: masks of the lamp bodies by MuJoCo rays).
- every room's main light is on a wall switch: in the home build with behaviours, a Lamp binding drives the main light
  (or its glow target) from a switch input (rocker .on / push .press_count) that resolves to a joint of the model on a wall switch
  body (switch plate of the room or the shell), not a lamp's own button.
Run: PYTHONPATH=. .venv/bin/python tests/scenes/home/test_room_lights.py [--rooms-alone]"""
import fnmatch
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
import mujoco
import numpy as np

from tests.helpers import Check

ROOMS = ("s01", "s02", "s03", "s04", "s05", "s06")
# lights with no glowing part in the look and no parent body (the light object is the emitter: an LED strip, a cove, a lobe of
# another light's fitting): the fixture body each belongs to, which the build must have. {room: {light: (body, reason)}}
FIXTURE = {
    "s02": {"shelf_light": ("shelf_lo_shelf", "LED under the north-wall shelves"),
            "sideboard_strip": ("display_cab_carcass", "LED strip under the display cabinet")},
    "s05": {"aquarium_light": ("aquarium_tank", "the aquarium's hood light")},
}
# lights with no body by design or with a known gap, each with its reason (reported by the test, not failed)
NO_BODY = {
    "s03": {"cove_living_n": "linear cove in the ceiling (shell.json ceiling.cove): an architectural detail, no body",
            "night_lights": "skirting LED along a route (shell.json fixtures): an architectural strip, no body",
            "night_lights_foyer": "skirting LED along a route (shell.json fixtures): an architectural strip, no body"},
}


# A light's glow targets whose names do not start with the light's name (S05's lamps write their own emission names: LAMP_TARGETS).
# The test binds lights to targets on its own (not with benchmark.home.rooms.glow_targets), so it checks that code too.
GLOW_ALIAS = {"s05": {"bed_wall_light": ("bed_wall_lamp_bulb",), "lamp_bedside_bulb": ("lamp_bedside_glow",)}}
# the glow targets of the local lamps' shades, held at presets.SHADE_GLOW_MAX: {room: (target, ...)}
SHADE_TARGETS = {
    "s01": ("lamp_bedside_bulb", "floor_lamp_bulb"),
    "s03": ("s03/side_lamp_shade", "s03/reading_lamp", "s03/porch_lantern", "s03/balcony_wall"),
    "s04": ("s04/bath_sconce_w", "s04/bath_sconce_e"),
    "s05": ("s05/desk_lamp_bulb", "s05/bed_wall_lamp_bulb", "s05/lamp_bedside_glow"),
    "s06": ("s06/changing_sconce_glow", "s06/floor_lamp_glow", "s06/side_table_lamp_glow"),
}


def glow_targets(room, name, look):
    """Targets a light drives: one holding the light object (dict(light=name)), one named <light> or <light>_<part> that is not
    itself another light, and GLOW_ALIAS (home names "<room>/<light>")."""
    targets = look.get("targets") or {}
    others = {str(L.get("name")) for L in look.get("lights", [])} - {name}
    out = set()
    for k, specs in targets.items():
        specs = specs if isinstance(specs, list) else [specs]
        if any(isinstance(sp, dict) and sp.get("light") == name for sp in specs):
            out.add(k)
        elif (k == name or k.startswith(name + "_")) and k not in others:
            out.add(k)
    pre = name[: name.rfind("/") + 1]
    out |= {pre + k for k in GLOW_ALIAS.get(room, {}).get(name[len(pre):], ()) if pre + k in targets}
    return sorted(out)


def spec(room):
    return json.load(open(os.path.join(ROOT, "benchmark", room, "data", "lights.json"), encoding="utf-8"))["lights"]


def world_aabb(m, d, g):
    c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
    R = d.geom_xmat[g].reshape(3, 3)
    ctr = d.geom_xpos[g] + R @ c
    ext = np.abs(R) @ h
    return ctr - ext, ctr + ext


def check_build(c, tag, H, rooms):
    from benchmark.home.shell import load_home
    m, d, look = H["model"], H["data"], H["look"]
    mujoco.mj_forward(m, d)
    bodies = [m.body(i).name for i in range(m.nbody)]
    bset = set(bodies)

    def has(pat):
        return pat in bset or any(fnmatch.fnmatchcase(b, pat) for b in bodies)
    st = look.get("state0") or {}
    lights = {str(L.get("name")): L for L in look.get("lights", [])}
    bad, per_room, nobody = [], {}, {}
    for r in rooms:
        pre = "" if r == "s01" else f"{r}/"
        n_ok = 0
        for n in spec(r):
            full = pre + n
            L = lights.get(full)
            src = L is not None and float(L.get("power", 0) or 0) > 0 and float(L.get("on", 1.0)) > 0
            tg = glow_targets(r, full, look)
            tbodies = sorted({sp["body"] for k in tg for sp in (look["targets"][k] if isinstance(look["targets"][k], list) else [look["targets"][k]])
                              if isinstance(sp, dict) and sp.get("body")})
            par = L.get("parent") if L else None
            bound = [b for b in ([par] if par else []) + tbodies if has(b)]
            dark = [k for k in tg if float((st.get("emission:" + k, 0.0) if not isinstance(st.get("emission:" + k), (list, tuple)) else st["emission:" + k][0]) or 0.0) <= 0]
            why = []
            if not src:
                why.append("no light object with power > 0")
            fx = FIXTURE.get(r, {}).get(n)
            if fx:                                     # a light with no glowing part of its own: its fixture body (FIXTURE)
                bound += [b for b in [pre + fx[0]] if has(b)]
                if not has(pre + fx[0]):
                    why.append(f"its fixture {pre + fx[0]} (FIXTURE) is not in the model")
            if not bound and n in NO_BODY.get(r, {}):
                nobody[full] = NO_BODY[r][n]
            elif not bound:
                near = []
                if L and L.get("pos") is not None:
                    p = np.asarray(L["pos"], float)
                    dist = np.linalg.norm(d.xpos - p, axis=1)
                    near = [(bodies[i], round(float(dist[i]), 3)) for i in np.argsort(dist)[:4]]
                why.append(f"not bound to a body of the model (parent {par}, glow bodies {tbodies}; nearest bodies {near})")
            if [b for b in ([par] if par else []) + tbodies if not has(b)]:
                why.append(f"names bodies the model lacks: {[b for b in ([par] if par else []) + tbodies if not has(b)]}")
            if dark:
                why.append(f"glow targets dark: {dark}")
            if why:
                bad.append((full, why))
            else:
                n_ok += 1
        per_room[r] = f"{n_ok}/{len(spec(r))}"
    c.ok(f"{tag}: every lights.json light is lit (light object, power > 0), bound to a body and its glows lit", not bad, bad or per_room)
    print(f"  note ({tag}): lights with no body, by design or a known gap: {nobody}")
    miss = sorted({(k, sp["body"]) for k, specs in (look.get("targets") or {}).items()
                   for sp in (specs if isinstance(specs, list) else [specs]) if isinstance(sp, dict) and sp.get("body") and not has(sp["body"])})
    c.ok(f"{tag}: no look target names a body the model lacks (the renderer's 'not found')", not miss, miss[:20])
    home = load_home()
    rep, badm = {}, []
    for r in rooms:
        pre = "" if r == "s01" else f"{r}/"
        mains = [n for n, v in spec(r).items() if v.get("main")]
        if len(mains) != 1:
            badm.append((r, f"{len(mains)} rows tagged main: {mains}"))
            continue
        n = mains[0]
        L = lights.get(pre + n) or {}
        tg = glow_targets(r, pre + n, look)
        bs = [L["parent"]] if L.get("parent") and L["parent"] in bset else []
        bs += [sp["body"] for k in tg for sp in look["targets"][k] if isinstance(sp, dict) and sp.get("body") in bset]
        if not bs:
            badm.append((r, f"main {n}: no fixture body"))
            continue
        b = bodies.index(bs[0])
        gids = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        if not gids:
            badm.append((r, f"main {n}: fixture {bs[0]} has no geoms"))
            continue
        lo = np.min([world_aabb(m, d, g)[0] for g in gids], axis=0)
        hi = np.max([world_aabb(m, d, g)[1] for g in gids], axis=0)
        dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
        round_ = spec(r)[n].get("shape") == "round" and abs(dx - dy) <= 0.05 * max(dx, dy)
        info = dict(light=n, body=bs[0], lm=spec(r)[n].get("lm"), kelvin=spec(r)[n].get("kelvin"), span_xy=[round(dx, 3), round(dy, 3)],
                    top=round(float(hi[2]), 3))
        if not round_:
            badm.append((r, f"main {n} not round: {info}"))
        if not 2700 <= int(spec(r)[n].get("kelvin", 0)) <= 3000:            # one warm family of main lights
            badm.append((r, f"main {n} at {spec(r)[n].get('kelvin')} K, not 2700-3000 K"))
        kind = spec(r)[n].get("kind")
        if kind == "ceiling":                                       # flush lamps: at the ceiling, nothing in the 30 cm below them
            ceil = float(home["rooms"][r].get("ceiling_m", 2.6)) if r in home["rooms"] else 2.6
            info["ceiling"] = ceil
            if r != "s01" and abs(float(hi[2]) - ceil) > 0.01:
                badm.append((r, f"main {n} top {hi[2]:.3f} m, ceiling {ceil} m"))
            cx, cy, rad = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, max(dx, dy) / 2
            clash = set()
            for g in range(m.ngeom):
                gb = m.geom_bodyid[g]
                if gb == b or gb == 0 or m.body_rootid[gb] == m.body_rootid[b] and gb == b:
                    continue
                a0, a1 = world_aabb(m, d, g)
                if a1[2] <= hi[2] - 0.30 or a0[2] >= hi[2] - 0.005:         # below the window or the ceiling slab itself
                    continue
                if a0[0] > cx + rad + 0.02 or a1[0] < cx - rad - 0.02 or a0[1] > cy + rad + 0.02 or a1[1] < cy - rad - 0.02:
                    continue
                clash.add(bodies[gb])
            info["clear_30cm_below"] = not clash
            if clash:
                badm.append((r, f"main {n}: bodies within 30 cm below the lamp: {sorted(clash)[:8]}"))
        rep[r] = info
    c.ok(f"{tag}: each room has exactly one main light, round, warm (2700-3000 K), its fixture at the ceiling with nothing in the 30 cm below",
         not badm, badm or rep)
    if "s02" in rooms:                     # no wall washers; every S02 ceiling spot is an ordinary downlight, straight down
        wash = [n for n in spec("s02") if "wash" in n]
        lr = {str(L.get("name")): L for L in look.get("lights", [])}
        bent = []
        for n, row in spec("s02").items():
            L = lr.get("s02/" + n) or lr.get(n)
            if row.get("kind") == "ceiling" and n.startswith("downlight") and L is not None:
                dv = L.get("dir") or (0, 0, -1)
                if abs(dv[0]) > 1e-6 or abs(dv[1]) > 1e-6 or dv[2] >= 0:
                    bent.append((n, dv))
        dls = sorted(n for n, row in spec("s02").items() if n.startswith("downlight"))
        c.ok(f"{tag}: S02 has no wall washer and all {len(dls)} downlights point straight down", not wash and not bent and "downlight_10" in dls,
             dict(washers=wash, not_down=bent, downlights=dls))
        hood = sorted({b for b in bset if b.startswith(("s02/hood", "hood_"))} | {n for n in spec("s02") if "hood" in n}
                      | {str(L.get("name")) for L in look.get("lights", []) if "hood" in str(L.get("name"))})
        c.ok(f"{tag}: S02 has no ceiling hood: no hood body, light or lights.json row", not hood, hood)
    from roboaide.render import presets
    over, seen = [], {}
    for r in rooms:
        for k in SHADE_TARGETS.get(r, ()):
            specs = (look.get("targets") or {}).get(k)
            if specs is None:
                over.append((k, "no glow target"))
                continue
            for sp in (specs if isinstance(specs, list) else [specs]):
                if not isinstance(sp, dict) or "body" not in sp:
                    continue
                e = sp.get("emit")
                seen.setdefault(k, []).append(e)
                if e is None or float(e) > presets.SHADE_GLOW_MAX + 1e-9:
                    over.append((k, sp.get("object") or sp.get("material"), e))
    c.ok(f"{tag}: local lamp shades glow at an explicit strength <= SHADE_GLOW_MAX ({presets.SHADE_GLOW_MAX})", not over, over or seen)
    if "s03" in rooms and "s03/porch_lantern_housing" in bset:              # the porch light's fixture, clear of the front door
        b = bodies.index("s03/porch_lantern_housing")
        gl = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
        lo = np.min([world_aabb(m, d, g)[0] for g in gl], axis=0); hi = np.max([world_aabb(m, d, g)[1] for g in gl], axis=0)
        hits = set()
        for g in range(m.ngeom):
            gb = m.geom_bodyid[g]
            if gb in (b, 0) or not bodies[gb].startswith(("shell_front_door", "s03/shell_door_bell")):
                continue
            a0, a1 = world_aabb(m, d, g)
            if (a0 < hi - 0.002).all() and (a1 > lo + 0.002).all():
                hits.add(bodies[gb])
        c.ok(f"{tag}: the porch lantern's fixture is on the facade, clear of the front door and the bell", not hits,
             dict(lo=lo.round(3).tolist(), hi=hi.round(3).tolist(), overlaps=sorted(hits)))
    elif "s03" in rooms:
        c.ok(f"{tag}: the porch lantern has its fixture (s03/porch_lantern_housing)", False, "missing")


def _main_switch(c, tag, H):
    """Every room's main light is driven by a Lamp binding whose switch input is a wall switch joint (rocker / push) of the model."""
    m = H["model"]
    worlds = H.get("worlds") or {}
    joints = {m.joint(i).name: i for i in range(m.njnt)}
    bad, found = {}, {}
    for r in ROOMS:
        mains = [n for n, v in spec(r).items() if v.get("main")]
        if len(mains) != 1:
            bad[r] = "no single main"
            continue
        light = mains[0] if r == "s01" else f"{r}/{mains[0]}"
        w = worlds.get(r)
        rows = list(getattr(w, "bindings", None) or []) if w is not None else []
        rows = [b if isinstance(b, dict) else getattr(b, "__dict__", {}) for b in rows]
        by_name = {b.get("name"): b for b in rows}
        lamps = [b for b in rows if b.get("type") == "Lamp" and (b.get("bind") or {}).get("light") in (light, f"{light}_glow")]
        if not lamps:
            bad[r] = f"no Lamp binding drives {light}"
            continue
        srcs = []
        for b in lamps:
            bd = b["bind"]
            for s in (bd.get("switch") or []) + ([bd["button"]] if bd.get("button") else []):
                srcs.append(s)
        ok = []
        for s in srcs:
            n = s.rsplit(".", 1)[0]
            j = (by_name.get(n, {}).get("bind") or {}).get("joint") if n in by_name else n
            if j in joints:
                body = m.body(m.jnt_bodyid[joints[j]]).name
                if re.search(r"(^|/)(shell_)?(sw_|switch|bath_switch)", body) and "lamp" not in body:
                    ok.append(f"{s} -> {j} on {body}")
        if not ok:
            bad[r] = dict(light=light, sources=srcs)
        else:
            found[r] = ok[0]
    c.ok(f"{tag}: every room's main light is on a wall switch (a Lamp binding driven by a switch-plate joint)", not bad, bad or found)


def main():
    c = Check("room_lights")
    from benchmark.home import build as HB
    H = HB.build(time="night", lights="all_on", people=None, behaviours=False)
    check_build(c, "home", H, ROOMS)
    del H
    H = HB.build(time="night", lights="all_on", people=None, behaviours=True)
    _main_switch(c, "home (behaviours)", H)
    if "--rooms-alone" in sys.argv:
        for r in ROOMS[1:]:
            H = HB.build(time="night", lights="all_on", people=None, behaviours=False, rooms=(r,))
            check_build(c, f"s01+{r}", H, ("s01", r))
    return c.done()


if __name__ == "__main__":
    sys.exit(main())
