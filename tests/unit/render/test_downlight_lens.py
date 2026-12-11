"""Kit downlights seen lit: the shared lens glow rule (presets.lens_emit / downlight_lens), S01's lens targets
on it, and the render-side ceiling cut-out for recessed fittings (export passes kit.cutout_mm, the worker opens the ceiling).
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_downlight_lens.py"""
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from roboaide.render import presets as P
from tests.helpers import Check

C = Check("downlight lens")
lm, d = 900.0, P.DOWNLIGHT_LENS_D
L = lm / (math.pi * math.pi * (d / 2) ** 2)                     # cd/m2 of a 42.8 mm disc giving 900 lm (Lambertian)
C.ok("lens_emit = lumens over the lens disc, L / 683 / Y (4000 K: Y = 1)", abs(P.lens_emit(lm, 4000) - L / 683.0) < 1e-6 * L, round(P.lens_emit(lm, 4000), 2))
C.ok("lens_emit follows the lumens (twice the lumens, twice the strength) and is not held at GLOW_MAX",
     abs(P.lens_emit(2 * lm, 4000) - 2 * P.lens_emit(lm, 4000)) < 1e-9 and P.lens_emit(lm, 4000) > P.GLOW_MAX)
t = P.downlight_lens("downlight_w_trim", 1500, 4000)
C.ok("downlight_lens: a look-only target (visible to camera and reflections, lights nothing) on the lens, CCT colour",
     t["body"] == "downlight_w_trim" and t["object"] == "lens*" and t["look_only"] is True and t["color"] == tuple(P.CCT_RGB[4000])
     and abs(t["emit"] - P.lens_emit(1500, 4000)) < 0.01, t)
tg = P._lamp_targets()
lens = {n: sp for n, specs in tg.items() for sp in specs if str(sp.get("object", "")).startswith("lens")}
C.ok("S01's downlight lenses take the rule (emit from the lamp's lumens, no 'glow' key left over)",
     lens and all(sp.get("look_only") is True and "glow" not in sp and abs(sp["emit"] - P.lens_emit(P.lamp_lumens(n), P.LAMPS[n]["cct"])) < 0.01
                  for n, sp in lens.items()), {n: sp["emit"] for n, sp in lens.items()})
meta = json.load(open(os.path.join(P.__file__.rsplit("/roboaide/", 1)[0], "assets", "objects", "downlight", "object.json"))) \
    if os.path.isfile(os.path.join(P.__file__.rsplit("/roboaide/", 1)[0], "assets", "objects", "downlight", "object.json")) else None
if meta is not None:
    C.ok("the kit downlight describes its cut-out (kit.mount ceiling, kit.cutout_mm), which export passes on as ceiling_cutout",
         (meta.get("kit") or {}).get("mount") == "ceiling" and (meta.get("kit") or {}).get("cutout_mm") == 75)
src = open(os.path.join(ROOT, "roboaide", "render", "export.py")).read()
wk = open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read()
C.ok("export passes recessed fittings' cut-outs; the worker opens the ceiling over them once, render only",
     'a["ceiling_cutout"]' in src and "def ceiling_cutouts" in wk and "CUTOUTS_DONE[0] = True" in wk)
C.done()
