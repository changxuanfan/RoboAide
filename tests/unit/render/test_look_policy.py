"""Home-wide look decisions: one sun direction for every room and the home (presets.SUN_DIR, applied
by the renderer client through presets.home_sun), and the AgX "Base Contrast" look as the renderer default.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_look_policy.py"""
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from roboaide.render import presets as P
from tests.helpers import Check

C = Check("home-wide look")
d = P.SUN_DIR
el = math.degrees(math.asin(-d[2] / math.hypot(*d)))
az = math.degrees(math.atan2(-d[0], -d[1])) % 360          # where the sun stands, from +y (north) towards +x (east)
C.ok("SUN_DIR: a morning sun from the north-east, azimuth 55°, elevation 25° (±1°)", abs(az - 55) < 1 and abs(el - 25) < 1, f"az {az:.1f}° el {el:.1f}°")
room = dict(sun=dict(dir=(0.35, 0.80, -0.48), strength=4.0, color=(1.0, 0.93, 0.82)), exposure=0.8)
out = P.home_sun(room)
C.ok("home_sun: a room's own sun takes SUN_DIR and keeps its strength and colour",
     out["sun"]["dir"] == P.SUN_DIR and out["sun"]["strength"] == 4.0 and out["sun"]["color"] == (1.0, 0.93, 0.82))
C.ok("home_sun does not change the caller's look", room["sun"]["dir"] == (0.35, 0.80, -0.48))
C.ok("home_sun: a look without a sun (night) or a removed sun (None) is left alone",
     P.home_sun(dict(exposure=3.5)) == dict(exposure=3.5) and P.home_sun(dict(sun=None))["sun"] is None)
day = dict(lights=[])
P._day(day)
C.ok("presets' day look uses SUN_DIR", day["sun"]["dir"] == P.SUN_DIR)
src = open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read()
m = re.search(r'view="AgX", look="([^"]+)"', src)
C.ok("renderer default view: AgX, look 'AgX - Base Contrast'", m is not None and m.group(1) == "AgX - Base Contrast", m.group(1) if m else "")
cl = open(os.path.join(ROOT, "roboaide", "render", "blender.py")).read()
C.ok("the renderer client applies home_sun to the first look and to set_look", cl.count("_home_sun(") >= 3)
sys.exit(1 if C.fail else 0)
