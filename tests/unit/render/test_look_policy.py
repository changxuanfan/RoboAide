"""Home-wide look decisions: one site, date and time for the sun of every room and the home (presets.sun_position / sun_dir,
applied with the physical daylight by the renderer client through presets.daylight), the fixed review exposures, and the AgX
"Base Contrast" look as the renderer default.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_look_policy.py"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from roboaide.render import presets
from tests.helpers import Check

C = Check("home-wide look")
az, el = presets.sun_position()
C.ok("sun_position: 45 N, day 110, 09:00 solar time: azimuth 117.0°, elevation 38.9° (±0.1°)", abs(az - 116.96) < 0.1 and abs(el - 38.91) < 0.1, f"az {az:.2f}° el {el:.2f}°")
d = presets.sun_dir()
C.ok("sun_dir: the light travels away from the sun (down, towards +x / -y with the balcony at +y facing south)", d[2] < 0 and d[0] > 0 and d[1] < 0, str(d))
room = dict(sun=dict(dir=(0.35, 0.80, -0.48), strength=4.0, color=(1.0, 0.93, 0.82)), exposure=0.8)
out = presets.daylight(room)
C.ok("daylight: a room's own sun takes the site's direction and the daylight's direct normal level",
     tuple(out["sun"]["dir"]) == tuple(presets.sun_dir()) and abs(out["sun"]["strength"] * presets.LM_PER_W * (0.2126 + 0.7152 * 0.93 + 0.0722 * 0.87)
                                                                 - presets.DAYLIGHT["direct_normal_lx"]) < 1.0)
C.ok("daylight does not change the caller's look", room["sun"]["dir"] == (0.35, 0.80, -0.48))
C.ok("daylight: a look without a sun (evening, night) is left alone", presets.daylight(dict(exposure=3.5)) == dict(exposure=3.5))
day = dict(lights=[])
presets._day(day)
C.ok("presets' day look uses the site's sun", tuple(day["sun"]["dir"]) == tuple(presets.sun_dir()))
C.ok("review cameras: one fixed exposure by day and one after dark", set(presets.REVIEW_EXPOSURE) == {"day", "after_dark"})
src = open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read()
m = re.search(r'view="AgX", look="([^"]+)"', src)
C.ok("renderer default view: AgX, look 'AgX - Base Contrast'", m is not None and m.group(1) == "AgX - Base Contrast", m.group(1) if m else "")
cl = open(os.path.join(ROOT, "roboaide", "render", "blender.py")).read()
C.ok("the renderer client applies daylight to the first look and to set_look", cl.count("_daylight(") >= 3)
sys.exit(1 if C.fail else 0)
