"""S06 diaper-pail prototype (task cards diaper-into-pail, changing-assist, empty-diaper-pail; function spec diaper_pail.pedal_lid,
lid_hinge, fill_count, liner_region, liner_drawstring). Lighter lid (20-25 N past 60 deg) and the drawstring liner."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06.devices import diaper_pail
from tests.scenes.s06.devkit import Bench
from tests.unit.behaviors.rig import Check

C = Check("S06 diaper-pail prototype")
ITEMS = ["d0", "d1"]


def bench():
    specs, frames = diaper_pail.bindings("pail", items=ITEMS)
    extra = diaper_pail.diaper_xml("d0", (0.5, 0.0, 0.03)) + diaper_pail.diaper_xml("d1", (0.5, 0.3, 0.03))
    w, a, c = diaper_pail.parts("pail")
    b = Bench(w + extra, specs, frames, asset=a, contact=c, equality=diaper_pail.equality("pail"))
    b.run(0.5)
    return b


def foot(b, force, seconds):
    """A foot pressing straight down on the pedal plate."""
    def each(bb):
        bb.point_force = [("pail_pedal_body", (0.0, -0.195, 0.051), (0, 0, -force))]
    b.run(seconds, each)
    b.point_force = []


b = bench()
base0 = b.d.xpos[b.m.body("pail_bin").id].copy()
C.ok("at rest: lid shut on its gasket, sealed, empty", b.obs("pail.sealed") and b.obs("pail.count") == 0, f"lid {b.obs('pail.lid_deg'):.2f} deg")
foot(b, 30.0, 1.0)
C.ok("a 30 N foot on the pedal opens the lid to >= 60 deg (lid = 3.2 x pedal)", b.obs("pail.lid_deg") >= 60 and not b.obs("pail.sealed"),
     f"lid {b.obs('pail.lid_deg'):.1f} deg, pedal {b.obs('pail.pedal_deg'):.1f} deg")
moved = float(np.linalg.norm(b.d.xpos[b.m.body("pail_bin").id] - base0))
C.ok("the pail stays put on its rubber feet while pedalled (<= 5 mm)", moved <= 0.005, f"{1000 * moved:.1f} mm")


def hold_and_drop(bb):
    bb.point_force = [("pail_pedal_body", (0.0, -0.195, 0.051), (0, 0, -30.0))]


b.teleport("d0", (0.0, 0.0, 0.70))
b.run(1.5, hold_and_drop)
b.point_force = []
C.ok("a diaper dropped through the open lid lands inside: count 1", b.obs("pail.count") == 1)
b.run(2.0)
C.ok("pedal released: the lid falls shut on the gasket within 2 s: sealed", b.obs("pail.sealed"), f"lid {b.obs('pail.lid_deg'):.2f} deg")
C.ok("open time reset once sealed", b.obs("pail.open_s") == 0.0)

# ---- failure cases
b.teleport("d1", (0.0, -0.05, 0.60))
b.run(2.0)
C.ok("negative: a diaper dropped on the shut lid stays outside (count still 1), lid stays sealed", b.obs("pail.count") == 1 and b.obs("pail.sealed"))
b = bench()
foot(b, 10.0, 1.5)
C.ok("negative: a 10 N tap on the pedal does not open the lid past 30 deg", b.obs("pail.lid_deg") < 30.0, f"{b.obs('pail.lid_deg'):.1f} deg")
b = bench()
foot(b, 30.0, 0.5)
b.run(0.0)
held = 0.0
def each(bb):
    bb.point_force = [("pail_pedal_body", (0.0, -0.195, 0.051), (0, 0, -30.0))]
b.run(5.0, each)
b.point_force = []
C.ok("open time counts while the lid is held open (the open-lid state is readable)", b.obs("pail.open_s") >= 4.0, f"{b.obs('pail.open_s'):.1f} s")
need = None
for f in [float(x) for x in range(14, 31)]:
    bb = bench()
    foot(bb, f, 1.0)
    if bb.obs("pail.lid_deg") >= 60:
        need = f
        break
C.ok("the least steady foot force that opens the lid past 60 deg is 20-25 N (design target; lid 0.32 kg)", need is not None and 20 <= need <= 25,
     f"{need} N")
# ---- the drawstring liner (task card empty-diaper-pail; function spec liner_drawstring, liner_region)
b = bench()
C.ok("liner stands in the bin, empty, drawstring open", b.obs("pail.liner_in") and b.obs("pail.liner_count") == 0 and not b.obs("pail.liner_cinched"))
b.run(1.0, hold_and_drop)                                   # pedal down first, then drop
b.teleport("d0", (0.0, -0.03, 0.70))
b.teleport("d1", (0.02, -0.02, 0.85))
b.run(1.5, hold_and_drop)
b.point_force = []
b.run(1.0)
C.ok("two diapers dropped through the open lid land in the liner (liner count 2, bin count 2)", b.obs("pail.liner_count") == 2 and b.obs("pail.count") == 2,
     f"liner {b.obs('pail.liner_count')}, bin {b.obs('pail.count')}")
# open the lid and hold it, pull the drawstring 9 cm (a hand on the loop), let go: it stays cinched
b.joint_force = {"pail_liner_tie": 3.0}
b.run(1.0, hold_and_drop)
b.joint_force = {}
b.run(0.5, hold_and_drop)
C.ok("drawstring pulled up: the liner reads cinched and stays so when let go (friction holds the string)", b.obs("pail.liner_cinched"),
     f"tie {1000 * b.j('pail_liner_tie'):.0f} mm")
# lift the liner out by its hem (a hand at the tie loop, 25 N up, guided), the pedal still held
lid_hold = True


# swing the lid open by hand past the linkage (a hand under the lid front, 1.5 N m), let the pedal go: the lid rests open
b.joint_force = {"pail_lid": 1.5}
b.run(1.2, hold_and_drop)
b.point_force = []
b.run(0.8)
b.joint_force = {}
b.run(1.0)
C.ok("bag change: a hand swings the lid past the pedal linkage (released) and it rests open over-centre (>= 90 deg)",
     b.obs("pail.lid_deg") >= 90 and not b.obs("pail.linked"), f"lid {b.obs('pail.lid_deg'):.1f} deg, linked {b.obs('pail.linked')}")


_lift0 = []


def lift(bb):                                   # the hand raises its target to 0.75 m over 1.5 s (a step to 0.75 m flung the liner to 1.4 m)
    lb = bb.m.body("pail_liner").id
    zc = bb.d.xpos[lb][2]
    vz = bb.d.cvel[lb][5]
    if not _lift0:
        _lift0.extend((bb.d.time, zc))
    t0, z0 = _lift0
    target = z0 + (0.75 - z0) * min((bb.d.time - t0) / 1.5, 1.0)
    f = 0.35 * 9.81 + 40.0 * (target - zc) - 9.0 * vz           # 9 N s/m: about critical damping of the liner with both diapers
    bb.point_force = [("pail_liner", bb.d.xipos[lb].copy(), (0.0, 0.0, max(0.0, f)))]      # straight up: the lid is out of the way


b.run(3.0, lift)
C.ok("lifted 0.7 m: the liner is out of the bin, both diapers still in it, the bin reads empty",
     not b.obs("pail.liner_in") and b.obs("pail.liner_count") == 2 and b.obs("pail.count") == 0,
     f"liner {b.obs('pail.liner_count')}, bin {b.obs('pail.count')}, liner z {b.d.xpos[b.m.body('pail_liner').id][2]:.2f} m")
b.point_force = []
b.joint_force = {"pail_lid": -1.2}
b.run(1.5)
b.joint_force = {}
b.run(1.0)
C.ok("lid pushed shut by hand: sealed and the pedal linkage engaged again", b.obs("pail.sealed") and b.obs("pail.linked"), f"lid {b.obs('pail.lid_deg'):.1f} deg")
foot(b, 30.0, 1.0)
C.ok("after the bag change the pedal opens the lid again (>= 60 deg)", b.obs("pail.lid_deg") >= 60, f"{b.obs('pail.lid_deg'):.1f} deg")
# negative: a short tug (2 cm) does not cinch the liner
b = bench()


def tug(bb):                                                    # 0.9 N on the loop until it has come 2 cm, then the hand lets go
    bb.joint_force = {"pail_liner_tie": 0.9} if bb.j("pail_liner_tie") < 0.02 else {}


b.run(0.6, tug)
b.joint_force = {}
b.run(0.5)
C.ok("negative: a short tug on the drawstring (2 cm, then let go) leaves it where it was pulled, not cinched",
     not b.obs("pail.liner_cinched") and b.j("pail_liner_tie") < 0.04, f"tie {1000 * b.j('pail_liner_tie'):.0f} mm")

print(f"{'ok' if C.fail == 0 else 'FAILED'}: {C.fail} failed")
sys.exit(1 if C.fail else 0)
