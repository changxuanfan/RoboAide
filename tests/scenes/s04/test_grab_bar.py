"""S04 grab bar on the landing tile (grab_bar_suction replaces handle_suction_bronze; prepare-shower's contract
@s04.handle_secure = both cups sealed on a valid surface and the bar safe to hold). Bench: the landing tile (one 384 x 150 mm smooth
tile, grout and edge around it) and the bar, bound with load_bearing_aids's SuctionCup x2 + GrabBarState; the landing's surface frame and spec
as in benchmark/s04/bindings.py. Cases: centred on the tile -> sealed, holding, surface_ok; shifted so one cup is over the tile's edge
-> not secure (negative). Receipts: <temp>/roboaide-tests/scenes/s04/grab_bar.json."""
import json
import math
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import numpy as np
from scipy.spatial.transform import Rotation

import roboaide.behaviors.library  # noqa: F401
from benchmark.s04.bindings import LANDING_SURFACE, landing_surface_frame
from roboaide.behaviors import World
from roboaide.behaviors.library import load_bearing_aids
from tests.scenes.s04.devkit import Bench, Placed
from tests.unit.behaviors.rig import Check, build

C = Check("S04 grab bar on the landing tile: seals centred, not over the edge")
R = {}
P = "shower_handle"
Q_BAR = Rotation.from_matrix(np.column_stack([[0, 1, 0], [0, 0, 1], [1, 0, 0]])).as_quat(scalar_first=True)   # asset x -> y, y -> z, z -> +x


class BarBench(Bench):
    def __init__(self, placed, specs, actuator, extra_frames):
        world = "".join(p.xml for p in placed)
        asset = "".join({p.a.name: p.a.asset_xml for p in placed}.values())
        contact = "".join(p.contact for p in placed)
        self.m, self.d = build(world, actuator=actuator, angle="degree", asset=asset, contact=contact)
        frames = {}
        for p in placed:
            frames.update(p.frames)
        frames.update(extra_frames)
        self.w = World(self.m, self.d, specs, frames=frames, fields={})
        self.joint_force, self.point_force = {}, []


def rel(b):
    pb = b.m.body("shower_mount_panel").id
    sR = b.d.xmat[pb].reshape(3, 3) @ Rotation.from_quat(landing_surface_frame()["quat"], scalar_first=True).as_matrix()
    out = {}
    for sd in "lr":
        f = b.fr[f"{P}_cup_{sd}"]
        cb = b.m.body(f["body"]).id
        cp = b.d.xpos[cb] + b.d.xmat[cb].reshape(3, 3) @ np.asarray(f["pos"])
        out[sd] = [round(float(x), 4) for x in sR.T @ (cp - b.d.xpos[pb])]
    return out


def bench(dy):
    panel = Placed("landing_suction_tile", "shower_mount", pos=(0, 0, 1.0))
    bar = Placed("grab_bar_suction", P, pos=(0.0008, dy, 1.0), fixed=False)
    bar.xml = bar.a.body_xml(fixed=False, prefix=P, root_pose={f"{P}_bar": [0.0008, dy, 1.0, *Q_BAR]})
    act = bar.a.meta["actuator"].replace("{P}", P + "_")
    fr = {f"{P}_{k}": dict(v, body=f"{P}_{v['body']}") for k, v in bar.a.meta["frames"].items()}
    fr["shower_mount/face"] = landing_surface_frame()
    specs = load_bearing_aids.bindings_suction_bar(P, surfaces={"landing": "shower_mount/face"}, surface_specs={"landing": LANDING_SURFACE}, name=P)
    b = BarBench([panel, bar], specs, act, fr)
    b.fr = fr
    # put the two cup centres on the tile's centre line (the cups sit below the bar's own origin)
    fc = [b.frame(f"{P}_{fr[f'{P}_cup_{sd}']['body'][len(P) + 1:]}", fr[f"{P}_cup_{sd}"]["pos"]) for sd in "lr"]
    mid = (fc[0] + fc[1]) / 2
    j = b.m.body(f"{P}_bar").jntadr[0]
    a = b.m.jnt_qposadr[j]
    b.d.qpos[a:a + 3] += np.array([0.0008 - mid[0], dy - mid[1], 1.0 - mid[2]])
    import mujoco
    mujoco.mj_forward(b.m, b.d)
    for sd in "lr":
        b.setq(f"{P}_lever_{sd}", math.pi / 2)
    z_start[label_now[0]] = float(b.free_pos(f"{P}_bar")[2])
    bid = b.m.body(f"{P}_bar").id
    mg = float(b.m.body_subtreemass[bid]) * 9.81
    z0 = float(b.d.xipos[bid][2])
    y0 = float(b.d.xipos[bid][1])

    def hold(bb):                                 # a hand: presses the bar to the tile with 12 N and holds it at its height
        v = bb.d.cvel[bid][3:]
        bb.point_force = [(f"{P}_bar", (0.0, 0.0, 0.0), (-12.0, -400.0 * (bb.d.xipos[bid][1] - y0) - 10.0 * v[1],
                                                         mg - 2000.0 * (bb.d.xipos[bid][2] - z0) - 40.0 * v[2]))]
    R.setdefault("rel_t0", {})[label_now[0]] = rel(b)
    b.run(0.3, each=hold)
    R.setdefault("rel_press", {})[label_now[0]] = rel(b)
    for sd in "lr":
        b.setq(f"{P}_lever_{sd}", 0.0)
    b.run(0.6, each=hold)
    b.release()
    b.run(1.5)                                   # let go: the bar must hang on its cups
    return b


z_start, label_now = {}, [None]
for label, dy in (("centred", 0.0), ("over_edge", 0.06)):
    label_now[0] = label
    b = bench(dy)
    R[label] = {k: b.obs(f"{P}.{k}") for k in ("left_sealed", "right_sealed", "holding", "surface_ok")}
    R[label]["cups"] = {sd: {k: b.obs(f"{P}_cup_{sd}.{k}") for k in ("on_surface", "surface_kind", "lever_down", "vacuum", "last_fail")} for sd in "lr"}
    pb = b.m.body("shower_mount_panel").id
    sR = b.d.xmat[pb].reshape(3, 3) @ Rotation.from_quat(landing_surface_frame()["quat"], scalar_first=True).as_matrix()
    sp = b.d.xpos[pb]
    dbg = {}
    for sd in "lr":
        f = b.fr[f"{P}_cup_{sd}"]
        cb = b.m.body(f["body"]).id
        cp = b.d.xpos[cb] + b.d.xmat[cb].reshape(3, 3) @ np.asarray(f["pos"])
        dbg[sd] = [round(float(x), 4) for x in sR.T @ (cp - sp)]
    R[label]["rel_on_surface"] = dbg
    R[label]["cup_world"] = {sd: [round(float(x), 4) for x in b.d.xpos[b.m.body(f"{P}_cup_{sd}").id]] for sd in "lr"}
    R[label]["panel_world"] = [round(float(x), 4) for x in b.d.xpos[b.m.body("shower_mount_panel").id]]
    R[label]["bar_drop_mm"] = round(1000 * (z_start[label] - b.free_pos(f"{P}_bar")[2]), 1)
R["centred"]["secure"] = bool(R["centred"]["holding"] and R["centred"]["surface_ok"])
R["over_edge"]["secure"] = bool(R["over_edge"]["holding"] and R["over_edge"]["surface_ok"])
C.ok("centred on the tile: both cups sealed, holding, surface ok (secure), bar still on the wall", R["centred"]["secure"] and R["centred"]["bar_drop_mm"] < 5, str(R["centred"]))
C.ok("negative: bar 60 mm off-centre, one cup's seal over the tile's edge: that cup reads 'edge', the bar is not secure",
     not R["over_edge"]["secure"] and "edge" in (R["over_edge"]["cups"]["l"]["surface_kind"], R["over_edge"]["cups"]["r"]["surface_kind"]), str(R["over_edge"]["cups"]))
AFFORDANCE = os.path.join(tempfile.gettempdir(), "roboaide-tests", "s04")
os.makedirs(AFFORDANCE, exist_ok=True)
json.dump(R, open(os.path.join(AFFORDANCE, "grab_bar.json"), "w"), indent=1, default=str)
C.done()
