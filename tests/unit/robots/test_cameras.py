"""The cameras of the four robots against the camera table (roboaide/robots/cameras.py): every stream is in the model with its
device's field of view and proportions, one device has one set of numbers on every robot, the depth lens of a D435 sits beside its
colour lens, and each wrist camera this project adds keeps the conditions its mount was chosen by. Robots alone, no room.
Run: .venv/bin/python tests/unit/robots/test_cameras.py [robot ...]"""
import itertools
import sys

import mujoco
import numpy as np

from roboaide.robots import cameras, interface, tool_layer
from roboaide.robots.hands import hand_layout
from tests.helpers import Check

P = tool_layer.PREFIX
c = Check("cameras")
cam_id = lambda m, n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, P + n)

d435 = {r: [x for x in tool_layer.DEPTH_CAMERAS[r].values() if "D435" in x[4]] for r in cameras.ROBOTS}
c.ok("one device, one set of numbers: the D435 family has the same depth size, range and field of view on the three robots that carry it; the D405 on all four",
     len({x[:4] + (x[5],) for v in d435.values() for x in v}) == 1 and sum(bool(v) for v in d435.values()) == 3
     and len({x[:4] + (x[5],) for r in cameras.ROBOTS for x in tool_layer.DEPTH_CAMERAS[r].values() if "D405" in x[4]}) == 1
     and all(any("D405" in x[4] for x in tool_layer.DEPTH_CAMERAS[r].values()) for r in cameras.ROBOTS), {r: [x[:4] for x in v] for r, v in d435.items()})
dv = {k: v["depth"] for k, v in cameras.DEVICES.items() if v.get("depth")}
c.ok("depth error: each device's error at the distance its maker gives matches the maker's figure (rms: D435 2 % at 2 m, D405 1 % at 0.5 m, Astra 3 mm at 1 m); no device has a farthest distance "
     "(a small disparity is still a value: the maker's range is where the device is good); the nearest distance is the maker's figure for the depth size given out (424 x 240: D435 105 mm, D405 40 mm; Astra 0.4 m at 320 x 240)",
     abs(dv["d435"]["rms_per_m2"] * 4 - 0.04) < 1e-9 and abs(dv["d405"]["rms_per_m2"] * 0.25 - 0.005) < 1e-9 and abs(dv["astra_s"]["rms_per_m2"] - 0.003) < 1e-9
     and not any("farthest_m" in v for v in dv.values()) and all(x[3] == cameras.RAY_LENGTH_M >= 50 for r in cameras.ROBOTS for x in tool_layer.DEPTH_CAMERAS[r].values())
     and (dv["d435"]["nearest_m"], dv["d405"]["nearest_m"], dv["astra_s"]["nearest_m"]) == (0.105, 0.040, 0.4)
     and dv["d435"]["given"] == dv["d405"]["given"] == (424, 240) and dv["astra_s"]["given"] == (320, 240), {k: (v["nearest_m"], v["rms_per_m2"]) for k, v in dv.items()})
from roboaide.harness import observe

c.ok("one picture size: the size of the observation condition is the camera table's (long side and a 16:9 camera's height), that of the robot's view preset (presets.AGENT: 854 x 480), JPEG quality 85",
     observe.SIZES["camera"] == cameras.DEFAULT_COLOUR_SIZE == (854, 480) and observe.JPEG_QUALITY == 85, (observe.SIZES, cameras.DEFAULT_COLOUR_SIZE))
c.ok("every robot has a colour and a depth camera at the head and at each hand",
     all(sum(1 for x in cameras.ROBOTS[r] if "wrist" in x["where"] or "gripper" in x["where"]) == (1 if r == "stretch3" else 2)
         and all(x.get("depth") for x in cameras.ROBOTS[r] if "wrist" in x["where"] or "gripper" in x["where"])
         and any(x.get("depth") and ("head" in x["where"] or "torso" in x["where"]) for x in cameras.ROBOTS[r]) for r in cameras.ROBOTS))

for name in (sys.argv[1:] or interface.NAMES):
    m, d, rob = interface.build_lineup_empty(name)
    L = tool_layer.LineupLayer(rob)
    rows = cameras.ROBOTS[name]
    bad = []
    for x in rows:
        dev = cameras.DEVICES[x["device"]]
        for stream in ("colour", "depth"):
            n = x.get(stream)
            if not n or not dev.get(stream):
                continue
            ci = cam_id(m, n)
            if ci < 0:
                bad.append((n, "not in the model")); continue
            if stream == "colour" or x["depth"] != x["colour"]:
                if abs(float(m.cam_fovy[ci]) - dev[stream]["fov_deg"][1]) > 1e-9:
                    bad.append((n, "fovy", float(m.cam_fovy[ci])))
            w, h = (L.colour_size(n) if stream == "colour" else tool_layer.DEPTH_CAMERAS[name][n][:2])
            nw, nh = dev[stream]["native"]
            if (abs(w / h - nw / nh) > 0.005 or max(w, h) != cameras.COLOUR_LONG_SIDE) if stream == "colour" else (w, h) != tuple(dev["depth"]["given"]):
                bad.append((n, "size", (w, h)))
            hf = dev[stream]["fov_deg"][0]
            if hf is not None:                              # square pixels: the horizontal field of view follows from the vertical one and the proportions
                got = 2 * np.degrees(np.arctan(np.tan(np.radians(dev[stream]["fov_deg"][1]) / 2) * w / h))
                if abs(got - hf) > 3.5:
                    bad.append((n, "horizontal field of view", round(float(got), 1), hf))
    c.ok(f"{name}: every stream of the table is a camera of the model with its device's vertical field of view, the device's proportions, and a horizontal field of view within 3.5 deg of the maker's",
         not bad, bad or [(x["colour"], x.get("depth")) for x in rows])
    # a hand camera's picture is turned to the quarter turn nearest to upright, whatever the arm does; a head camera's turn is fixed
    rng = np.random.default_rng(7)
    q_keep, worst, seen_turns, agree, fixed_ok = d.qpos.copy(), 0.0, set(), True, True
    hinge = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]]
    for trial in range(60):
        for j in hinge:
            lo_, hi_ = m.jnt_range[j]
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo_, hi_)
        mujoco.mj_forward(m, d)
        Rb = d.xmat[rob.base_body].reshape(3, 3)
        for x in rows:
            ci = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, tool_layer.PREFIX + x["colour"])
            k, tilt = L.picture_orientation(x["colour"])
            Rc = d.cam_xmat[ci].reshape(3, 3)
            ref = Rb[:, 0] if abs(Rc[2, 2]) > np.cos(np.radians(25.0)) else np.array([0.0, 0.0, 1.0])
            Rt = Rb @ np.array(L._cam_T(x["colour"]))[:3, :3]                 # the camera of the picture as given, from the pose the tool reports
            up, right = float(ref @ Rt[:, 1]), float(ref @ Rt[:, 0])
            agree = agree and abs(np.degrees(np.arctan2(right, up)) - tilt) < 0.11 and (not x.get("depth") or L.picture_orientation(x["depth"]) == (k, tilt))
            if x.get("hand"):
                worst, _ = max(worst, abs(tilt)), seen_turns.add(k)
            else:
                fixed_ok = fixed_ok and k == x.get("turns", 0)
    d.qpos[:] = q_keep
    mujoco.mj_forward(m, d)
    c.ok(f"{name}: over 60 random postures a hand camera's picture is turned so that 'up' (against gravity; the robot's forward direction when the camera looks within 25 deg of straight down or up) is "
         "never more than 45 deg from the picture's top, all four quarter turns occur, the reported tilt is the one the reported camera pose gives, colour and depth of one camera are turned alike, "
         "and a camera that does not move with a hand keeps its fixed turn", worst <= 45.05 and (seen_turns == {0, 1, 2, 3}) and agree and fixed_ok, dict(worst_tilt_deg=round(worst, 1), turns=sorted(seen_turns), agree=agree, fixed=fixed_ok))
    text = L._camera_text()
    c.ok(f"{name}: the manual names every stream, says which cameras this benchmark added, and gives each depth camera's nearest distance and error and says that there is no farthest distance",
         all(x["colour"] in text and (not x.get("depth") or x["depth"] in text) for x in rows) and text.count("added by this benchmark") == sum(x["origin"] == "project" for x in rows)
         and all(f"from {cameras.DEVICES[x['device']]['depth']['nearest_m']:g} m, no farthest distance (rms error {cameras.DEVICES[x['device']]['depth']['rms_per_m2']:g} m x distance^2)" in text
                 for x in rows if x.get("depth")), text[:200])
    # the depth lens of a D435 beside its colour lens
    for x in rows:
        off = cameras.DEVICES[x["device"]].get("colour_from_depth_m")
        if x.get("depth") and x["depth"] != x["colour"] and off is not None:
            a, b = cam_id(m, x["colour"]), cam_id(m, x["depth"])
            sep = d.cam_xpos[b] - d.cam_xpos[a]
            right = d.cam_xmat[a].reshape(3, 3)[:, 0]
            parallel = float(d.cam_xmat[a].reshape(3, 3)[:, 2] @ d.cam_xmat[b].reshape(3, 3)[:, 2])
            if x["origin"] == "robot maker" and name == "stretch3":          # from the Menagerie model, not set here: reported, and bounded
                c.ok(f"{name}: {x['colour']} and {x['depth']} look the same way and are at most 30 mm apart (positions from the Menagerie model)",
                     parallel > 0.999 and np.linalg.norm(sep) <= 0.030, (np.round(sep * 1000, 1).tolist(), round(parallel, 5)))
            else:
                c.ok(f"{name}: the depth lens of {x['colour']} is {off * 1000:g} mm to the right of the colour lens (zero for a D405), looking the same way",
                     parallel > 0.999999 and abs(float(sep @ right) - off) < 1e-6 and np.linalg.norm(sep - right * off) < 1e-6, (np.round(sep * 1000, 2).tolist(), round(parallel, 6)))
    # wrist cameras this project adds: the conditions of the mount
    dirs = [np.array(v, float) / np.linalg.norm(v) for v in itertools.product((-1, 0, 1), repeat=3) if any(v)]
    gid = np.zeros(1, np.int32)
    for x in rows:
        mt = x.get("mount")
        if not mt:
            continue
        side = "left" if "left" in x["colour"] else "right"
        root, pads, _ = hand_layout(name, side)
        rb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, P + root)
        below = lambda b: b == rb or (b > 0 and below(int(m.body_parentid[b])))
        cb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, P + x["colour"].replace("_rgb", "") + "_cam")
        ci = cam_id(m, x["colour"])
        fj = [j for j in range(m.njnt) if below(int(m.jnt_bodyid[j])) and m.jnt_bodyid[j] != rb]
        wj = [j for j in range(m.njnt) if m.jnt_bodyid[j] == rb][0]
        pad_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, P + n) for n in pads]
        fingers = {b for b in range(m.nbody) if below(b) and b not in (rb, cb)}          # everything of the hand that moves against the link the camera sits on
        box = np.asarray(cameras.DEVICES[x["device"]]["box_m"]) / 2
        hfov, vfov = np.radians(cameras.DEVICES[x["device"]]["colour"]["fov_deg"][0]) / 2, np.radians(cameras.DEVICES[x["device"]]["colour"]["fov_deg"][1]) / 2
        q0 = d.qpos.copy()
        def rigid(b):                                           # one piece with the link the camera is fixed to: no joint in between
            while b != rb:
                if b <= 0 or m.body_jntnum[b] > 0:
                    return False
                b = int(m.body_parentid[b])
            return True
        gap = 9.0                                               # how far the box is from the piece it is fixed to
        for v in dirs:
            h = mujoco.mj_ray(m, d, d.xpos[cb], v, None, 1, cb, gid)
            if h >= 0 and rigid(int(m.geom_bodyid[gid[0]])):
                gap = min(gap, h - float(np.abs(d.xmat[cb].reshape(3, 3).T @ v) @ box))
        near, tips_ok, depths = 9.0, True, []
        for f in (0.0, 1.0):
            for w in (0.0, 0.25, 0.5, 0.75, 1.0):
                d.qpos[:] = q0
                for j in fj:
                    lo, hi = m.jnt_range[j]
                    d.qpos[m.jnt_qposadr[j]] = lo + f * (hi - lo)
                lo, hi = m.jnt_range[wj]
                d.qpos[m.jnt_qposadr[wj]] = lo + w * (hi - lo)
                mujoco.mj_forward(m, d)
                Rc, pc = d.xmat[cb].reshape(3, 3), d.xpos[cb]
                for v in dirs:                              # how near anything that moves against the box comes to it
                    h = mujoco.mj_ray(m, d, pc, v, None, 1, cb, gid)
                    if h >= 0 and not rigid(int(m.geom_bodyid[gid[0]])):
                        near = min(near, h - float(np.abs(Rc.T @ v) @ box))
                if w != 0.5:
                    continue
                Pw, Rw = d.cam_xpos[ci], d.cam_xmat[ci].reshape(3, 3)
                Rr, pr = d.xmat[rb].reshape(3, 3), d.xpos[rb]
                target = pr + Rr @ np.asarray(mt["target"], float)
                depths.append(float(-(Rw.T @ (target - Pw))[2]))
                for b in pad_ids:                           # the far end of each pad along the approach direction: in the picture and not hidden
                    gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
                    axis = Rr @ (np.asarray(mt["target"], float) / np.linalg.norm(mt["target"]))
                    tip = max((d.geom_xpos[g] for g in gs), key=lambda q: float(q @ axis))
                    rel = Rw.T @ (tip - Pw)
                    inside = rel[2] < 0 and abs(np.arctan2(rel[0], -rel[2])) <= hfov and abs(np.arctan2(rel[1], -rel[2])) <= vfov
                    vv = tip - Pw
                    h = mujoco.mj_ray(m, d, Pw, vv / np.linalg.norm(vv), None, 1, cb, gid)
                    seen = h < 0 or h >= np.linalg.norm(vv) - 0.012 or int(m.geom_bodyid[gid[0]]) in fingers          # what is met first is a finger itself
                    tips_ok = tips_ok and bool(inside and seen)
        d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        seat, look = d.xpos[cb].copy(), -d.cam_xmat[ci].reshape(3, 3)[:, 2]
        Rr, pr = d.xmat[rb].reshape(3, 3), d.xpos[rb]
        facts = dict(gap_to_the_hand_mm=round(gap * 1000, 1), nearest_moving_part_mm=round(near * 1000, 1), depth_m=[round(z, 3) for z in depths], tips=tips_ok, mass=float(m.body_mass[cb]))
        common = near >= 0.010 - 1e-4 and abs(float(m.body_mass[cb]) - cameras.DEVICES[x["device"]]["mass_kg"]) < 1e-9 and int(m.body_parentid[cb]) == rb
        if mt.get("bracket"):
            # the maker's bracket: what was read from its drawing is in the model
            axis_w = Rr[:, 0]                                    # the wrist's axis is the link's x
            off = seat - pr
            radial = float(np.linalg.norm(off - axis_w * (off @ axis_w)))
            behind = float(mt["bracket"]["ring_x"] - off @ axis_w)
            tilt = float(np.degrees(np.arccos(np.clip(look @ axis_w, -1, 1))))
            ring = [g for g in range(m.ngeom) if m.geom_bodyid[g] == rb and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER and abs(m.geom_size[g][0] - 0.038) < 1e-9]
            wrist_r = []
            for sgn in (1.0, -1.0):                              # the wrist's radius under the ring (the ring's own geoms are passed by starting inside them)
                v = Rr[:, 2] * sgn
                h = mujoco.mj_ray(m, d, pr + axis_w * mt["bracket"]["ring_x"] + v * 0.0375, -v, None, 1, -1, gid)
                wrist_r.append(round(0.0375 - h, 4) if h >= 0 else None)
            side = "left" if "left" in x["colour"] else "right"
            in_link = lambda nm: Rr.T @ (d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, P + nm)] - pr)
            Rcam = d.cam_xmat[ci].reshape(3, 3)
            outward = (off - axis_w * (off @ axis_w)) / radial
            palm = Rr[:, 1] * np.sign(in_link(f"{side}_hand_thumb_2_link")[1])             # the thumb stands out of the palm
            lens = Rcam.T @ (d.cam_xpos[ci] - seat)
            way = dict(side_of_middle_finger=bool(np.sign((Rr.T @ off)[2]) == np.sign(in_link(f"{side}_hand_middle_0_link")[2])), connector_towards_wrist=round(float(Rcam[:, 0] @ outward), 3),
                       sensor_top_to_back_of_hand=round(float(-(Rcam[:, 1] @ palm)), 3), lens_in_camera_mm=np.round(lens * 1000, 1).tolist())
            way_ok = way["side_of_middle_finger"] and way["connector_towards_wrist"] > 0.85 and abs(way["sensor_top_to_back_of_hand"]) > 0.9 and abs(lens[0] + 0.009) < 1e-6 and abs(lens[1]) < 1e-6
            c.ok(f"{name}: {x['colour']} sits in the bracket the way Unitree's drawing and photos and the D405's drawing give: on the side of the middle finger; the camera's left side (its connector, and the "
                 "left imager 9 mm from the middle, where depth and colour are taken) towards the wrist, which puts the sensor's top at the back of the right hand and at the palm of the left (the picture given out is turned upright whatever the hand does)", way_ok, way)
            c.ok(f"{name}: {x['colour']} is held as Unitree's wrist-ring bracket holds it (figures read from Unitree's drawing): the camera's centre 96.5 mm from the wrist axis and 11.3 mm behind the ring's plane, "
                 "looking 31.6 deg off the wrist axis; a ring of 38 mm outer radius, 10 mm wide, on a part of the wrist that has the ring's inner radius of 30 mm; nothing that moves against the camera within 10 mm; "
                 "it weighs what a D405 weighs",
                 abs(radial - 0.0965) < 0.0005 and abs(behind - 0.0113) < 0.0005 and abs(tilt - 31.6) < 0.3 and len(ring) == 2 and abs(2 * m.geom_size[ring[0]][1] - 0.010) < 1e-6
                 and all(r is not None and abs(r - 0.0302) < 0.0008 for r in wrist_r) and common,
                 dict(facts, centre_from_axis_mm=round(radial * 1000, 1), behind_ring_mm=round(behind * 1000, 1), tilt_deg=round(tilt, 1), wrist_radius_under_ring_mm=[None if r is None else round(r * 1000, 1) for r in wrist_r]))
        elif mt.get("embedded"):
            lens = d.cam_xpos[ci]
            h = mujoco.mj_ray(m, d, lens + look * 0.03, -look, None, 1, cb, gid)       # from in front of the lens back along the line of sight: the hand's surface is right behind the lens
            flush = h >= 0 and abs(h - 0.03) <= 0.004 and rigid(int(m.geom_bodyid[gid[0]]))
            boxes = [g for g in range(m.ngeom) if m.geom_bodyid[g] == cb and (m.geom_contype[g] or m.geom_conaffinity[g])]
            c.ok(f"{name}: {x['colour']} is let into {mt['body']}: the lens within 4 mm of the surface of the gripper's base, nothing of it sticking out to collide; it looks along the fingers, "
                 "the point between the pads 8 to 30 cm ahead, every fingertip in the picture and not hidden with the fingers open and closed; it weighs what a D405 weighs",
                 flush and not boxes and all(0.08 <= z <= 0.30 for z in depths) and tips_ok and abs(float(m.body_mass[cb]) - cameras.DEVICES[x["device"]]["mass_kg"]) < 1e-9 and int(m.body_parentid[cb]) == rb,
                 dict(facts, surface_behind_lens_mm=round((h - 0.03) * 1000, 1) if h >= 0 else None))
        else:
            c.ok(f"{name}: {x['colour']} rests on {mt['body']} (within 12 mm of a part rigidly one piece with it, not in the air); with the fingers open and closed and the wrist over its range nothing "
                 "that moves against it comes within 10 mm, the point between the pads is 10 to 30 cm in front of the lens, every fingertip is in the picture and not hidden; it weighs what a D405 weighs",
                 gap <= 0.012 and all(0.10 <= z <= 0.30 for z in depths) and tips_ok and common, facts)
c.done()
