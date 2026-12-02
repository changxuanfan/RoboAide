"""Smoke test of the line-up robot layer (roboaide/robots/tool_layer.py) along the task run path (runner.run_inproc, task
asleep-tv-ac-ceiling, scene option robot set to one of the line-up robots, the task's own room, MuJoCo images): commands are sent
through the single robot tool the model sees, and the results and actual motion are checked.

    MUJOCO_GL=egl PYTHONPATH=. .venv/bin/python tests/robots/test_tool_layer.py [stretch3 tiago_dual rby1a g1]

For each robot: the tool list has only one robot tool (plus the framework's own look / wait / run_code ...), the manual contains
capabilities; state contains no world-frame ground truth; the base moves a little (odom or gyro changes); each joint group moves a
little (the actual joint angle reaches the target); gripper / fingers close and open; wait:false + wait_events + job; action_batch;
a body camera can be viewed and a room camera is refused; commands are rejected during an emergency stop and work again after release
(G1 collapses after an emergency stop and release returns rejected, recorded as is); run_code runs (offline). The calls are written as
JSON per robot to OUT.
"""
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tests.behaviors.rig import Check  # noqa: E402

OUT = os.path.join(ROOT, "out/tests/robots/tool_layer")
TASK = os.path.join(ROOT, "benchmark/s01/tasks/asleep-tv-ac-ceiling")
WORLD_KEYS = ("pos", "quat", "yaw", "vel_world", "ang_vel_world", "ground_truth")


class Probe:
    """An "agent": takes the Episode client, calls tools by script and records every result."""

    def __init__(self, name, c):
        self.name, self.c, self.log = name, c, []

    def run(self, client):
        self.client = client
        self.hello = client.hello()
        self.ep = client.ep
        self.L = self.ep.b.robot
        try:
            self.script()
        finally:
            client.bye("script_end")
        return "script_end"

    def call(self, op, data=None, **kw):
        args = dict(op=op, data=data or {}, **kw)
        r = self.client.call("robot", args)
        res = r.get("result", {})
        self.log.append(dict(op=op, data=data, result={k: v for k, v in res.items() if k not in ("state", "capabilities", "images")}, sim_time=r.get("sim_time")))
        return res

    def q(self, names):
        st = self.L.rob.state()["joints"]
        return [st[n]["q"] for n in names]

    def script(self):
        c, L, name = self.c, self.L, self.name
        tools = sorted(t["name"] for t in self.ep.tools)
        c.ok(f"{name}: only one robot tool, robot (plus framework tools), run_code present", "robot" in tools and "run_code" in tools and not any(t in tools for t in ("move_ee", "grasp_at", "move_base")), tools)
        c.ok(f"{name}: the manual has capabilities and the command list", "capabilities: " in self.ep.manual and "action_batch" in self.ep.manual, len(self.ep.manual))
        cams = (self.hello.get("task") or {}).get("cameras") or {}
        robot_cams = [x["name"] for x in cams.get("robot", [])]
        fixed = [x["name"] for x in cams.get("fixed", [])]
        c.ok(f"{name}: only body cameras (as on the real robot), no room cameras", len(fixed) == 0 and "overhead" not in json.dumps(self.hello, ensure_ascii=False) and robot_cams and all(x in __import__("roboaide.robots.tool_layer", fromlist=["x"]).RGB_CAMERAS[L.rob.name] for x in robot_cams),
             dict(robot=robot_cams, fixed=fixed))
        s0 = self.call("state")["state"]
        leak = [k for k in WORLD_KEYS if k in s0["base"]] + (["ee world frame"] if "ee" in s0 else [])
        c.ok(f"{name}: state contains no world-frame ground truth", not leak and "ee_base" in s0 and "odom" in s0["base"] and (("position" in s0["base"]["odom"]) == (L.rob.name == "g1")), dict(leak=leak, base=list(s0["base"])))
        cap = self.call("capabilities")["capabilities"]
        c.ok(f"{name}: capabilities can be fetched", bool(cap.get("groups")), list(cap)[:8])
        # base
        vx = 0.3 if L.rob.name == "g1" else 0.15
        r = self.call("base_velocity", dict(vx=vx, vy=0.0, wz=0.0, duration=1.5))
        s1 = self.call("state")["state"]
        moved = (s1["base"]["odom"]["x"] - s0["base"]["odom"]["x"]) if "x" in s1["base"]["odom"] else (s1["base"]["odom"]["position"][0] - s0["base"]["odom"]["position"][0])
        c.ok(f"{name}: base_velocity moved the base, completed", r.get("status") in ("accepted", "clipped") and r.get("execution_status") == "completed" and moved is not None and moved > 0.05,
             dict(status=r.get("status"), exec=r.get("execution_status"), moved_m=moved, reason=r.get("reason")))
        # every joint group
        groups = cap["groups"]
        for g in ("torso", "head", "arm_left", "arm_right", "hand_left", "hand_right"):
            names = L._group_joints(g)
            if not names:
                r = self.call("joints", dict(group=g, positions=[], duration=1.0))
                c.ok(f"{name}: no {g} (unsupported or an error returned as is)", r.get("status") in ("unsupported", "rejected") or r.get("execution_status") in ("unsupported", "rejected"), r.get("reason") or r.get("error"))
                continue
            q0 = self.q(names)
            if L.rob.name == "g1" and g == "torso":
                target = [0.70, 0.0, 0.1, 0.0]
                r = self.call("joints", dict(group=g, positions=target, duration=1.5))
                ok = r.get("execution_status") == "completed"
                c.ok(f"{name}: torso (pelvis height + rpy) completed", ok and r.get("status") in ("accepted", "clipped"), dict(status=r.get("status"), exec=r.get("execution_status"), reason=r.get("reason")))
                continue
            delta = [0.0] * len(names)
            delta[0 if g != "hand_right" or L.rob.name != "g1" else 3] = 0.02 if names[0] in ("joint_lift", "joint_arm", "torso_lift_joint", "joint_gripper") else 0.15
            target = [a + b for a, b in zip(q0, delta)]
            if L.rob.name == "rby1a" and g in ("hand_left", "hand_right"):
                target = []
            r = self.call("joints", dict(group=g, positions=target, duration=1.0))
            q1 = self.q(names)
            k = max(range(len(delta)), key=lambda i: abs(delta[i]))
            ap = (r.get("applied") or {}).get("positions") if isinstance(r.get("applied"), dict) else None
            if isinstance(ap, dict):
                ap = [ap.get(n, t) for n, t in zip(names, target)]
            # when clipped to the range limit, compare with the target the driver actually used
            goal = ap if (r.get("status") == "clipped" and isinstance(ap, list) and len(ap) == len(target)) else target
            err = abs(q1[k] - goal[k]) if target else None
            c.ok(f"{name}: joint group {g} reached the target ({names[k]} error < 0.03)", r.get("execution_status") == "completed" and err is not None and err < 0.03,
                 dict(status=r.get("status"), exec=r.get("execution_status"), err=err, reason=r.get("reason"), error=r.get("error")))
        # grippers
        for side in list(s0["grippers"]):
            if side not in s0["grippers"]:
                continue
            o0 = s0["grippers"][side]["opening_m"]
            r1 = self.call("gripper", dict(side=side, opening_m=0.0, force_n=10.0))
            oc = self.call("state")["state"]["grippers"][side]["opening_m"]
            r2 = self.call("gripper", dict(side=side, opening_m=0.08, force_n=10.0))
            oo = self.call("state")["state"]["grippers"][side]["opening_m"]
            c.ok(f"{name}: gripper {side} closes and opens again", r1.get("execution_status") == "completed" and r2.get("execution_status") == "completed" and oo > oc + 0.01,
                 dict(o0=o0, closed=oc, opened=oo, s1=r1.get("status"), s2=r2.get("status"), reason=r2.get("reason")))
        # wait:false + wait_events + job
        hg = "head" if L._group_joints("head") else "torso"
        names = L._group_joints(hg)
        q0 = self.q(names)
        tgt = [q0[0] - (0.02 if names[0] in ("joint_lift", "torso_lift_joint") else 0.15)] + q0[1:]
        if L.rob.name == "g1":
            hg, tgt = "arm_left", [x - 0.1 if i == 0 else x for i, x in enumerate(self.q(L._group_joints("arm_left")))]
        r = self.call("joints", dict(group=hg, positions=tgt, duration=1.0, wait=False))
        cid = r.get("call_id")
        running = r.get("execution_status") == "running"
        w = self.call("wait_events", dict(timeout_s=10, call_ids=[cid]))
        j = self.call("job", dict(call_id=cid))
        c.ok(f"{name}: wait:false returns right after issuing, wait_events waits until it ends, job can query it", running and any(e["call_id"] == cid for e in w.get("events", [])) and (j.get("execution") or {}).get("execution_status") == "completed",
             dict(first=r.get("execution_status"), events=w.get("events"), job=(j.get("execution") or {}).get("execution_status")))
        # retry with the same call_id
        rr = self.call("joints", dict(group=hg, positions=tgt, duration=1.0, wait=False), call_id=cid)
        rc = self.call("joints", dict(group=hg, positions=q0 if L.rob.name != "g1" else tgt, duration=2.0), call_id=cid)
        c.ok(f"{name}: the same call_id with the same request is not executed twice, with a different one reports CALL_ID_CONFLICT", rr.get("retried") is True and "CALL_ID_CONFLICT" in str(rc.get("error")), dict(retry=rr.get("retried"), conflict=rc.get("error")))
        # action_batch
        a1 = L._group_joints("arm_left") or L._group_joints("arm_right")
        ga = "arm_left" if L._group_joints("arm_left") else "arm_right"
        qa = self.q(a1)
        acts = [dict(op="joints", data=dict(group=ga, positions=[qa[0] + 0.1] + qa[1:], duration=1.0)),
                dict(op="base_velocity", data=dict(vx=0.0, vy=0.0, wz=0.3, duration=1.0))]
        b = self.call("action_batch", dict(actions=acts))
        bad = self.call("action_batch", dict(actions=acts[:1] + acts[:1]))
        c.ok(f"{name}: action_batch completes both entries; with the same group twice the batch is not sent", b.get("execution_status") == "completed" and len(b.get("member_records", [])) == 2 and bad.get("request_status") == "rejected",
             dict(batch=b.get("execution_status"), members=[m.get("execution_status") for m in b.get("member_records", [])], bad=bad.get("error")))
        # cameras: a body camera and a room camera
        look = self.client.call("look", dict(cameras=robot_cams[:2]))
        imgs = look.get("result", {}).get("images", [])
        c.ok(f"{name}: look gets the body camera images", len(imgs) == len(robot_cams[:2]) and imgs, [i.get("camera") for i in imgs] or look.get("result"))
        bad = self.client.call("look", dict(cameras=["overhead"])).get("result", {})
        c.ok(f"{name}: naming a room camera is refused", bad.get("ok") is False, bad.get("error"))
        # camera intrinsics and pose; depth (only where the real robot has a depth camera)
        from roboaide.robots import tool_layer as LL
        ci = self.call("camera_info")
        c.ok(f"{name}: camera_info gives the intrinsics and the pose relative to the base of every body camera", ci.get("ok") and all("T_base_cam" in v for v in ci.get("cameras", {}).values()) and robot_cams[0] in ci.get("cameras", {}),
             list(ci.get("cameras", {})))
        dcams = list(LL.depth_cameras(L.rob.name))
        names_ops = next(t for t in self.ep.tools if t["name"] == "robot")["parameters"]["properties"]["op"]["enum"]
        c.ok(f"{name}: depth appears in the tool if and only if the robot has a depth camera", ("depth" in names_ops) == bool(dcams), dict(depth_cams=dcams))
        if dcams:
            dr = self.call("depth", dict(camera=dcams[0]))
            ok = dr.get("ok") and dr.get("path", "").endswith(".npy")
            code = f"import numpy as np\nz = np.load({dr.get('path')!r})\nprint(z.shape, round(float(np.nanmin(z)), 3) if np.isfinite(z).any() else None, round(float(np.isfinite(z).mean()), 3))"
            rd = self.client.call("run_code", dict(code=code)).get("result", {})
            c.ok(f"{name}: depth saved as .npy, readable in run_code, within range", ok and rd.get("ok") and str(dr.get("shape", [0])[0]) in rd.get("stdout", ""),
                 dict(path=dr.get("path"), valid=dr.get("valid_fraction"), stdout=rd.get("stdout", "")[:120], err=dr.get("error") or rd.get("stderr", "")[-200:]))
            # the depth image shows the room, and it is the distance to the simulation's own geometry: single rays through a few pixels agree
            import mujoco
            import numpy as np
            m_, d_ = self.ep.b.model, self.ep.b.data
            seen = []
            LL.DEPTH_ERROR = False                              # the geometry first, without the device's error
            for cam in dcams:
                r = self.call("depth", dict(camera=cam))
                z = np.load(os.path.join(self.ep.log.dir, "workspace", r["path"])) if r.get("ok") else np.zeros((1, 1))
                K, cid = r.get("intrinsics", {}), mujoco.mj_name2id(m_, mujoco.mjtObj.mjOBJ_CAMERA, LL.PREFIX + cam)
                Rb, pb, T = d_.xmat[L.rob.base_body].reshape(3, 3), d_.xpos[L.rob.base_body], np.array(r.get("T_base_cam", np.eye(4)))
                R, P, off, gid = Rb @ T[:3, :3], pb + Rb @ T[:3, 3], [], np.zeros(1, np.int32)      # the camera in the world, from what the tool reports
                lo, hi = LL.depth_cameras(L.rob.name)[cam][2:4]
                hh, ww = z.shape
                for (fu, fv) in ((0.5, 0.5), (0.16, 0.17), (0.84, 0.83), (0.31, 0.69), (0.70, 0.28)):
                    u, v = int(fu * ww), int(fv * hh)
                    c_ray = np.array([(u + 0.5 - K["cx"]) / K["fx"], -(v + 0.5 - K["cy"]) / K["fy"], -1.0])
                    dist = mujoco.mj_ray(m_, d_, P, R @ c_ray / np.linalg.norm(c_ray), None, 1, LL.housing(m_, cid), gid)
                    zc = dist / np.linalg.norm(c_ray) if dist >= 0 else None
                    want = zc if zc is not None and lo <= zc <= hi else None
                    off.append(abs(float(z[v, u]) - want) if want is not None and np.isfinite(z[v, u]) else (0.0 if want is None and not np.isfinite(z[v, u]) else 9.0))
                if (K.get("width"), K.get("height")) != (ww, hh):
                    off.append(8.0)                             # the intrinsics must be those of the picture given
                seen.append((cam, r.get("valid_fraction"), round(max(off), 4)))
            c.ok(f"{name}: the depth images show the room (the camera that looks into the room has a good share of valid pixels, and no depth camera is blind: none looks at its own shell) and equal single ray casts "
                 "along the rays that the reported intrinsics and camera pose give",
                 max(x[1] or 0 for x in seen) > 0.25 and all((x[1] or 0) > 0.05 for x in seen) and all(x[2] < 0.002 for x in seen), seen)
            # the device's error: same instant, same picture; the error has the size the device's record gives
            exact = {cam: np.load(os.path.join(self.ep.log.dir, "workspace", self.call("depth", dict(camera=cam))["path"])) for cam in dcams}
            LL.DEPTH_ERROR = True
            rows = []
            for cam in dcams:
                a1, a2 = (np.load(os.path.join(self.ep.log.dir, "workspace", self.call("depth", dict(camera=cam))["path"])) for _ in range(2))
                ok_px = np.isfinite(exact[cam]) & np.isfinite(a1)
                k = LL.CAM.depth_error(L.rob.name, cam)
                ratio = float(np.sqrt(np.mean(((1.0 / a1[ok_px].astype(float) - 1.0 / exact[cam][ok_px].astype(float)) / k) ** 2))) if ok_px.sum() > 500 else None      # the noise is on 1 / distance
                far = float(np.nanmax(a1))
                rows.append((cam, bool(np.array_equal(a1, a2, equal_nan=True)), bool(np.array_equal(np.isfinite(a1), np.isfinite(exact[cam]))), None if ratio is None else round(ratio, 3), round(far, 2)))
            c.ok(f"{name}: with the device's error on, two depth pictures of the same instant are identical, the same pixels have a value as without it, and the noise on 1 / distance has the device's size (rms of the ratio 1); the last number is the farthest value in the picture",
                 all(x[1] and x[2] and (x[3] is None or abs(x[3] - 1) < 0.05) for x in rows) and any(x[3] is not None for x in rows), rows)
        else:
            dr = self.client.call("robot", dict(op="depth", data=dict(camera="head_camera"))).get("result", {})
            c.ok(f"{name}: no depth (no camera or switched off in this condition), depth cannot be called", dr.get("ok") is False, dr.get("error"))
        # robot-specific commands: each called once and the result checked (not the effect of the motion, only that the driver accepted it and gave its own result)
        special = dict(
            stretch3=[("native", dict(component="lift", method="move_by", args=dict(x_m=0.01))), ("native", dict(component="robot", method="push_command", args={})),
                      ("native", dict(component="head", method="move_by", args=dict(joint="head_tilt", x_r=-0.05))),
                      ("native", dict(component="base", method="translate_by", args=dict(x_m=0.02))), ("native", dict(component="robot", method="push_command", args={})),
                      ("native", dict(component="arm", method="enable_guarded_mode", args={})),
                      ("native", dict(component="robot", method="set_sentry", args=dict(name="stretch_gripper_overload", on=False))),
                      ("native", dict(component="robot", method="is_moving", args={}))],
            tiago_dual=[("laser_scan", {}), ("home", {})],
            rby1a=[("submit", dict(command=dict(head=dict(kind="joint_position", position=[0.1, 0.1], minimum_time=1.0)))),
                   ("ik", dict(link="ee_right", T=[[1, 0, 0, 0.45], [0, 1, 0, -0.2], [0, 0, 1, 0.9], [0, 0, 0, 1]])),
                   ("ft", dict(side="right")), ("tare", dict(side="right")), ("set_base_acceleration", dict(linear=0.5, angular=1.0)), ("cancel", {})],
            g1=[("set_base_height", dict(height=0.72, duration=1.5)), ("set_torso_rpy", dict(roll=0.0, pitch=0.1, yaw=0.0, duration=1.0)),
                ("set_posture", dict(height=0.75, rpy=[0.0, 0.0, 0.0], duration=1.5))])
        for op, data in special[L.rob.name]:
            r = self.call(op, data)
            good = r.get("ok") is not False and r.get("execution_status") in ("completed", "running") and r.get("status") not in ("rejected", "unsupported")
            c.ok(f"{name}: specific command {op} {data.get('method', '') if op == 'native' else ''} accepted", good,
                 dict(status=r.get("status"), exec=r.get("execution_status"), reason=(r.get("reason") or r.get("error") or "")[:160], result=str(r.get("result") or r.get("groups") or "")[:160]))
        # out-of-range arguments: one each for joint angle, velocity, gripper force and duration; each must return clipped or rejected and give the real range (numbers) in the explanation
        import re
        ga0 = "arm_left" if L._group_joints("arm_left") else "arm_right"
        qa0 = self.q(L._group_joints(ga0))
        side0 = list(s0["grippers"])[0]
        cases = [("joint angle", "joints", dict(group=ga0, positions=[qa0[0] + 10.0] + qa0[1:], duration=2.0)),
                 ("velocity", "base_velocity", dict(vx=10.0, vy=0.0, wz=0.0, duration=0.5)),
                 ("gripper force", "gripper", dict(side=side0, opening_m=0.03, force_n=1000.0)),
                 ("duration", "joints", dict(group=ga0, positions=qa0, duration=-1.0))]
        for label, op, data in cases:
            r = self.call(op, data)
            st = r.get("status") or r.get("execution_status") or r.get("request_status")
            text = str(r.get("reason") or "") + str(r.get("error") or "") + json.dumps(r.get("applied") or {}, ensure_ascii=False)
            has_range = bool(re.search(r"\d", str(r.get("reason") or r.get("error") or "")))
            c.ok(f"{name}: out-of-range {label} returns clipped / rejected and states the real range or the clipped value", st in ("clipped", "rejected") and has_range,
                 dict(status=st, reason=(r.get("reason") or r.get("error") or "")[:200], applied=str(r.get("applied"))[:160]))
            self.call("base_velocity", dict(vx=0.0, vy=0.0, wz=0.0, duration=0.5)) if op == "base_velocity" else None
        # emergency stop
        e1 = self.call("estop", dict(pressed=True))
        rj = self.call("joints", dict(group=ga, positions=qa, duration=1.0))
        e2 = self.call("estop", dict(pressed=False))
        after = self.call("joints", dict(group=ga, positions=qa, duration=1.0))
        if L.rob.name == "g1":
            c.ok(f"{name}: commands rejected while the emergency stop is pressed; release: recovers and moves again if not yet collapsed, returns rejected once collapsed (recorded as is)", e1.get("status") == "accepted" and (rj.get("status") == "rejected" or rj.get("execution_status") == "rejected")
                 and ((e2.get("status") == "accepted" and after.get("execution_status") == "completed") or e2.get("status") == "rejected"),
                 dict(press=e1.get("status"), during=rj.get("status"), release=e2.get("status"), after=after.get("execution_status"), reason=e2.get("reason")))
        else:
            c.ok(f"{name}: commands rejected while the emergency stop is pressed, moves again after release", e1.get("status") == "accepted" and (rj.get("status") == "rejected" or rj.get("execution_status") == "rejected")
                 and e2.get("status") == "accepted" and after.get("execution_status") == "completed",
                 dict(press=e1.get("status"), during=rj.get("status"), release=e2.get("status"), after=after.get("execution_status")))
        # code tool (offline)
        rc = self.client.call("run_code", dict(code="import numpy as np\nprint(int(np.arange(4).sum()))"))
        c.ok(f"{name}: run_code runs", rc.get("result", {}).get("ok") and "6" in rc.get("result", {}).get("stdout", ""), rc.get("result"))
        # arguments no well-behaved client sends: each must come back as a refusal, none may raise (that would end the simulation process)
        hostile = [dict(op="camera_info", data=dict(camera=[1, "a", None])), dict(op="depth", data=dict(camera={})), dict(op="no_such_command", data={}),
                   dict(op=None, data={}), dict(op="base_velocity", data="abc"), dict(op="base_velocity", data=[1, 2]),
                   dict(op="base_velocity", data=dict(vx="nan", vy=0.0, wz=0.0, duration=1.0)), dict(op="base_velocity", data=dict(vx=float("inf"), vy=0.0, wz=0.0, duration=1.0)),
                   dict(op="base_velocity", data=dict(vx="abc", vy=None, wz=[], duration={})), dict(op="state", data=dict(camera="x" * 100000))]
        got = []
        for args in hostile:
            try:
                res = self.client.call("robot", args).get("result", {})
                got.append("refused" if not res.get("ok") else "ok")
            except Exception as e:                              # noqa
                got.append(f"raised {type(e).__name__}")
        c.ok(f"{name}: {len(hostile)} hostile calls (wrong types, NaN and infinity as numbers and as text, unknown commands): none raises, and only the state query with a junk extra field is answered",
             not any(g.startswith("raised") for g in got) and got[:-1] == ["refused"] * (len(hostile) - 1), got)
        st = self.call("state")["state"]
        c.ok(f"{name}: the robot's state is still finite afterwards", all(math.isfinite(v["q"]) for v in st["joints"].values()), "")
        leaks = self.ep.s.get("robot_leaks")
        c.ok(f"{name}: no ground-truth leak recorded in the formal profile", not leaks and self.ep.profile_kind == "formal", dict(leaks=leaks, kind=self.ep.profile_kind))


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or ["stretch3", "tiago_dual", "rby1a", "g1"]
    from roboaide.robots import tool_layer as LL
    from roboaide.harness.runner import run_inproc
    c = Check("Line-up robot layer smoke test (through the robot tool, task run path)")
    os.makedirs(OUT, exist_ok=True)
    for name in names:
        t0 = time.time()
        p = Probe(name, c)
        try:
            run_inproc(TASK, p, runs_root=os.path.join(ROOT, "out/tests/robots/runs"), run_id=f"smoke_{name}_{int(t0)}",
                       scene_options=dict(robot=name, images="mujoco"), budget=dict(time_s=600))
        except Exception as e:                                   # noqa
            import traceback
            c.ok(f"{name}: the episode ran", False, traceback.format_exc()[-1500:])
        old = os.umask(0o022)
        json.dump(dict(robot=name, wall_s=round(time.time() - t0, 1), calls=p.log), open(os.path.join(OUT, f"smoke_{name}.json"), "w"), ensure_ascii=False, indent=1, default=str)
        os.umask(old)
    c.done()


if __name__ == "__main__":
    main()
