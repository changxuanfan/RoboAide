"""The robot-camera fast path renders the same image as the full path, within render noise.

Fast path (presets.AGENT): the scene's content disabled in viewports (viewport_off). Full path: viewport_off off. One render
process renders the same instant from the robot's head and wrist cameras:
    full seed 0, full seed 0 again (same-seed level), full seed 1 (seed-noise level), fast seed 0, fast seed 0 again, fast seed 1.
Pass: per camera, the fast image differs from the full one by no more than two renders with different seeds do (mean absolute
difference and PSNR), and the fast path is not slower.
Scene: S01 + S02 + S05 of the home, TIAGo at the S01 entrance.
Needs Blender's module and a GPU; without bpy the test is skipped (exit 0, one SKIP line). Heavy (about 25 GB, a few minutes; give the job
8 cores, 60 GB of memory and a GPU):
    MUJOCO_GL=egl .venv/bin/python tests/unit/render/test_agent_fastpath.py
"""
import math
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check

CAMS = ("robot/head_front_camera", "robot/wrist_left_rgb")
POSE = (0.80, 1.80, -90.0)
ARM = {"robot/head_2_joint": -0.35, "robot/torso_lift_joint": 0.2, "robot/arm_left_1_joint": 1.2, "robot/arm_left_2_joint": -0.5,
       "robot/arm_left_3_joint": 1.5, "robot/arm_left_4_joint": 0.3, "robot/arm_left_6_joint": -1.2}


def build():
    import mujoco

    from benchmark.home import build as HB
    from roboaide.robots import interface
    x, y, yaw = POSE
    H = HB.build(time="day", rooms=("s02", "s05"),
                 extra_spec=lambda spec: interface.attach(spec, "tiago_dual", prefix=interface.PREFIX, pose=(x, y, math.radians(yaw))))
    m, d = H["model"], H["data"]
    for n, v in ARM.items():
        j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
        if j >= 0:
            d.qpos[m.jnt_qposadr[j]] = v
    mujoco.mj_forward(m, d)
    return H


def main():
    c = Check("agent fast path = full path within render noise")
    import importlib.util
    if importlib.util.find_spec("bpy") is None:
        print("SKIP  no interpreter with Blender's module (bpy)"); return c.done()
    import numpy as np
    from PIL import Image

    from roboaide.render import presets
    from roboaide.render.agent_view import AgentView
    H = build()
    m, d = H["model"], H["data"]
    tmp = tempfile.mkdtemp(prefix="agent_fastpath_")
    look = dict(H["look"])
    cache = sys.argv[sys.argv.index("--cache") + 1] if "--cache" in sys.argv else os.path.join(tmp, "cache")   # --cache DIR: a shard cache to reuse
    look["machine"] = dict(look.get("machine") or {}, cache_dir=cache, cache_keys="content")
    base = dict(presets.AGENT, auto_exposure=None, seed=0)
    full = dict(viewport_off=False)
    fast = dict(viewport_off=True)
    av = AgentView(m, look, settings=dict(base, **full))
    walls = {}

    def shot(tag, path_settings, seed=0):
        outs = []
        for cam in CAMS:
            o = os.path.join(tmp, f"{tag}_{cam.split('/')[-1]}.jpg")
            t0 = time.time()
            av.render_many(d, [dict(mj_camera=cam)], outs=[o], settings=dict(path_settings, seed=seed))
            walls.setdefault(tag, []).append(time.time() - t0)
            outs.append(o)
        return outs

    try:
        shot("warm_full", full)                       # first frame: session and BVH
        shot("warm_full2", full)
        A = shot("full", full)
        A2 = shot("full_again", full)
        S1 = shot("full_seed1", full, seed=1)
        shot("warm_fast", fast)                              # switching to the fast path once
        B = shot("fast", fast)
        B2 = shot("fast_again", fast)
        BS = shot("fast_seed1", fast, seed=1)          # a settings change must reach the render without a new filepath
    finally:
        av.close()

    def load(p):
        return np.asarray(Image.open(p).convert("RGB"), np.float32)

    def diff(p, q):
        a, b = load(p), load(q)
        mad = float(np.abs(a - b).mean())
        mse = float(((a - b) ** 2).mean())
        return mad, (99.0 if mse == 0 else 10 * math.log10(255.0 ** 2 / mse))

    for i, cam in enumerate(CAMS):
        same, seed, fp = diff(A[i], A2[i]), diff(A[i], S1[i]), diff(A[i], B[i])
        info = dict(full_vs_fast=[round(v, 2) for v in fp], same_seed=[round(v, 2) for v in same], other_seed=[round(v, 2) for v in seed])
        c.ok(f"{cam}: a render repeated with the same seed is nearly identical (the reference is stable)", same[0] < 1.0, info)
        c.ok(f"{cam}: the fast image differs from the full one no more than two seeds do (mean abs diff)", fp[0] <= seed[0], info)
        c.ok(f"{cam}: ... and by PSNR", fp[1] >= seed[1], info)
        c.ok(f"{cam}: the fast path picks up a changed seed (Cycles' settings reach a persistent render)",
             diff(B[i], BS[i])[0] > 3 * max(diff(B[i], B2[i])[0], 0.05), dict(seed_change=round(diff(B[i], BS[i])[0], 2), repeat=round(diff(B[i], B2[i])[0], 2)))
        c.ok(f"{cam}: the picture is not black", load(B[i]).mean() > 25, round(float(load(B[i]).mean()), 1))
    c.ok("a seed change costs an ordinary frame, not a scene rebuild (scene.update_tag() took 50 s)",
         max(walls["fast_seed1"]) < 10.0, [round(x, 2) for x in walls["fast_seed1"]])
    t_full = float(np.mean(walls["full"] + walls["full_again"]))
    t_fast = float(np.mean(walls["fast"] + walls["fast_again"]))
    c.ok("the fast path is not slower than the full path (per view)", t_fast <= t_full * 1.05, dict(full=round(t_full, 2), fast=round(t_fast, 2)))
    print("INFO  per-view wall s", {k: [round(x, 2) for x in v] for k, v in walls.items()}, "images", tmp)
    c.done()


if __name__ == "__main__":
    main()
