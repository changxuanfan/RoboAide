"""Render matched diagnostic views from a settled opening. No model calls or scene edits."""

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


def views(lens):
    """A twelve-view sweep about the head, identical for both backends."""
    pos = np.array(lens["pos"])
    basis = np.array(lens["mat"]).reshape(3, 3)
    az = math.atan2(-basis[1, 2], -basis[0, 2])
    for i in range(12):
        yaw = az + math.radians((-42, -14, 14, 42)[i % 4])
        pitch = math.radians((5, -20, -45)[i // 4])
        forward = np.array([math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch)])
        yield dict(pos=pos.tolist(), look_at=(pos + forward).tolist(), fovy=60.0)


def sweep(task, renderer, output):
    from robocare.harness import offline, records, runner, server
    from robocare.render.agent_view import look_at_matrix
    from robocare.render.lumen import Capture
    from robocare.render.scene_inputs import screen_images
    from robocare.render.visual_channels import recorded_state

    output.mkdir(parents=True, exist_ok=False)
    path, ordinal = offline._opening(task.lower(), None)
    with tempfile.TemporaryDirectory() as tmp:
        options = dict(images=renderer, threads=4, render_device="auto")
        run = runner.prepare_run(
            path,
            tmp,
            episode=ordinal,
            robot_agent=dict(kind="codex", model="camera-test"),
            scene_options=options,
            batch_run=True,
        )
        manifest = records.online_manifest(run)
        ep = runner.build_episode(run, manifest, prewarm=True)
        try:
            ep = server.start_episode(ep, manifest, False)
            ep.pause_clock(True)
            server.prepare_camera(ep, manifest)
            b = ep.b
            impl = b.images._impl() if hasattr(b.images, "_impl") else b.images
            state = screen_images(recorded_state(b) or {})
            initial = b.state_hash()
            name = next(n for n in ep.cameras.robot if "head" in n)
            head = ep.cameras.robot[name]["mj_camera"]
            exp = impl.exp
            size = ep.cameras.sizes[name]
            results = []
            frame = exp.frame_arrays(b.data)
            for i, cam in enumerate(views(exp.camera(b.data, head))):
                lens = dict(pos=cam["pos"], mat=look_at_matrix(cam["pos"], cam["look_at"]).ravel(), fovy=cam["fovy"])
                image = impl._draw(Capture(b.t, f"diagnostic{i}", size, frame, lens, state), raw=True)
                image.save(output / f"{i:02}.png")
                y = np.asarray(image.convert("L"))
                results.append(
                    dict(view=cam, mean=float(y.mean()), contrast=float(y.std()), clipped=float((y >= 254).mean()))
                )
            if b.state_hash() != initial:
                raise RuntimeError("Camera sweep changed the world")
            (output / "views.json").write_text(json.dumps(dict(task=task, state=initial, views=results), indent=2))
        finally:
            ep.cameras.close()
            ep.log.close()


if __name__ == "__main__":
    from robocare import acceleration
    from tools.verify_lumen import OPENINGS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=str.lower, choices=(*OPENINGS, "all"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--renderer", choices=("lumen",), default="lumen")
    args = parser.parse_args()
    acceleration.configure("rm")
    for opening in OPENINGS if args.task == "all" else (args.task,):
        sweep(opening, args.renderer, args.output / args.renderer / opening)
