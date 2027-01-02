"""Rehearse a standalone room's robot and occupants in the complete apartment.
Use --stage to run the original service setup and --visual to validate its Lumen layout.
"""

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root)]


def layout(task):
    from benchmark.home.transfer import layout as translate

    return translate(task)


def build(task, images="mujoco", *, offset=(0.0, 0.0)):
    from benchmark.home import adapter
    from robocare.resident.body_model import anny_session

    cast, options = layout(task)
    x, y, heading = options["robot_pose"]
    options["robot_pose"] = [x + offset[0], y + offset[1], heading]
    with anny_session():
        return adapter.build_layout(task.scene, cast, dict(options, images=images))


def check(request, offset=(0.0, 0.0)):
    import numpy as np

    from robocare.harness import offline
    from robocare.harness.task import Task

    task = Task(offline._opening(request, None)[0])
    if len(offset) != 2 or not np.isfinite(offset).all():
        raise ValueError("Expected finite x and y offsets in metres")
    b = build(task, offset=offset)
    b.apply_initial({"setup": {"settle_s": 0.6}}, {"episode": 0}, task.constants)
    if b.unstable or not np.isfinite(b.data.qpos).all() or b.t < 0.599:
        raise ValueError("Unstable apartment layout")
    return dict(
        request=request,
        offset_m=list(offset),
        robot=b.info["robot"],
        rooms=sorted(b.sim.rooms),
        pose=b.info["robot_pose"],
        bodies=b.model.nbody,
        t=b.t,
        staged=False,
    )


def staged(request, visual=False):
    """Smoke test the development path, including clearance, settle and 100 integration steps."""
    import numpy as np

    from robocare.harness import offline, runner
    from robocare.harness.task import Task
    from robocare.render.visual_channels import frame_reader

    path, episode = offline._opening(request, None)
    task = Task(path)
    options = runner.scene_options(task, dict(full_home=True, threads=1, images="lumen" if visual else "mujoco"))
    b, _ = runner.build_backend(task, runner.realize(task, episode), options)
    try:
        result = dict(
            request=request,
            staged=True,
            robot=b.info["robot"],
            rooms=sorted(b.sim.rooms),
            pose=b.info["robot_pose"],
            bodies=b.model.nbody,
            t=b.t,
            service=b.info["local_service"],
        )
        if visual:
            from robocare import paths
            from robocare.render import lumen_assets, standard
            from robocare.render.visual_channels import recorded_state

            b.images.prewarm(b, [])
            _, spec, state = lumen_assets.opening_inputs(b.images.path, b, b.images, recorded_state(b) or {})
            key = standard.layout_key(spec, lumen_assets._assembly_state(spec, state))
            if key is None:
                raise ValueError(f"No exact apartment layout for {request}")
            recipe = standard._read(Path(paths.ASSETS), key)
            result["visual_bodies"] = len(recipe["bodies"])
        for _ in range(100):
            b.step()
        if (
            b.unstable
            or not np.isfinite(b.data.qpos).all()
            or len(b.sim.rooms) != 7
            or abs(b.t - result["t"] - 0.1) > 1e-7
        ):
            raise ValueError("Unstable apartment service")
        result["channels"] = len(frame_reader(b)())
        return result
    finally:
        if visual:
            b.images.close()


if __name__ == "__main__":
    from robocare import acceleration

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request")
    parser.add_argument(
        "--offset-m",
        type=float,
        nargs=2,
        metavar=("DX", "DY"),
        default=(0.0, 0.0),
        help="Explicit alternate spawn for layout diagnostics only, in world metres",
    )
    parser.add_argument("--stage", action="store_true", help="Stage the fixed service in the apartment")
    parser.add_argument("--visual", action="store_true", help="Also verify Lumen bindings without launching Unreal")
    parser.add_argument("--engine", choices=acceleration.ENGINES, default="rm")
    args = parser.parse_args()
    if (args.stage or args.visual) and any(args.offset_m):
        parser.error("Fixed services retain the original robot start")
    acceleration.configure(args.engine)
    if args.stage or args.visual:
        print(json.dumps(staged(args.request, args.visual)), flush=True)
        sys.exit(0)
    print(json.dumps(check(args.request, args.offset_m)), flush=True)
