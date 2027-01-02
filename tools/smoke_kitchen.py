"""Verify the pinned scene pack and step the furnished S02 kitchen without people, robots or rendering."""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from robocare import paths
from robocare.harness import cli, fetch

MANIFEST = paths.pack_release()["manifest_sha256"]

STEPS = 10


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def kitchen():
    require(paths.check_pack(strict=True) == MANIFEST, "Expected this checkout’s asset manifest")
    problems = fetch.run(check_only=True, assets_only=True, say=lambda message: print(message, file=sys.stderr))
    if problems:
        raise RuntimeError(f"Pack verification failed: {problems[0]}")
    require(cli._mobile_structure(paths.ASSETS) is True, "Scene compatibility check failed or unavailable")

    from benchmark.s02 import room
    from robocare.physics.model import build

    require(room.openings()["empty"]["person"] is None, "Expected the unoccupied opening")
    scene = room.build(opening="empty", massing=False, gate=False)
    require(scene["info"]["table"]["asset"] == "dining_table_round_oak", "Missing dining table")
    require(scene["info"]["spoon"]["asset"] == "spoon", "Missing spoon")
    model, data = build(scene)
    used, stale = room.apply_settled(model, data)
    require(used > 0 and model.nmesh > 0 and model.njnt > 0, "No settled assembly")
    require(math.isclose(model.opt.timestep, 0.001), "Wrong time step")
    spoon = model.body("spoon_body").id
    table = model.body("table_table").id
    require(spoon > 0 and table > 0 and spoon != table, "Missing physical bodies")
    start = data.xpos[spoon].copy()
    counts = []
    for _ in range(STEPS):
        mujoco.mj_step(model, data)
        require(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(), "Non-finite state")
        counts.append(data.ncon)
    mujoco.mj_forward(model, data)
    require(math.isclose(data.time, STEPS * model.opt.timestep), "Wrong simulated duration")
    warnings = int(data.warning.number.sum())
    require(warnings == 0, f"MuJoCo reported {warnings} warnings: {data.warning.number}")
    require(min(counts) > 0, "Missing room contacts")
    return dict(
        scope="furnished S02 physics only, no resident or robot",
        mujoco=mujoco.__version__,
        manifest_sha256=MANIFEST,
        instances=len(scene["info"]),
        distinct_assets=len({x["asset"] for x in scene["info"].values()}),
        bodies=model.nbody,
        geoms=model.ngeom,
        meshes=model.nmesh,
        joints=model.njnt,
        settled_entries_used=used,
        stale_entries=stale,
        min_contacts=min(counts),
        max_contacts=max(counts),
        warnings=warnings,
        steps=STEPS,
        simulated_s=round(data.time, 6),
        spoon_displacement_mm=round(float(np.linalg.norm(data.xpos[spoon] - start)) * 1000, 6),
        result="PASS",
    )


if __name__ == "__main__":
    print(json.dumps(kitchen(), indent=2, allow_nan=False))
