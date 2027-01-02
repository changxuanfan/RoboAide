"""Drop a test sphere in the unfurnished S02 kitchen shell. No renderer, model, robot or scene pack."""

import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

# Use the reader's checkout, not an installed simulator or a second copy of the benchmark.
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from benchmark.common import load_home
from benchmark.home.shell import geometry, load_shell, plan2d
from benchmark.home.shell.home import floor_spec, wall_finish
from robocare.physics.model import build

ROOM = "s02"
RADIUS = 0.03
START_Z = 0.35
STEPS = 1000


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def room_shell():
    """Build only the structural layer; the door and window openings remain empty."""
    home, spec = load_home(), load_shell(ROOM)
    require(spec and home["rooms"][ROOM]["name"] == "kitchen and dining", "Wrong shell data")
    (box,) = (b for b in plan2d.boxes(home) if b.room == ROOM and not b.exterior)
    ox, oy = home["rooms"][ROOM]["origin"]
    shell = geometry.Geo(ox, oy)
    runs = plan2d.runs(home, ROOM)
    holes = sorted({hole.id for run in runs for hole in run.holes})
    require(
        {r.side for r in runs} == {"west", "east", "south", "north"} and len(holes) == 3,
        "Expected four walls and three openings",
    )
    for run in runs:
        height = box.ceiling + geometry.CEIL_T
        if run.kind == "exterior":
            height = max(height, 2.9)
        inside = wall_finish(spec, ROOM, run.zone, run.side)
        outside = "render_stucco_warm" if run.kind == "exterior" else "paint_warm_white"
        geometry.wall(shell, run, height, inside, outside)
    default, zones = floor_spec(spec)
    floor_zones = [
        ((x0 + ox, y0 + oy), (x1 + ox, y1 + oy), zone["material"])
        for zone in zones
        for (x0, y0), (x1, y1) in [zone["box"]]
    ]
    geometry.floor(shell, box.lo, box.hi, default, floor_zones)
    geometry.ceiling(shell, box.lo, box.hi, box.ceiling, spec["ceiling"]["finish"])
    width, depth = (round(b - a, 6) for a, b in zip(box.lo, box.hi, strict=True))
    require((width, depth, box.ceiling) == (5.0, 4.0, 2.7), "S02 dimensions changed")
    architecture = f'<body name="kitchen_shell">{shell.xml()}</body>'
    probe = (
        f'<body name="probe" pos="{width / 2} {depth / 2} {START_Z}"><freejoint/>'
        f'<geom name="test_ball" type="sphere" size="{RADIUS}" mass="0.1"/></body>'
    )
    return {"assets": shell.assets(), "world": architecture + probe}, [width, depth, box.ceiling], holes


def drop():
    scene, dimensions, openings = room_shell()
    model, data = build(scene)
    require(model.nq == 7 and model.nv == 6 and model.nu == 0, "Expected one free test body")
    require(math.isclose(model.opt.timestep, 0.001), "Expected 1 ms steps")
    (floor,) = (i for i in range(model.ngeom) if model.geom(i).name.startswith("shell_floor_c_"))
    ball = model.geom("test_ball").id
    require(data.ncon == 0 and math.isclose(data.qpos[2], START_Z), "Invalid starting position")
    contact_steps = 0
    first_contact = None
    lowest_z = START_Z
    for step in range(1, STEPS + 1):
        mujoco.mj_step(model, data)
        z = float(data.qpos[2])
        require(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all(), "Non-finite state")
        lowest_z = min(lowest_z, z)
        if step == 100:
            require(abs(z - (START_Z - 0.5 * 9.81 * 0.1**2)) < 0.002, "Wrong free-fall trajectory")
        if data.ncon:
            for contact in data.contact:
                require({contact.geom1, contact.geom2} == {floor, ball}, "Unexpected contact pair")
            first_contact = first_contact or step
            contact_steps += 1
    require(abs(data.time - 1.0) < 1e-9, "Wrong simulated duration")
    require(first_contact is not None and 235 <= first_contact <= 275, "Wrong impact time")
    require(contact_steps >= 500 and data.ncon > 0 and lowest_z > RADIUS - 0.01, "Lost floor support")
    require(abs(z - RADIUS) < 0.001 and np.linalg.norm(data.qvel) < 0.001, "Sphere did not settle")
    require(not any(w.number for w in data.warning), "MuJoCo reported a warning")
    return dict(
        scope="empty S02 shell + test sphere",
        mujoco=mujoco.__version__,
        dimensions_m=dimensions,
        openings=openings,
        geoms=model.ngeom,
        steps=STEPS,
        simulated_s=round(data.time, 6),
        first_contact_step=first_contact,
        floor_contact_steps=contact_steps,
        peak_floor_overlap_mm=round(1000 * max(0.0, RADIUS - lowest_z), 5),
        crossed_floor=lowest_z <= 0,
        minimum_center_z_m=round(lowest_z, 8),
        final_center_z_m=round(z, 8),
        result="PASS",
    )


if __name__ == "__main__":
    print(json.dumps(drop(), indent=2, allow_nan=False))
