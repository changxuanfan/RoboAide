"""Whole-room acceptance: the wheelchair parked in the entrance hall cannot be pushed with its brakes on and can be pushed once they
are released (parked at the bathroom door it is not a fault, but it must be possible to push it away).

Done in the whole room (not on a single-object rig), so it also checks that nothing around the parking spot jams it, that the
brakes really hold in the settled pose, and that after release the wheels roll rather than scrape.

  1 push while braked: 15 N at each handle height (30 N in all) pulling backwards for 2 s; rear wheel arc < 5 mm, frame moves
     < 10 mm. (The empty chair is only about 19 kg: pulling 60 N backwards at 0.9 m would tip it over backwards, which does not
     test the brakes, hence 30 N.)
  2 release: move both brake levers back to 0° like a hand would (torque limited to 5 N·m, speed to 60°/s) and record the peak
     torque used.
  3 push released: 10 N in all pulling backwards for 1.5 s. The frame travels ≥ 0.15 m; rear wheel arc and frame travel differ
     by < 15% (rolling, not sliding); frame tilt < 3°; sideways drift < 25% of the distance travelled. Things touched on the way
     are only recorded (name and distance travelled when touched), not a pass condition: light things such as shoes and a
     shopping bag stand around the parking spot and are pushed along, as they would be in the real room.

Run alone: MUJOCO_GL=egl .venv/bin/python tests/unit/physics/test_wheelchair_push.py [--state semi] [--json path]
"""
import argparse
import json
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from roboaide.physics import step as sim_contact

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)

HANDLE_Z = 0.90            # handle height above the floor
LOCKED_PULL = 30.0         # total pull with the brakes on
FREE_PULL = 10.0           # total pull after release
RELEASE_TAU = 5.0          # torque limit for moving the brake lever (about 50 N by hand on a 10 cm lever)
RELEASE_RATE = np.radians(60.0)


def run(state="semi", verbose=True):
    from tests.helpers import full_room
    m, d, after_step, owner = full_room(state)
    h = m.opt.timestep
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    jid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
    frames = [bid("wheelchair_frame_r"), bid("wheelchair_frame_l")]
    wheels = [jid("wheelchair_wheel_r"), jid("wheelchair_wheel_l")]
    casters = [jid("wheelchair_caster_r_swivel"), jid("wheelchair_caster_l_swivel")]
    brakes = [jid("wheelchair_brake_r"), jid("wheelchair_brake_l")]
    chair = {b for b in range(m.nbody) if m.body(b).name.startswith("wheelchair_")}
    floor_like = {0}

    def step(n, pull=0.0, release=None):
        """Take n steps. pull: total force pulling backwards (from the casters towards the rear axle); release: target angle of the
        brake levers as a function t -> rad. Returns the peak torque."""
        peak = 0.0
        touched = {}
        origin = d.xanchor[wheels].mean(0).copy()
        for i in range(n):
            d.xfrc_applied[frames] = 0.0
            d.qfrc_applied[[m.jnt_dofadr[j] for j in brakes]] = 0.0
            if pull:
                axle = d.xanchor[wheels]
                back = axle.mean(0) - d.xanchor[casters].mean(0)
                back[2] = 0.0
                back /= np.linalg.norm(back)
                for b, a in zip(frames, axle):
                    point = np.array([a[0], a[1], HANDLE_Z]) + 0.15 * back
                    mujoco.mj_applyFT(m, d, back * pull / 2, np.zeros(3), point, b, d.qfrc_applied)
            if release is not None:
                for j in brakes:
                    q, v = d.qpos[m.jnt_qposadr[j]], d.qvel[m.jnt_dofadr[j]]
                    tau = float(np.clip(40.0 * (release(i * h, j) - q) - 1.0 * v, -RELEASE_TAU, RELEASE_TAU))
                    d.qfrc_applied[m.jnt_dofadr[j]] += tau
                    peak = max(peak, abs(tau))
            sim_contact.step(m, d)  # the room's common step function (the capped step)
            after_step()
            d.qfrc_applied[:] = 0.0
            for c in d.contact[:d.ncon]:
                b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
                if (b1 in chair) != (b2 in chair):
                    other = b2 if b1 in chair else b1
                    if m.body_rootid[other] not in floor_like and c.dist < 0 and owner(other) not in touched:
                        touched[owner(other)] = round(float(np.linalg.norm((d.xanchor[wheels].mean(0) - origin)[:2])), 3)
        return peak, touched

    def pose():
        return d.xanchor[wheels].mean(0).copy(), d.xmat[frames[0]].reshape(3, 3).copy()

    rows = []
    step(int(0.5 / h))
    brake_deg = [float(np.degrees(d.qpos[m.jnt_qposadr[j]])) for j in brakes]

    # 1 push while braked
    radius = float(d.xanchor[wheels][:, 2].mean())
    p0, _ = pose()
    w0 = np.array([d.qpos[m.jnt_qposadr[j]] for j in wheels])
    step(int(2.0 / h), pull=LOCKED_PULL)
    step(int(0.3 / h))
    p1, r1 = pose()
    w1 = np.array([d.qpos[m.jnt_qposadr[j]] for j in wheels])
    moved = float(np.linalg.norm((p1 - p0)[:2]))
    arc = float(np.abs(w1 - w0).max() * radius)
    rows.append(dict(name=f"push while braked {LOCKED_PULL:.0f} N", ok=moved < 0.010 and arc < 0.005, moved_mm=round(moved * 1000, 1), wheel_arc_mm=round(arc * 1000, 1),
                     tilt_deg=round(float(np.degrees(np.arccos(np.clip(r1[2, 2], -1, 1)))), 2), brake_deg=[round(x, 1) for x in brake_deg]))

    # 2 release the brakes
    start = {j: float(d.qpos[m.jnt_qposadr[j]]) for j in brakes}
    target = lambda t, j: start[j] - np.sign(start[j]) * min(abs(start[j]), RELEASE_RATE * t)
    peak, _ = step(int(1.5 / h), release=target)
    step(int(0.3 / h))
    after = [float(np.degrees(d.qpos[m.jnt_qposadr[j]])) for j in brakes]
    rows.append(dict(name="release both brakes", ok=all(abs(a) < 5.0 for a in after), brake_deg_after=[round(a, 1) for a in after], peak_torque_nm=round(peak, 2)))

    # 3 push released
    p0, r0 = pose()
    w0 = np.array([d.qpos[m.jnt_qposadr[j]] for j in wheels])
    back = p0 - d.xanchor[casters].mean(0)
    back[2] = 0.0
    back /= np.linalg.norm(back)
    _, touched = step(int(1.5 / h), pull=FREE_PULL)
    p1, r1 = pose()
    w1 = np.array([d.qpos[m.jnt_qposadr[j]] for j in wheels])
    delta = (p1 - p0)[:2]
    along = float(delta @ back[:2])
    side = float(abs(delta @ np.array([-back[1], back[0]])))
    arc = float(np.abs(w1 - w0).mean() * radius)
    tilt = float(np.degrees(np.arccos(np.clip(r1[2, 2], -1, 1))))
    touched = {k: v for k, v in touched.items() if k not in ("wheelchair_cushion", "wheelchair")}
    ok = along >= 0.15 and abs(arc - along) < 0.15 * along and tilt < 3.0 and side < 0.25 * along
    rows.append(dict(name="push released 10 N x 1.5 s", ok=bool(ok), along_m=round(along, 3), side_m=round(side, 3), wheel_arc_m=round(arc, 3), tilt_deg=round(tilt, 2),
                     wheel_radius_m=round(radius, 3), touched_at_m=touched))
    if verbose:
        for r in rows:
            print(("PASS  " if r["ok"] else "FAIL  ") + r["name"] + ": " + ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("name", "ok")))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default="semi")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = run(a.state)
    if a.json:
        os.makedirs(os.path.dirname(a.json), exist_ok=True)
        json.dump(rows, open(a.json, "w"), ensure_ascii=False, indent=1)
    print("all passed" if all(r["ok"] for r in rows) else "some checks failed")
    sys.exit(0 if all(r["ok"] for r in rows) else 1)
