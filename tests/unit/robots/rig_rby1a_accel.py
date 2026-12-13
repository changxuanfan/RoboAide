"""Base acceleration: how much is physically possible (hard acceleration, hard braking, fast turning in place), in two postures (arms
tucked; both arms stretched forward horizontally holding 3 kg each).

The commanded acceleration limit is set by the caller with SDK semantics (Driver.set_base_acceleration); here it is set in steps from
0.5 to 5 m/s² (angular 1 to 10 rad/s²), recording: peak body tilt, minimum wheel load of drive wheels and casters (zero = wheel
lifted), drive wheel slip (rim speed − forward speed of the wheel centre), the acceleration actually reached, and whether it fell.

    .venv/bin/python -m tests.unit.robots.rig_rby1a_accel      # → accel.json in OUT
"""
import json
import math
import os
import sys
import tempfile

import mujoco
import numpy as np

from roboaide.robots.rby1a import patch

from . import rig_rby1a

OUT = os.path.join(tempfile.gettempdir(), "roboaide-tests", "robots/rby1a")
LINEAR = (0.5, 1.0, 2.0, 3.0, 5.0)
ANGULAR = (1.0, 2.0, 5.0, 10.0)
ARMS_FORWARD = dict(right_arm_0=-1.5708, right_arm_1=-0.35, right_arm_3=0.0, left_arm_0=-1.5708, left_arm_1=0.35, left_arm_3=0.0)
PAYLOAD = 3.0
LIFT_N = 1.0                  # a wheel load below this counts as off the ground
SLIP_M_S = 0.02               # a difference between rim and wheel centre speed (20 ms average) above this counts as slipping: measured 0.003-0.009 without slip, 0.045 and more with slip
# wheel load and slip are judged on 20 ms moving averages: between the small casters and the floor, contact at the 1 µm level
# comes and goes for single steps (2 ms) (numerical micro-jumps), which is not a lifted wheel
WINDOW_S = 0.02


def robot_spec(payload=0.0):
    spec = patch.build()
    if payload > 0:
        for side in ("right", "left"):
            ft = spec.body(f"ft_sensor_{side}")
            p = list(spec.site(patch.SITES[f"ee_{side}"]).pos)
            b = ft.add_body(name=f"payload_{side}", pos=p)
            b.mass, b.inertia, b.explicitinertial = payload, [2e-3, 2e-3, 2e-3], True
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.04, 0.04], contype=0, conaffinity=0, group=2, rgba=[0.8, 0.3, 0.2, 1])
    return spec


class Probe:
    def __init__(self, m, d, drv):
        self.m, self.d, self.drv = m, d, drv
        P = rig_rby1a.PREFIX
        self.group = {}
        for g in range(m.ngeom):
            n = m.body(m.geom_bodyid[g]).name.replace(P, "")
            if n in ("wheel_l", "wheel_r"):
                self.group[g] = n
            elif n.startswith("caster_l_wheel"):
                self.group[g] = "caster_l"
            elif n.startswith("caster_r_wheel"):
                self.group[g] = "caster_r"
        self.wheel_body = {k: m.body(P + k).id for k in ("wheel_l", "wheel_r")}
        self.floor = m.geom("floor").id
        self.reset()

    def reset(self):
        self.loads = {k: [] for k in ("wheel_l", "wheel_r", "caster_l", "caster_r")}
        self.tilt = 0.0
        self.slips = []
        self.v_hist, self.w_hist = [], []

    def sample(self):
        m, d, drv = self.m, self.d, self.drv
        load = {k: 0.0 for k in self.loads}
        f = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g = c.geom2 if c.geom1 == self.floor else c.geom1 if c.geom2 == self.floor else -1
            if g in self.group:
                mujoco.mj_contactForce(m, d, i, f)
                load[self.group[g]] += f[0]
        for k, v in load.items():
            self.loads[k].append(v)
        self.tilt = max(self.tilt, math.degrees(math.acos(min(1.0, d.xmat[drv.base_body][8]))))
        R = d.xmat[drv.base_body].reshape(3, 3)
        res = np.zeros(6)
        sl = 0.0
        for k, wv in zip(("wheel_l", "wheel_r"), drv.wheel_v):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.wheel_body[k], res, 0)
            v_fwd = float(R[:, 0] @ res[3:])
            sl = max(sl, abs(d.qvel[wv] * patch.WHEEL_R - v_fwd))
        self.slips.append(sl)
        st = drv.state()["base"]
        self.v_hist.append(st["vx"])
        self.w_hist.append(st["wz"])

    def result(self, dt):
        def peak_rate(h):
            h = np.array(h)
            k = max(1, int(0.05 / dt))
            return float(np.max(np.abs(h[k:] - h[:-k])) / (k * dt)) if len(h) > k else 0.0
        w = max(1, int(round(WINDOW_S / dt)))
        smooth = lambda x: np.convolve(np.asarray(x, float), np.ones(w) / w, mode="valid") if len(x) >= w else np.asarray(x, float)
        min_load = {k: float(smooth(v).min()) for k, v in self.loads.items()}
        raw_min = {k: float(np.min(v)) for k, v in self.loads.items()}
        slip = float(smooth(self.slips).max())
        lifted = [k for k, v in min_load.items() if v < LIFT_N]
        return dict(tilt_peak_deg=round(self.tilt, 2), min_load_n={k: round(v, 1) for k, v in min_load.items()},
                    single_step_min_load_n={k: round(v, 1) for k, v in raw_min.items()}, lifted=lifted,
                    slip_peak_m_s=round(slip, 4), single_step_slip_peak_m_s=round(float(np.max(self.slips)), 4), slipped=bool(slip > SLIP_M_S),
                    achieved_lin_acc_m_s2=round(peak_rate(self.v_hist), 2), achieved_ang_acc_rad_s2=round(peak_rate(self.w_hist), 2),
                    fell=bool(self.tilt > 30.0))


def _run(m, d, drv, probe, seconds):
    for _ in range(int(round(seconds / m.opt.timestep))):
        drv.step()
        mujoco.mj_step(m, d)
        probe.sample()


def case(posture, kind, a):
    spec = robot_spec(PAYLOAD if posture == "arms_forward_3kg" else 0.0)
    m, d, drv = rig_rby1a.scene(robot_spec=spec, home=False)
    drv.set_pose(dict(patch.HOME, **(ARMS_FORWARD if posture == "arms_forward_3kg" else {})))
    rig_rby1a.run(m, d, drv, 0.5)
    pr = Probe(m, d, drv)
    if kind == "accelerate":
        drv.set_base_acceleration(a, 1.0)
        drv.base_velocity(1.5, 0, 0, 1.0)
        pr.reset()
        _run(m, d, drv, pr, 1.5 / a + 1.0)
    elif kind == "brake":
        drv.set_base_acceleration(1.0, 1.0)
        drv.base_velocity(1.5, 0, 0, 60.0)
        rig_rby1a.run(m, d, drv, 2.5)
        drv.set_base_acceleration(a, 1.0)
        drv.base_velocity(0.0, 0, 0, 1.0)
        pr.reset()
        _run(m, d, drv, pr, 1.5 / a + 1.0)
    else:                                              # spin: turn in place up to 2 rad/s fast, then stop with the same angular acceleration
        drv.set_base_acceleration(5.0, a)
        drv.base_velocity(0.0, 0, 2.0, 0.5)
        pr.reset()
        _run(m, d, drv, pr, 2 * 2.0 / a + 1.5)
    r = pr.result(m.opt.timestep)
    r.update(posture=posture, kind=kind, accel_limit=a)
    return r


def main(argv=()):
    rows = []
    for posture in ("home", "arms_forward_3kg"):
        for kind, levels in (("accelerate", LINEAR), ("brake", LINEAR), ("spin", ANGULAR)):
            for a in levels:
                r = case(posture, kind, a)
                rows.append(r)
                print(json.dumps(r, ensure_ascii=False), flush=True)
    summary = {}
    for posture in ("home", "arms_forward_3kg"):
        for kind in ("accelerate", "brake", "spin"):
            ok = [r["accel_limit"] for r in rows if r["posture"] == posture and r["kind"] == kind and not r["lifted"] and not r["slipped"] and not r["fell"]]
            bad = [r["accel_limit"] for r in rows if r["posture"] == posture and r["kind"] == kind and (r["lifted"] or r["slipped"] or r["fell"])]
            summary[f"{posture}/{kind}"] = dict(no_lift_no_slip_up_to=max(ok) if ok else None, first_bad=min(bad) if bad else None,
                                                achieved_max=max(r["achieved_lin_acc_m_s2" if kind != "spin" else "achieved_ang_acc_rad_s2"]
                                                                 for r in rows if r["posture"] == posture and r["kind"] == kind))
    out = dict(note="commanded acceleration limit set by the caller (SDK semantics, default 5 m/s² / 1 rad/s²); wheel motor output limit 12.7 N·m (derived); wheel-floor friction 0.8 (rubber_wheel) on laminate floor",
               lift_threshold_n=LIFT_N, slip_threshold_m_s=SLIP_M_S, summary=summary, rows=rows)
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(os.path.join(OUT, "accel.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
