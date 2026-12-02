"""The four robots through the common wrapper of roboaide/robots/interface.py: state() format, 50 ms averages, emergency stop entry,
Driver contract.

For each robot: a floor + the whole robot (room engine settings), placed, run 1 s, close the gripper and run 0.5 s more, then
  1. keys and units of state() agree (the key sets of top level, base, each joint, each hand and ee are the same for all four); print a comparison table;
  2. force readings: tau / force_n are the mean of the raw values of the last 25 steps (50 ms), *_raw is this step's value (Stretch uses its own average, the other three the interface's);
  3. emergency stop: estop(True) → accepted; base_velocity while pressed → rejected; estop(False) → accepted; a malformed pressed raises ValueError;
  4. Driver contract: each robot gets one out-of-range command (clipped), one malformed command (ValueError) and one group it lacks (unsupported; TIAGo has all six groups, skipped).
Run: MUJOCO_GL=egl .venv/bin/python tests/robots/test_interface.py [--json file]
"""
import json
import os
import sys
import warnings

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from roboaide.physics import model as world  # noqa: E402
from roboaide.robots import interface as lineup  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(dict(name=name, ok=bool(ok), detail=detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def scene(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_string(world.HEAD + '<worldbody><geom name="floor" type="plane" size="20 20 .1" friction="0.5 0.005 0.0001"/>'
                                         '<light pos="0 0 4" dir="0 0 -1"/></worldbody></mujoco>')
        lineup.attach(spec, name, prefix="robot/")
        model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    rob = lineup.Robot(name, model, data, prefix="robot/")
    rob.place(0.0, 0.0, 0.0)
    mujoco.mj_forward(model, data)
    return model, data, rob


def run(model, data, rob, seconds, raw_log=None):
    for _ in range(int(round(seconds / model.opt.timestep))):
        rob.step()
        mujoco.mj_step(model, data)
        if raw_log is not None:
            raw_log.append(rob._raw() if rob.name != "stretch3" else None)


def keyset(st):
    j = next(iter(st["joints"].values()))
    g = next(iter(st["grippers"].values()))
    e = next(iter(st["ee"].values()))
    return dict(top=sorted(k for k in st if k != "native"), base=sorted(st["base"]), joint=sorted(j), gripper=sorted(g), ee=sorted(e))


SIDE = dict(stretch3="right", tiago_dual="right", rby1a="right", g1="right")
ARM = dict(stretch3="arm_right", tiago_dual="arm_right", rby1a="arm_right", g1="arm_right")
MISSING = dict(stretch3="arm_left", tiago_dual=None, rby1a="hand_right", g1="head")


def one(name, table):
    model, data, rob = scene(name)
    run(model, data, rob, 1.0)
    side = SIDE[name]
    r = rob.gripper(side, 0.0, 5.0)
    raw = []
    run(model, data, rob, 0.5, raw)
    st = rob.state()
    keys = keyset(st)
    table[name] = dict(keys=keys, joints=len(st["joints"]), grippers=sorted(st["grippers"]), ee=sorted(st["ee"]),
                       units=sorted({(j["unit_q"], j["unit_tau"]) for j in st["joints"].values()}), odometry=st["base"]["odometry"],
                       wrist_ft={s: (g["wrist_ft"] is not None) for s, g in st["grippers"].items()},
                       sample=dict(base_pos=[round(x, 4) for x in st["base"]["pos"]], tilt_deg=round(st["base"]["tilt_deg"], 3),
                                   gripper={s: dict(opening_m=round(g["opening_m"], 4), force_n=round(g["force_n"], 3), force_n_raw=round(g["force_n_raw"], 3)) for s, g in st["grippers"].items()}),
                       native_top_keys=sorted(st["native"]), native_base_keys=sorted(st["native"]["base"]))
    check(f"{name} gripper command", r["status"] in ("accepted", "clipped"), f"{r['status']} {r['reason']}")
    # 50 ms average
    if name != "stretch3":
        n = rob.n_avg
        jn = max(st["joints"], key=lambda k: abs(st["joints"][k]["tau_raw"]))
        # raw holds the values after each mj_step; rob.step() records at the start of each step the value after the previous step,
        # so state() = the last n-1 recorded + the current one = the last n of raw
        expect = float(np.mean([x[("joints", jn)] for x in raw[-n:]]))
        check(f"{name} tau is the mean of the last {n} steps", abs(st["joints"][jn]["tau"] - expect) < 1e-6 * max(1.0, abs(expect)),
              f"{jn}: mean {st['joints'][jn]['tau']:.5f}, computed {expect:.5f}, this step {st['joints'][jn]['tau_raw']:.5f}")
    else:
        jn = "joint_lift"
        check(f"{name} tau uses Stretch's own 50 ms average", "tau_raw" in st["native"]["joints"][jn] and st["joints"][jn]["tau"] == st["native"]["joints"][jn]["tau"],
              f"{jn}: mean {st['joints'][jn]['tau']:.4f}, this step {st['joints'][jn]['tau_raw']:.4f}; native smoothing_s={st['native'].get('smoothing_s')}")
        s = (st["grippers"]["right"].get("controller_limits") or {}).get("overload_sentry") or {}
        check(f"{name} state() records the gripper overload protection: off by default (on by default for the manufacturer); asking 5 N holds 5 N continuously (not loosened to a fifth by the protection)",
              s.get("enabled") is False and s.get("project_default") is False and s.get("vendor_default") is True
              and r["applied"].get("overload_sentry") is False and r["applied"].get("sustained_force_n") == 5.0, f"{s}; applied={r['applied'].get('sustained_force_n')}")
    # emergency stop
    e = rob.estop(True)
    check(f"{name} emergency stop pressed", e["status"] == "accepted" and rob.state()["estop"], e["reason"][:60])
    b = rob.base_velocity(0.1, 0.0, 0.0, 1.0)
    check(f"{name} base command rejected while the emergency stop is pressed", b["status"] == "rejected", f"{b['status']}: {b['reason'][:60]}")
    e2 = rob.estop(False)
    check(f"{name} emergency stop released", e2["status"] == "accepted" and not rob.state()["estop"], f"{e2['status']}: {e2['reason'][:50]}")
    try:
        rob.estop("yes")
        check(f"{name} malformed estop argument raises ValueError", False, "not raised")
    except ValueError as err:
        check(f"{name} malformed estop argument raises ValueError", True, str(err)[:40])
    # contract
    b = rob.base_velocity(5.0, 0.0, 0.0, 0.5)
    check(f"{name} out-of-range velocity clipped", b["status"] == "clipped", f"{b['status']} applied={b['applied']}")
    try:
        rob.base_velocity(float("nan"), 0, 0, 1)
        check(f"{name} NaN raises ValueError", False, "not raised")
    except ValueError as err:
        check(f"{name} NaN raises ValueError", True, str(err)[:40])
    try:
        rob.joints("no_such_group", [0.0], 1.0)
        check(f"{name} unknown group raises ValueError", False, "not raised")
    except ValueError as err:
        check(f"{name} unknown group raises ValueError", True, str(err)[:40])
    if MISSING[name]:
        u = rob.joints(MISSING[name], [0.0] * 7, 1.0)
        check(f"{name} missing group {MISSING[name]} unsupported", u["status"] == "unsupported", u["reason"][:50])
    run(model, data, rob, 0.3)
    return st


def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    table = {}
    for name in lineup.NAMES:
        one(name, table)
    ks = {n: t["keys"] for n, t in table.items()}
    first = next(iter(ks.values()))
    check("the key sets of state() agree for all four", all(k == first for k in ks.values()), json.dumps({n: k for n, k in ks.items()}, ensure_ascii=False)[:400])
    print("\n| robot | joints | hands | joint units (q, tau) | wrist force sensor | base pose on the real robot | native base keys of the package |\n|---|---|---|---|---|---|---|")
    for n, t in table.items():
        print(f"| {n} | {t['joints']} | {', '.join(t['grippers'])} | {t['units']} | {t['wrist_ft']} | {t['odometry']['available']} ({t['odometry']['source'][:30]}…) | {', '.join(t['native_base_keys'])} |")
    print("\ncommon keys:", json.dumps(first, ensure_ascii=False))
    bad = sum(not r["ok"] for r in RESULTS)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(dict(results=RESULTS, table=table, format=lineup.STATE_FORMAT), open(a.json, "w"), ensure_ascii=False, indent=1)
    print(f"== test_interface: {len(RESULTS) - bad}/{len(RESULTS)} passed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
