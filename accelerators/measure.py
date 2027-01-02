"""Run a controlled development probe. No cameras, model inference or success claim."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from robocare import paths
from robocare.acceleration import configure
from robocare.harness import runner


def fingerprint(b):
    import mujoco

    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    m, d = b.model, b.data
    x = np.empty(mujoco.mj_stateSize(m, spec))
    mujoco.mj_getState(m, d, x, spec)
    if not np.isfinite(x).all() or b.unstable:
        raise RuntimeError("Invalid physical state")
    h = hashlib.sha256(x)
    for a in (
        d.tree_asleep,
        d.qacc,
        d.qfrc_constraint,
        d.contact.geom,
        d.contact.dist,
        d.contact.frame,
        d.contact.pos,
        d.efc_force,
        d.sensordata,
    ):
        h.update(a.tobytes())
    return h.hexdigest()


class Probe:
    def __init__(self, kitchen, audit, profile=False):
        self.profile = profile
        self.durations = []
        self.audit = audit
        self.ticks = []
        self.boundaries = []
        state = ("state", {})
        wait = ("wait", {"seconds": 0.2})

        def head(pan, tilt, seconds):
            return "joints", dict(group="head", positions=[pan, tilt], duration=seconds)

        if kitchen:
            self.steps = 6700
            self.calls = [
                state,
                head(0.9, -0.12, 0.83),
                state,
                head(0.22, -0.03, 0.74),
                ("base_velocity", dict(vx=0.415, vy=0, wz=0, duration=1.95)),
                state,
                ("base_velocity", dict(vx=0, vy=0, wz=0.74, duration=1.86)),
                ("wait", {"seconds": 0.5}),
                state,
                ("done", {}),
            ]
        else:
            self.steps = 1840
            self.calls = (
                [state, head(0.05, -0.3, 0.2), state, head(0.0, -0.3, 0.2), state] + [wait] * 7 + [state, ("done", {})]
            )

    def run(self, client):
        ep = client.ep
        client.hello()
        ep.pause_clock(True)
        b = ep.b
        self.scope = "home" if getattr(b.sim, "rooms", None) else "room"
        self.bodies = b.model.nbody
        self.dt = b.dt
        self.phase = getattr(getattr(b.sim, "primary", b.sim), "k", 0)
        orig = b.step

        def checked():
            orig()
            self.ticks.append(fingerprint(b))

        def devices():
            t = time.perf_counter_ns()
            step_devices()
            self.device_ns = time.perf_counter_ns() - t

        def timed():
            self.device_ns = 0
            t = time.perf_counter_ns()
            orig()
            self.durations.append((time.perf_counter_ns() - t, self.device_ns))

        if self.audit:
            b.step = checked
        elif self.profile:
            step_devices = b.sim.step
            b.sim.step = devices
            b.step = timed
        try:
            for op, payload in self.calls:
                tool, args = (op, payload) if op in ("wait", "done") else ("robot", dict(op=op, data=payload))
                ep.pause_clock(False)
                reply = client.call(tool, args)
                ep.pause_clock(True)
                if tool != "done" and (not reply["result"]["ok"] or reply.get("finished")):
                    raise RuntimeError(f"Unexpected response to {op}")
                self.boundaries.append(fingerprint(b))
        finally:
            if self.audit or self.profile:
                b.step = orig
            if self.profile:
                b.sim.step = step_devices
        if ep.s["steps"] != self.steps or ep.s["over"] != "done":
            raise RuntimeError("Incomplete probe")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--engine", choices=("rm", "official"))
    for flag in ("debug", "kitchen", "audit"):
        parser.add_argument("--" + flag, action="store_true")
    parser.add_argument(
        "--idle-task", metavar="ID", help="Wait for 5000 steps in a catalog opening without robot commands"
    )
    parser.add_argument("--single-room", action="store_true", help="Use the standalone layout for an S task")
    parser.add_argument("--drive-home", action="store_true", help="Run the 6700-step driving script in HOME")
    parser.add_argument("--profile", action="store_true", help="Measure backend and device times separately")
    parser.add_argument("--extra-waits", type=int, default=0, help="Append this many 200-step waits")
    args = parser.parse_args()
    if args.extra_waits < 0:
        parser.error("Negative wait count.")
    if args.audit and args.profile:
        parser.error("Measure timing separately from state hashing.")
    if sum(map(bool, (args.kitchen, args.drive_home, args.idle_task))) > 1:
        parser.error("Choose one of --kitchen, --drive-home and --idle-task")
    if args.single_room and not (args.kitchen or (args.idle_task or "").upper().startswith("S")):
        parser.error("--single-room requires --kitchen or --idle-task with an S request")
    runtime = configure(args.engine)
    folder = "s02/tasks/s02-02" if args.kitchen else "home/tasks/h02-04"
    task = str(Path(paths.ROOT) / "benchmark" / folder)
    probe = Probe(args.kitchen or args.drive_home, args.audit, args.profile)
    episode = 0
    if args.idle_task:
        from robocare.harness.offline import _opening

        task, episode = _opening(args.idle_task, None)
        probe.calls = [("wait", {"seconds": 0.2}) for _ in range(25)] + [("done", {})]
        probe.steps = 5000
    args.out.mkdir(parents=True, exist_ok=False)
    probe.calls[-1:-1] = [("wait", {"seconds": 0.2})] * args.extra_waits
    probe.steps += 200 * args.extra_waits
    options = dict(threads=args.threads, images="mujoco")
    if args.single_room:
        options["full_home"] = False
    begin = time.monotonic()
    result, ep, path = runner.run_inproc(
        task,
        probe,
        episode=episode,
        runs_root=str(args.out.resolve()),
        run_id="episode",
        scene_options=options,
        debug=args.debug,
    )
    summary = dict(
        scope=probe.scope,
        bodies=probe.bodies,
        dt=probe.dt,
        runtime=runtime,
        engine=runner._mujoco_version(),
        options=vars(args),
        steps=probe.steps,
        loop_s=ep.wall["loop"],
        elapsed_s=time.monotonic() - begin,
        rtf=probe.steps * probe.dt / ep.wall["loop"],
        terminated=result["terminated"],
        boundaries=probe.boundaries,
        motion=hashlib.sha256((Path(path) / "motion.bin").read_bytes()).hexdigest(),
    )
    if args.profile:
        from tools.verify_physics import profile_ms

        samples = np.asarray(probe.durations, dtype=np.int64)
        if samples.shape != (probe.steps, 2):
            raise RuntimeError("Incomplete step timing")
        np.savez(args.out / "steps.npz", backend_ns=samples[:, 0], devices_ns=samples[:, 1])
        summary["profile_ms"] = profile_ms(samples, probe.phase, summary["loop_s"])
    if args.audit:
        (args.out / "ticks").write_text("\n".join(probe.ticks))
    (args.out / "timing.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, default=str))


if __name__ == "__main__":
    main()
