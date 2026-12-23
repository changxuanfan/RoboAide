"""The simulation process: owns the MuJoCo model, the behaviour layer, the resident's body, the task's private files and
all ground truth. An agent can only talk to it through a socket.

    python -m roboaide.harness.server --run-dir runs/<id> --robot-fd N [--resume]         one agent process on an inherited socket
    python -m roboaide.harness.server --run-dir runs/<id> --listen PATH [--resume]        a Unix socket; clients come and go

Started by runner.run(); not meant to be run by hand. In the second form the runner connects first (to ask for the opening message
and, at the end, to say why the agent stopped) and the model tool's tool server connects whenever the model tool runs.
"""
import argparse
import os
import sys
import time
import traceback
from contextlib import ExitStack


def start_episode(ep, manifest, resume):
    """Resume trusted local work. Discard a failed restore before replaying from the opening."""
    from . import records
    log = ep.log
    cp = records.recovery_point(log.dir, manifest) if resume else None
    tail = records.finished_tail(log.dir, cp) if cp else None
    if cp is None or (cp["which"] == "opening" and not tail["rows"] and not tail["idle"]):
        log.note("start", pid=os.getpid(), **ep.start_info)
        ep.begin()
        return ep

    def recover(current, point, tail):
        log.mute = True
        try:
            if "runtime" in manifest and "state" not in point:
                # Reject a changed scene even if the first few poses happen
                # to match after falling back from a rejected snapshot.
                opening = next((row for row in records.records(log.dir, "note") if row["what"] == "start"), None)
                if not opening or any(opening.get(key) != current.start_info[key]
                                      for key in ("assets_digest", "model_fingerprint", "randomization")):
                    raise records.RunModeError("The recorded opening differs from the recovery scene")
            current.begin()
            # Resolve the original asset pack before restoring a changed
            # display or pose. Actual rendering waits until recovery finishes.
            if getattr(getattr(current, "cameras", None), "expected_images", None) == "lumen":
                current.b.images.bind_opening(current.b)
            if "state" in point:
                current.restore(point["state"])
                if current.last_hash != point["state_hash"]:
                    raise records.RunModeError("Snapshot state differs at the saved call")
            at = current.s["calls"]
            bad = current.catch_up(tail["rows"])
            if bad:
                raise records.RunModeError(f"Recovery differs at call {bad[0][0]}. Kept the committed log for inspection.")
            if tail.get("image_times"):
                current.cameras.wall.extend(tail["image_times"])
            if tail["idle"] is not None:
                # catch_up restores normal logging on exit. Never append during
                # replay of the final committed, call-free interval.
                log.mute = True
                idle = tail["idle"]
                steps = idle["steps"]
                if (type(steps) is not int or steps < current.s["steps"]
                        or idle["call"] != current.cur_call or current.s["over"] is not None):
                    raise records.RunModeError("Invalid idle recovery boundary")
                current._replay_steps(steps - current.s["steps"], background=True)
                current.last_hash = current.b.state_hash()
                if current.s["steps"] != steps or current.last_hash != idle["state_hash"]:
                    raise records.RunModeError("Recovery differs at the committed idle boundary")
                current.s["model_s"] = idle.get("model_s", current.s["model_s"])
                current._cp_steps = steps
            return at
        finally:
            log.mute = False

    try:
        at = recover(ep, cp, tail)
    except Exception as exc:
        if "state" not in cp:
            raise
        from .runner import build_episode
        ep.cameras.close()
        log.note("snapshot_rejected", error=type(exc).__name__)
        cp = dict(which="opening", log_bytes=0, motion_bytes=0)
        tail = records.finished_tail(log.dir, cp)
        ep = build_episode(log.dir, manifest, log=log, prewarm=True)
        at = recover(ep, cp, tail)
    log.resumed(tail["visual"])
    log.note("resume", checkpoint=cp["which"], checkpoint_calls=at, done_again=len(tail["rows"]), calls=ep.s["calls"],
             sim_time=round(ep.sim_time(), 3), pid=os.getpid(), keep=True)
    # The final call may have reached disk just before the writer died. Replay
    # verified its state while muted. Only the completion receipt is missing.
    if ep.s.get("over") is not None:
        ep._finish_recording()
    return ep


def prepare_camera(ep, manifest):
    """Only expose the control socket after the renderer has returned a real opening image."""
    kind = manifest.get("agents", {}).get("robot", {}).get("kind")
    if ep.s["over"] is not None or kind in ("scripted", "inproc") or ep.cameras.expected_images != "lumen":
        return
    # begin() and recovery may have set a handoff time. The real client hello
    # will start its clock after this barrier.
    ep._handed = None
    start = time.monotonic()
    print("Preparing cameras", flush=True)
    try:
        camera = ep.cameras.prepare()
    except Exception:
        ep.cameras.close()
        raise
    if camera:
        # Retire temporary scene and importer cycles before handing the live clock to the agent.
        import gc
        gc.collect()
        elapsed = round(time.monotonic() - start, 3)
        ep.log.note("camera_ready", camera=camera, seconds=elapsed)
        print(f"Camera ready {camera} in {elapsed}s", flush=True)


def _close_services(ep):
    # A failed simulation must release local workers without moving or
    # deleting the working files that the next segment needs for recovery.
    if (proxy := getattr(ep, "_egress", None)) is not None:
        proxy.stop()
    if ep.s["over"] is None:
        ep.cameras.close()


def main(argv=None):
    from roboaide import paths
    from roboaide.render.lumen_bundle import MissingOpening

    ap = argparse.ArgumentParser()
    paths.add_lumen_options(ap)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--robot-fd", type=int)
    ap.add_argument("--listen")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv)
    paths.configure_lumen_inputs(a.lumen_assets, a.no_lumen_cache)
    from . import records
    run_dir = a.run_dir
    try:
        manifest = records.online_manifest(run_dir)
        os.environ.setdefault("MUJOCO_GL", "egl")
        from .agent import rpc
        from .runner import build_episode
        with ExitStack() as cleanup:
            robot = rpc.Channel.from_fd(a.robot_fd) if a.robot_fd is not None else None
            if robot is not None:
                cleanup.callback(robot.close)
            ep = build_episode(run_dir, manifest, prewarm=True)
            log = ep.log
            cleanup.callback(log.close)
            ep = start_episode(ep, manifest, a.resume)
            prepare_camera(ep, manifest)
            cleanup.callback(_close_services, ep)
            if ep.continuous:
                ep.wall["start"] = time.time()
                ep._cp_at = time.monotonic()
            log.commit()
            if ep.s["over"] is None:
                if robot is not None:
                    serve(ep, robot, ep.C)
                else:
                    serve_listening(ep, a.listen, test_die=not a.resume)
        return 0
    except MissingOpening as exc:
        print(str(exc), file=sys.stderr, flush=True)
        return os.EX_NOINPUT
    except records.RunModeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except Exception:
        print(traceback.format_exc(), file=sys.stderr, flush=True)
        return 2


def serve(ep, robot, C):
    """Main loop of the robot channel. Nothing the agent sends makes the server fail: a bad message gets an error reply and is counted;
    a disconnect, a timeout or leaving without a word each count as the reason the episode ended."""
    from .agent import rpc
    bad = 0
    timeout = C.get("agent_timeout_s")
    die_after = int(os.environ.get("ROBOAIDE_TEST_DIE_AFTER_CALL", "0"))
    deadline = time.monotonic() + timeout if timeout is not None else float("inf")
    while ep.s["over"] is None:
        try:
            if ep.continuous and ep._handed is not None:
                try:
                    msg = robot.recv(0, rpc.ROBOT_REQ)
                except rpc.Timeout:
                    if time.monotonic() >= deadline:
                        raise
                    ep.idle_step()
                    continue
            else:
                limit = timeout
                if not ep.continuous:
                    limit = min(deadline - time.monotonic(), ep.wall_left(), ep.thinking_left())
                msg = robot.recv(None if limit is None else max(0., limit), rpc.ROBOT_REQ)
        except rpc.Timeout:
            if not ep.continuous:
                if ep.thinking_expired():
                    return
                if ep.wall_left() <= 0:
                    ep.external_end("wall_cap")
                    return
            ep.external_end("agent_timeout")
            return
        except rpc.Closed:
            ep.external_end("agent_crash")
            return
        except rpc.BadMessage as e:
            bad += 1
            ep.event("harness", "protocol_error", code=e.code, n=bad)
            try:
                robot.send(rpc.error(e.msg_id, e.code, e.message))
            except rpc.Closed:
                ep.external_end("agent_crash")
                return
            if bad >= C.get("max_protocol_errors"):
                ep.external_end("agent_protocol")
                return
            continue
        try:
            if msg["op"] == "hello":
                robot.send(rpc.ok(msg["id"], ep.hello()))
            elif msg["op"] == "bye":
                robot.send(rpc.ok(msg["id"], {}))
                ep.external_end("agent_stopped", msg.get("reason", ""))
                return
            else:
                if "tool" not in msg:
                    robot.send(rpc.error(msg["id"], "bad_schema", "call needs a tool"))
                    continue
                resp = ep.robot_call(msg["tool"], msg.get("args", {}), key=msg.get("key"), paused_s=msg.get("paused_s", 0.0))
                robot.send(rpc.ok(msg["id"], resp))
                if die_after and ep.s["calls"] >= die_after and ep.s["over"] is None:
                    os._exit(9)                                 # tests only: simulates the sim server being killed mid-episode (ROBOAIDE_TEST_DIE_AFTER_CALL)
                if ep.s["over"] is not None:
                    return
        except rpc.Closed:
            ep.external_end("agent_crash")
            return
        deadline = time.monotonic() + timeout if timeout is not None else float("inf")


def serve_listening(ep, path, test_die=False):
    """Serve clients that connect to the Unix socket `path` until the episode is over. Requests are handled one at a time. A client
    that disconnects is simply gone (the model tool's tool server lives only as long as the model tool runs); the episode ends by a
    call (done, a terminal rule, the budget), by a client's `bye` (the runner, when the model tool has stopped for good), or when the
    budget runs out while the model is thinking."""
    import selectors
    import socket

    from .agent import rpc
    if os.path.exists(path):
        os.unlink(path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    os.chmod(path, 0o600)
    srv.listen(8)
    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ, None)
    awaiting_client = ep.continuous
    buffered = {}
    print("listening", flush=True)                              # the runner waits for this line
    try:
        while ep.s["over"] is None:
            if ep.continuous:
                left = 0 if ep._handed is not None else None
            else:
                left = ep.wall_left()
                if ep._handed is not None:
                    left = min(left, ep.thinking_left())
            events = sel.select(0 if buffered else left)
            if buffered:
                # recv() can have consumed multiple lines from the kernel in
                # one read. Serve the next one even without another write.
                for key, _ in events:
                    buffered.pop(key.fd, None)
                events.extend((key, selectors.EVENT_READ) for key in buffered.values())
                buffered.clear()
            if not events:
                if ep.continuous:
                    ep.idle_step()
                elif ep.thinking_expired():
                    break
                elif ep.wall_left() <= 0:
                    ep.external_end("wall_cap")
                    break
                continue
            for key, _ in events:
                if key.data is None:
                    conn, _addr = srv.accept()
                    sel.register(conn, selectors.EVENT_READ, rpc.Channel(conn))
                    continue
                chan = key.data
                try:
                    msg = chan.recv(0 if ep.continuous else min(30.0, left), rpc.ROBOT_REQ)
                except rpc.Timeout:
                    if ep.continuous:
                        ep.idle_step()
                        continue
                    sel.unregister(chan.sock)
                    chan.close()
                    continue
                except rpc.Closed:
                    sel.unregister(chan.sock)
                    chan.close()
                    continue
                except rpc.BadMessage as e:
                    ep.event("harness", "protocol_error", code=e.code)
                    try:
                        chan.send(rpc.error(e.msg_id, e.code, e.message))
                    except rpc.Closed:
                        pass
                    continue
                finally:
                    if b"\n" in chan.buf:
                        buffered[key.fd] = key
                try:
                    if msg["op"] == "hello":
                        # Camera-ready workers can queue behind other launches.
                        # Only the first hello starts these clocks. An MCP client
                        # connecting later must not reset either deadline.
                        if awaiting_client:
                            ep.wall["start"] = time.time()
                            ep._cp_at = time.monotonic()
                            awaiting_client = False
                        chan.send(rpc.ok(msg["id"], ep.hello()))
                    elif msg["op"] == "bye":
                        chan.send(rpc.ok(msg["id"], {}))
                        ep.external_end(msg.get("reason") or "agent_stopped")
                    elif msg["op"] == "note":                   # the runner's record of the model tool: usage, session id, restarts
                        what = msg.get("what", "note")
                        if what in ("model_paused", "model_running"):
                            ep.pause_clock(what == "model_paused")
                        elif what == "model_waited":
                            ep.uncharge((msg.get("data") or {}).get("seconds", 0.0))
                        ep.log.note(what, **(msg.get("data") or {}))
                        ep.log.commit()
                        chan.send(rpc.ok(msg["id"], {}))
                    elif "tool" not in msg:
                        chan.send(rpc.error(msg["id"], "bad_schema", "a call needs a tool"))
                    else:
                        resp = ep.robot_call(msg["tool"], msg.get("args", {}), key=msg.get("key"), paused_s=msg.get("paused_s", 0.0))
                        die_after = int(os.environ.get("ROBOAIDE_TEST_DIE_AFTER_CALL", "0")) if test_die else 0
                        if die_after and ep.s["calls"] >= die_after and ep.s["over"] is None:
                            os._exit(9)                         # tests only: the simulation process dies before the result is delivered
                        chan.send(rpc.ok(msg["id"], resp))
                except rpc.Closed:
                    pass
                if ep.s["over"] is not None:
                    break
    finally:
        for key in list(sel.get_map().values()):
            if key.data is not None:
                key.data.close()
        sel.close()
        srv.close()
        if os.path.exists(path):
            os.unlink(path)


if __name__ == "__main__":
    sys.exit(main())
