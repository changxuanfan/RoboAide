"""One episode: time semantics, budget, motion, logs, checkpoints and termination. Used only in the sim server process (or
in the in-process mode of tests and replay).

New live Lumen sessions advance the same physics loop between calls and during camera and Python work.
Only the owner touches mutable physics. Recovery replays recorded step counts, independent of rendering and wall time.
Scripted, legacy and stand-in controls advance on explicit actions and waits.
  - The resident is a passive body: he does not move by himself, speak or listen. The whole task is given at the start.
  - A tool runs in the physics loop until the robot layer says it is finished or the tool's time limit is exceeded.
  - done takes no budget; the episode ends right after the call. done returns only {"finished": true}.
"""
import copy
import hashlib
import math
import os
import time
from typing import Any, NotRequired, TypedDict

from . import rules
from .agent.schema import check_json_schema, suggest
from .agent.util import text as prompt
from .agent.util import to_plain
from .records import MOTION_STEPS, EpisodeRecords, matches_tick

WORKSPACE = "workspace"            # the model's own folder inside the episode folder

HARNESS_TOOLS = [
    dict(name="look", description=prompt("tools/look"), harness=True,
         parameters=dict(type="object", properties=dict(cameras=dict(type="array", items=dict(type="string"))), required=["cameras"], additionalProperties=False)),
    dict(name="wait", description=prompt("tools/wait"), harness=True,
         parameters=dict(type="object", properties=dict(seconds=dict(type="number", minimum=0.1, maximum=rules.CONSTANTS["wait_long_max_s"][0])), required=["seconds"], additionalProperties=False)),
    dict(name="report", description=prompt("tools/report"), harness=True,
         parameters=dict(type="object", properties=dict(quantity=dict(type="string", maxLength=40), value=dict(type="number"), unit=dict(type="string", maxLength=12),
                                                        todo=dict(type="string", enum=list(rules.TODO_KINDS)), item=dict(type="string", maxLength=60), where=dict(type="string", maxLength=60),
                                                        note=dict(type="string", maxLength=1024)), additionalProperties=False)),
    dict(name="done", description=prompt("tools/done"), harness=True,
         parameters=dict(type="object", properties={}, additionalProperties=False)),
]


def _finite(value):
    """A JSON-like value with NaN and infinity (which Python's JSON reader accepts) replaced by their names as strings: they would
    poison the physics and cannot be written to the log. A call that carried one is refused; the log keeps the text form."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _depth_receipt(folder, backend, args, response):
    """Bind an online depth result to the camera's actual NPY before returning the workspace.

    Never follow a path from a tool response. A missing receipt prevents archive conversion,
    not delivery of the robot's original reply. The sealer must also reject reused paths.
    """
    import io
    import re
    import stat
    from contextlib import ExitStack

    import numpy as np

    from roboaide.robots.cameras import depth_stream
    from roboaide.robots.tool_layer import LineupLayer, depth_cameras

    robot = backend.robot
    result = response.get("result") if isinstance(response, dict) else None
    if not isinstance(robot, LineupLayer) or not isinstance(result, dict) or result.get("ok") is not True:
        return None
    try:
        if robot.b is not backend or backend.workspace_robot != os.path.join(folder, WORKSPACE):
            return None
        camera, turn = args["data"]["camera"], result["turned_quarters"]
        number = robot._nd
        width, height = depth_cameras(robot.rob.name)[depth_stream(robot.rob.name, camera)][:2]
        if type(number) is not int or number < 1 or type(turn) is not int or not 0 <= turn <= 3:
            return None
        name = f"depth_{number:04d}_{camera}.npy"
        shape = [width, height] if turn % 2 else [height, width]
        if (result["camera"] != camera or result["path"] != "images/" + name
                or result["dtype"] != "float32" or result["unit"] != "m (z along the optical axis)"
                or result["shape"] != shape or any(type(n) is not int for n in result["shape"])):
            return None
        # The camera saves a contiguous float32 matrix. Recreate only the short, fixed
        # header so no file-supplied dtype, shape or length controls allocation.
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(header, dict(descr="<f4", fortran_order=False, shape=tuple(shape)))
        size = header.tell() + 4 * width * height
        with ExitStack() as stack:
            def directory(path, parent=None):
                handle = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
                stack.callback(os.close, handle)
                return handle

            root = directory(folder)
            # run_code.neutral_workspace intentionally relocates the active workspace.
            if stat.S_ISLNK(os.stat(WORKSPACE, dir_fd=root, follow_symlinks=False).st_mode):
                target = os.readlink(WORKSPACE, dir_fd=root)
                if not re.fullmatch(r"/var/tmp/ws-[a-z0-9_]+", target):
                    return None
                workspace = directory(target)
                owner = os.fstat(workspace)
                if owner.st_uid != os.getuid() or owner.st_mode & 0o077:
                    return None
            else:
                workspace = directory(WORKSPACE, root)
            images = directory("images", workspace)
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=images)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid() or info.st_size != size:
                return None
            with os.fdopen(fd, "rb", closefd=False) as stream:
                data = stream.read(size + 1)
            if len(data) == size and data.startswith(header.getvalue()):
                return hashlib.sha256(data).hexdigest()
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None
    return None


class _EpisodeState(TypedDict):
    """Mutable episode fields shared by live calls, replay and recovery."""
    calls: int
    over: str | None
    done: bool
    next_input: float
    steps: int
    t0: float
    reports: list[dict]
    last_key: str | int | None
    last_resp: dict | None
    model_s: float
    sound_seq: NotRequired[int]
    previous_sounds: NotRequired[tuple[int, list[float], float, list[dict]]]
    robot_leaks: NotRequired[list[dict]]


class Episode:
    depth_archive = None  # Set only by the development batch runner for a selected archive.
    _replaying = False
    _check_depth_tail = False
    continuous = False
    _blocked_steps = 0
    _repeat_blocked = 0
    _wait_end = None

    def __init__(self, task, backend, log=None, realized=None, overrides=None, observation=None, tool_profile=None, budget=None,
                 *, debug=False):
        if type(debug) is not bool:
            raise TypeError("debug must be a boolean")
        self.debug = debug
        self.recording: dict[str, Any] | None = None
        self.task, self.b, self.log = task, backend, log or EpisodeRecords()
        if debug and self.log.dir:
            from functools import partial

            from .media import depth
            backend.record_depth = partial(depth, self.log)
        self.C = task.constants
        for k, v in (overrides or {}).items():                 # constant overrides recorded in the manifest
            self.C.table[k] = dict(self.C.table[k], value=v, source="manifest")
        self.realized = realized or {}
        # Continuous time limits the two clocks independently; wall_cap_s is the guard against a stuck run. Both come from the
        # manifest (the benchmark's constants unless a development run changed them). The number of calls is not limited.
        self.budget = dict(time_s=float(self.C.get("episode_budget_s")), wall_cap_s=float(self.C.get("wall_cap_s")))
        self.budget.update(budget or {})
        self._handed = None                                    # wall time at which the model was last handed something to act on
        self._uncharged = 0.0                                  # seconds since then that the model service was down (reported by the runner)
        profile = self.profile = tool_profile or task.public["tool_profile"]
        from .observe import Cameras
        self.observation = observation or task.public.get("observation", "camera")
        # the image backend comes from the scene; without one, MuJoCo offscreen rendering
        self.cameras = Cameras(self, self.observation, images=getattr(backend, "images", None))
        # the line-up robot layer saves depth into the model's workspace
        backend.workspace_robot = os.path.join(self.log.dir, WORKSPACE) if getattr(self.log, "dir", None) else None
        backend.obs_condition = self.observation
        cam_prop = dict(type="array", items=dict(type="string", enum=self.cameras.names()))
        standin = profile.startswith("standin")
        self.tools = copy.deepcopy(HARNESS_TOOLS)
        wait = next(t for t in self.tools if t["name"] == "wait")
        wait["parameters"]["properties"]["seconds"]["maximum"] = self.C.get("wait_long_max_s")
        rq = task.public.get("report_quantities")
        if rq:                                                  # the task lists the quantities to report: quantity must be one of them (so the names match)
            rt = next(t for t in self.tools if t["name"] == "report")
            props = dict(rt["parameters"]["properties"], quantity=dict(type="string", enum=list(rq)))
            rt["parameters"] = dict(rt["parameters"], properties=props)
        # the code tool of the line-up robot layer: the networked version (sandboxed like RoboTeam's, with the public internet and GPU opened up)
        if getattr(backend.robot, "CODE_NET", False):
            from .run_code import NET_LIMITS
            self.tools.append(dict(name="run_code", harness=True, description=prompt("tools/run_code_net", timeout_default_s=NET_LIMITS["timeout_default_s"],
                                                                              timeout_max_s=NET_LIMITS["timeout_max_s"], workspace_max_gb=f"{NET_LIMITS['workspace_max_gb']:g}"),
                parameters=dict(type="object", properties=dict(code=dict(type="string"), timeout_s=dict(type="number", minimum=1, maximum=NET_LIMITS["timeout_max_s"])),
                                required=["code"], additionalProperties=False)))
        elif (task.public.get("code_tool") or getattr(backend.robot, "CODE_TOOL_DEFAULT", False)):
            self.tools.append(dict(name="run_code", harness=True, description=prompt("tools/run_code"),
                                   parameters=dict(type="object", properties=dict(code=dict(type="string")), required=["code"], additionalProperties=False)))
        if self.observation == "ground_truth":                    # control condition: ground truth given directly (not an official condition)
            self.tools.append(dict(name="observe_truth", harness=True, description=prompt("tools/observe_truth"),
                                   parameters=dict(type="object", properties={}, additionalProperties=False)))
        for t in backend.robot.tool_specs(profile):
            if t.get("test_only") and not standin:                  # test-only tools (observe, which returns ground truth) stay out of the official profiles
                continue
            t = dict(t)
            if self.cameras.names() and t["parameters"].get("type") == "object":      # action tools may take cameras: a picture at the moment they finish
                t["parameters"] = dict(t["parameters"], properties=dict(t["parameters"].get("properties", {}), cameras=cam_prop))
            self.tools.append(t)
        self.toolmap = {t["name"]: t for t in self.tools}
        # Kinds of tool profile: standin_* are test stand-ins; skill profiles that take object names count only as a "truth-assisted" control;
        # in the official profiles (pose level, joint level, geometric quantities given by the model itself) descriptions and results must not
        # contain ground truth. Tool descriptions are checked only for object names: a distance among the arguments is a quantity the model gives
        names_in_schema = self._truth_in([t for t in self.tools if not t.get("harness")], coords=False, dist=False)
        self.profile_kind = "test_standin" if standin else ("truth_assisted" if names_in_schema or self.observation == "ground_truth" else "formal")
        self.guard = self.profile_kind == "formal"
        self.manual = backend.robot.manual(profile)
        # Observation tools: they do not advance the simulation. The harness's own, plus those the robot layer declares as not moving
        # (observation_tools(); a robot layer that declares none has all its tools treated as actions)
        self.obs_tools = {"look", "run_code", "observe_truth", "report"} | set(getattr(backend.robot, "observation_tools", lambda: ())())
        c = self.C.get
        images = getattr(backend, "images", None)
        self._stream = getattr(images, "submit", None) if getattr(images, "realtime", True) else None
        self._dt_input = .010
        self._think = c("think_latency_s")
        self.s = _EpisodeState(calls=0, over=None, done=False, next_input=0.0, steps=0, t0=0.0, reports=[], last_key=None, last_resp=None, model_s=0.0)
        self._checkpoints = bool(self.log.dir)
        self._cp_every = float(c("checkpoint_every_s"))
        if not math.isfinite(self._cp_every) or self._cp_every < 0:
            raise ValueError("checkpoint_every_s must be finite and nonnegative")
        self._cp_at = None
        self._cp_steps = 0
        self._layout = None
        backend.speed_window = c("g2_speed_window_s")
        self._vmax = 0.0                                           # largest link speed measured during the current tool call
        self.cur_call = 0
        self.wall = dict(step=0.0, loop=0.0, start=time.time())
        self.hash_mismatch = []

    # ---------------- start ----------------
    def begin(self):
        b, s = self.b, self.s
        s["t0"] = b.t
        if hasattr(b.robot, "set_clock"):
            b.robot.set_clock(self.sim_time)                 # times in the robot layer's results follow the episode's clock (both from the start of the episode)
        s["next_input"] = b.t
        snd = getattr(getattr(b, "sim", None), "fields", {}).get("sound")
        s["sound_seq"] = snd.s["n"] if snd is not None else 0      # sounds made while the room was set up are not heard by the robot
        self._warm_hand = getattr(b, "info", {}).get("robot") == "g1"
        self._capture_tick(b.t)
        self._frame(force=True)
        self._start_recovery()
        return self.hello()

    def _start_recovery(self):
        if self._checkpoints:
            if hasattr(self.b, "prepare_recovery"):
                self.b.prepare_recovery()
            self._cp_at = time.monotonic()

    def _frame(self, force=False):
        """Write on the integer step grid, including a partial interval at termination."""
        b = self.b
        if self._layout is None:
            d = b.data
            self._layout = f"qpos:{d.qpos.size},mocap_pos:{d.mocap_pos.size},mocap_quat:{d.mocap_quat.size}"
            from roboaide.render.visual_channels import frame_reader
            self._visual_frame = frame_reader(b)
        start, steps = self.s["t0"], self.s["steps"]
        if self.log.dir and not matches_tick(b.t, start, steps):
            raise ValueError("Physics clock does not match the recorded 1 ms steps")
        self.log.frame(start + steps / 1000, b.motion_vector, self._visual_frame, self._layout, force)

    def _checkpoint(self, *, idle=False):
        """Zero saves every completed action with physics progress. Other intervals use wall time."""
        if (not self._checkpoints or self._replaying or self.log.mute or self.s["over"] is not None
                or self._cp_at is None or self._cp_steps == self.s["steps"]
                or time.monotonic() - self._cp_at < self._cp_every):
            return
        # A checkpoint samples the open wait. Settling it here would split a
        # retry across two intervals and discard credit before or after the save.
        started = time.time() if idle else None
        try:
            if idle:
                model = self._model_time(started)
                self.last_hash = self.b.state_hash()
                self.log.idle(self.cur_call, self.s["steps"], self.last_hash, model_s=model)
            state = self.capture()
            if idle:
                state["episode"]["model_s"] = model
            self.log.checkpoint(state, self.last_hash)
            self._cp_steps = self.s["steps"]
        except Exception as exc:
            # A failed optional snapshot must not invalidate an already committed call.
            self.log.note("recovery_save_failed", call=self.cur_call, error=type(exc).__name__)
        self._cp_at = time.monotonic()
        if idle and self._handed is not None:
            self._handed += time.time() - started

    def hello(self):
        """The opening message for the robot agent: the public task content, the tools, the budget. Nothing private."""
        if self._handed is None:
            self._handed = time.time()                          # the model's own time runs from here to its first call
        p = self.task.public_payload()
        p["manual"] = (p.get("manual") or "") + ("\n\n" if p.get("manual") else "") + self.manual
        p.update(tool_profile=self.profile, budget=dict(self.budget), profile_kind=self.profile_kind, cameras=self.cameras.public(), observation=self.observation)
        return dict(task=p, tools=[{k: v for k, v in t.items() if k in ("name", "description", "parameters")} for t in self.tools],
                    calls_done=self.s["calls"], finished=self.s["over"] is not None)

    def sim_time(self):
        return self.b.t - self.s["t0"]

    def used(self):
        """Continuous runs have independent limits on simulation and model time."""
        if self.continuous:
            return max(self.sim_time(), self.s["model_s"])
        return self.sim_time() + self.s["model_s"]

    def _model_time(self, now):
        pending = 0. if self._handed is None else max(0.0, now - self._handed - self._uncharged)
        return self.s["model_s"] + pending

    def thinking_left(self):
        model = self._model_time(time.time())
        spent = max(self.sim_time(), model) if self.continuous else self.sim_time() + model
        return max(0., self.budget["time_s"] - spent)

    def wall_left(self):
        """Remaining wall-clock guard while waiting for input in a stepped run."""
        return max(0., self.budget["wall_cap_s"] - (time.time() - self.wall["start"]))

    def idle_step(self):
        """One owner for all mjData writes. Poll the command socket between steps."""
        if self._handed is None or self.thinking_expired():
            return
        reason = self._advance(.001, background=True)
        if reason or time.time() - self.wall["start"] >= self.budget["wall_cap_s"]:
            self.pause_clock(True)
            self.external_end(reason or "wall_cap")
        elif self._cp_every > 0:
            self._checkpoint(idle=True)

    def during(self, work, *, camera=False):
        """Run one isolated blocking operation while the owner keeps stepping."""
        if not self.continuous or self._replaying or self.s["over"] is not None:
            return work()
        from concurrent.futures import ThreadPoolExecutor
        start = self.s["steps"]
        with ThreadPoolExecutor(1, thread_name_prefix="observation") as pool:
            future = pool.submit(work)
            reason = self._advance(float("inf"), until=future.done, background=True, camera=camera)
            result = future.result()
        self._blocked_steps += self.s["steps"] - start
        if reason:
            self._end(reason)
        return result

    # ---------------- events ----------------
    def event(self, src, kind, **kw):
        ev = dict(t=round(self.b.t, 4), call=self.cur_call, src=src, type=kind, **kw)
        self._record(ev)

    def _record(self, ev):
        if ev["src"] == "harness" and ev["type"] == "episode_end":
            self.log.event(ev)

    def _truth_in(self, obj, coords=True, dist=True):
        """Whether content to be sent to the robot contains ground truth: object names, coordinate triples, distances to the person. Returns a list
        of findings. coords=False skips coordinate triples: the results of an official robot layer contain the robot's own end-effector position
        and camera poses (proprioception, not ground truth)."""
        import json as _j
        import re as _re
        text = _j.dumps(to_plain(obj), ensure_ascii=False)
        out = [f"object name {n}" for n in sorted(self.b.objects) if len(n) >= 3 and n in text and _re.search(r"(?<![A-Za-z0-9_])" + _re.escape(n) + r"(?![A-Za-z0-9_])", text)][:5]
        if coords and _re.search(r"\[\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*,\s*-?\d+\.\d+\s*\]", text):
            out.append("coordinate triple")
        if dist and _re.search(r'"(min_dist|dist|distance|proximity|closing)[a-z_]*"', text):
            out.append("distance to the person")
        return out

    # ---------------- physics loop ----------------
    def _replay_steps(self, steps, *, background=False):
        # These gaps were measured in integer physics steps. Accumulated mjData.time
        # can drift by more than the seconds-based tolerance even in a one-minute gap.
        end = self.s["steps"] + steps
        self._advance(float("inf"), until=lambda: self.s["steps"] >= end, background=background)

    def _advance(self, seconds, until=None, *, background=False, camera=False):
        b, s = self.b, self.s
        t_end = b.t + seconds - 1e-9
        t_max = s["t0"] + self.budget["time_s"] - (0 if self.continuous else s["model_s"])
        reason = None
        pc = time.perf_counter
        w0 = pc()
        acc = 0.0
        step = b.step
        submit = self._stream if not camera and not self._replaying and not self.log.mute else None
        while s["over"] is None and b.t < t_end:
            if until is not None and until():
                break
            a = pc()
            step()
            acc += pc() - a
            s["steps"] += 1
            if b.unstable:                                    # the physics diverged (NaN / exploding velocities): end this episode now, and record the reason
                self.event("harness", "sim_unstable", steps=s["steps"])
                reason = "sim_unstable"
                break
            t = b.t
            if t >= s["next_input"]:
                self._capture_tick(t)
            if submit:
                submit(b)
            if s["steps"] % MOTION_STEPS == 0:
                self._frame()
            if t >= t_max and s["over"] is None and not s["done"]:
                reason = "budget_time"
                break
        if reason and not background:
            self._end(reason)
        if submit and not background and s["over"] is None:
            self._stream(b, endpoint=True)
        self.wall["step"] += acc
        self.wall["loop"] += pc() - w0
        return reason

    def _record_sounds(self):
        for event in self.b.drain_events():
            if event.get("type") == "sound":
                self.log.event(event)

    def _capture_tick(self, t):
        """Record sound changes and update the tool response speed."""
        b = self.b
        self.s["next_input"] = t + self._dt_input - 1e-9
        if self._warm_hand and self.sim_time() >= .01 - 1e-9:
            if hasattr(b.robot, "_ee_world"):
                b.robot._ee_world()
            self._warm_hand = False
        self._record_sounds()
        b.last_speed = b.robot_speed()
        self._vmax = max(self._vmax, b.last_speed)

    # ---------------- one call of the robot ----------------
    def _log_call(self, row):
        if (self.depth_archive == "quantized" and not self._replaying and self.log.dir and not self.log.mute
              and row["tool"] == "robot" and isinstance(row["args"], dict) and row["args"].get("op") == "depth"):
            digest = _depth_receipt(self.log.dir, self.b, row["args"], row["response"])
            if digest is not None:
                row["depth_sha256"] = digest
        self.log.call(row)

    def robot_call(self, tool, args, key=None, paused_s=0.0):
        """One tool call of the robot. `key` (optional, any string the caller chooses per call): a call that arrives again with the key
        of any finished call gets that call's original reply, even if another client ran a command before reconnection.
        Internal recovery replay must still reproduce the recorded simulation state.
        `paused_s`: how much of the time since the last response the model service was unavailable or rate-limited, as far as the
        caller could measure it; it is not charged to the budget."""
        b, s = self.b, self.s
        clean = _finite(args)
        not_finite = clean != args                              # NaN compares unequal to itself, infinity became text
        args = clean
        if key is not None and not self._replaying:
            if key == s["last_key"] and s["last_resp"] is not None:
                return copy.deepcopy(s["last_resp"])
            if s["over"] is None and (previous := self.log.previous_reply(key)) is not None:
                return copy.deepcopy(previous)
        if s["over"] is not None:
            return dict(finished=True)
        w0 = time.time()
        if self._handed is not None:                            # the model's own time: from being handed the last result to this call
            s["model_s"] += max(0.0, w0 - self._handed - max(0.0, float(paused_s or 0.0)) - self._uncharged)
            self._handed, self._uncharged = None, 0.0
        spec = self.toolmap.get(tool)
        err = None
        if spec is None:
            err = f"there is no tool {tool!r}{suggest(tool, self.toolmap)}; the tools are {sorted(self.toolmap)}"
        elif not isinstance(args, dict):
            err = "the arguments must be an object"
        elif not_finite:
            err = "invalid arguments: every number must be finite (NaN or infinity was given)"
        else:
            bad = check_json_schema(args, spec["parameters"])
            if bad:
                err = "invalid arguments: " + "; ".join(f"{p or 'arguments'}: {m}" for p, m in bad)
        counted = tool != "done" or err is not None
        if counted and self.used() >= self.budget["time_s"]:
            self.external_end("budget_time")
            return dict(finished=True)
        # Optional private listener. A previous response cannot authorize anything
        # inside the same call. Cached replies never consume or deliver twice.
        listen = getattr(b, "accept_previous_sounds", None)
        if listen is not None and "previous_sounds" in s:
            listen(*s.pop("previous_sounds"))
        if counted:
            s["calls"] += 1
        self.cur_call = s["calls"] if counted else s["calls"] + 1
        t0 = b.t
        start_step = s["steps"]
        self._blocked_steps = 0
        shots = None
        if err is None and not spec.get("harness") and "cameras" in args:
            args = dict(args)
            shots = args.pop("cameras")
        self.event("robot", "tool_call", tool=tool, args=args if err is None else None, valid=err is None)
        if self._think > 0 and err is None and tool != "done" and tool not in self.obs_tools:
            self._advance(self._think)                           # a knob for control experiments; under the official conditions think_latency_s = 0 and this does not run
        result = dict(ok=False, error=err) if err else None
        if err is None and s["over"] is None:
            if tool == "look":
                imgs, e2 = self.cameras.shoot(args["cameras"])
                result = dict(ok=False, error=e2) if e2 else dict(ok=True, images=imgs)
            elif tool == "observe_truth":
                e = b.resident.state()
                result = dict(ok=True, objects=[dict(name=n, pos=[round(float(x), 2) for x in b.pose(n)[0]]) for n in sorted(b.objects)], resident=dict(posture=e["posture"], pos=[round(float(x), 2) for x in e["pos"]]))
            elif tool == "run_code":
                from .run_code import run_code
                if self.C.get("run_code_sim_s") > 0:
                    self._advance(self.C.get("run_code_sim_s"))
                if self._replaying:
                    # A completed call may have changed files or used the network. Never run it twice.
                    result = copy.deepcopy(self._recorded_result) or dict(ok=False)
                    if "usage" in result:
                        self.event("robot", "run_code_usage", **result["usage"])
                elif not self.log.dir:
                    result = dict(ok=False, error="this episode has no folder to run code in")
                # the networked version of the line-up robot layer (public internet through this episode's filtering proxy, GPU available)
                elif getattr(b.robot, "CODE_NET", False):
                    from .run_code import EgressProxy, run_code_net
                    if getattr(self, "_egress", None) is None:
                        self._egress = EgressProxy(self.log.dir)
                    result = self.during(lambda: run_code_net(args["code"], os.path.join(self.log.dir, WORKSPACE), self._egress, timeout_s=args.get("timeout_s")))
                    self.event("robot", "run_code_usage", **(result.get("usage") or {}))
                else:
                    result = self.during(lambda: run_code(args["code"], os.path.join(self.log.dir, WORKSPACE), self.C.get("run_code_wall_s")))
            elif tool == "wait":
                # Use integer ticks so a minute-long wait never acquires a
                # spurious terminal frame from cumulative clock roundoff.
                seconds = float(args["seconds"])
                ticks = math.ceil((seconds - 1e-9) * 1000)
                if self._replaying and self._wait_end is not None:
                    # Older recordings can differ by one tick. Replay the saved
                    # endpoint and still verify the state at the call boundary.
                    recorded = self._wait_end - s["steps"]
                    if abs(recorded - ticks) <= 1:
                        ticks = recorded
                self._replay_steps(ticks)
                result = dict(ok=True, waited_s=seconds)
            elif tool == "report":
                result = self._report(args)
            elif tool == "done":
                self._done()
                result = dict(finished=True)
            else:
                if self.continuous and not self._replaying and tool == "robot" and args.get("op") == "depth":
                    b._during_depth = self.during
                    try:
                        ok, why = b.robot.start(tool, args)
                    finally:
                        del b._during_depth
                else:
                    ok, why = b.robot.start(tool, args)
                if ok:
                    limit = float(spec.get("timeout_s", self.C.get("tool_timeout_s")))
                    self._vmax, k0 = 0.0, s["steps"]
                    if tool in self.obs_tools and b.robot.busy:
                        b.robot.step(b.dt)                       # observation tool: only lets the robot layer finish computing, no physics step, the world does not move
                        if b.robot.busy:                         # declared as not moving but needs physics steps: treated as an action and recorded
                            self.event("harness", "observation_tool_stepped", tool=tool)
                    self._advance(limit, until=lambda: not b.robot.busy)
                    if b.robot.busy:
                        b.robot.abort()
                        self.event("robot", "tool_timeout", tool=tool)
                    result = dict(b.robot.result())
                    # a tool that moved (took physics steps): add the largest link speed measured during this call, as G2 measures it,
                    # unless the robot layer gave its own
                    if s["steps"] > k0:
                        result.setdefault("max_link_speed", round(self._vmax, 3))
                    if shots and s["over"] is None:
                        imgs, e2 = self.cameras.shoot(shots)
                        result["images"] = imgs if not e2 else []
                        if e2:
                            result["camera_error"] = e2
                else:
                    result = dict(ok=False, error=why)
        if self._replaying and self._repeat_blocked:
            self._replay_steps(self._repeat_blocked)
        if self.continuous and tool == "robot" and isinstance(args, dict) and args.get("op") == "depth":
            if result and result.get("ok") and "t" in result:
                stamp = result["t"]
                result.update(t=round(stamp-s["t0"], 3), age_s=round(max(0., b.t-stamp), 3))
        if not self._replaying and s["over"] is None and time.time() - self.wall["start"] > self.budget["wall_cap_s"]:
            self._end("wall_cap")                               # record an external time limit
        if self.guard and result is not None and not (spec or {}).get("harness"):
            bad = self._truth_in(result, coords=False)
            if bad:                                              # an official robot layer let ground truth out: reported in the recording receipt
                s.setdefault("robot_leaks", []).append(dict(call=self.cur_call, tool=tool, why=bad))
                self.event("harness", "robot_truth_leak", tool=tool, why=bad)
        resp: dict[str, Any] = dict(result=to_plain(result) if result is not None else dict(finished=True), sim_time=round(self.sim_time(), 2),
                    budget=dict(left_s=round(max(self.budget["time_s"] - self.used(), 0.0), 1)))
        heard = []
        if hasattr(b, "sound_events"):                          # sounds heard since the previous response (the sound field keeps keep_s seconds)
            heard, s["sound_seq"] = b.sound_events(s.get("sound_seq", 0))
            if heard:                                           # times on the episode's clock, as sim_time
                resp["sound_events"] = [dict(e, t=round(e["t"] - s["t0"], 2)) for e in heard]
        if s["over"] is not None:
            resp = dict(result=dict(finished=True), finished=True)            # nothing more is revealed after the end
        if listen is not None and counted and not resp.get("finished"):
            # Keep the exact event times paired with the public, rounded entries.
            # The listener and this envelope are restored in the same checkpoint.
            s["previous_sounds"] = (self.cur_call, [e["t"] for e in heard], s["t0"],
                                    copy.deepcopy(resp.get("sound_events", [])))
        self.event("robot", "tool_result", tool=tool, ok=bool((result or {}).get("ok", True)))
        # Both full replay and recovery verify this boundary.
        self.last_hash = b.state_hash()
        self._log_call(dict(call=self.cur_call, counted=counted, tool=tool, key=key,
                            args=args if shots is None else dict(args, cameras=shots), response=resp,
                            t0=round(t0, 4), t1=round(b.t, 4), wall_s=round(time.time() - w0, 4),
                            **(dict(control_step=start_step, blocked_steps=self._blocked_steps) if self.continuous else {}),
                            model_s=s["model_s"],
                            calls=s["calls"], steps=s["steps"], over=s["over"], state_hash=self.last_hash))
        s["last_key"], s["last_resp"] = key, (copy.deepcopy(resp) if key is not None else None)
        self.log.commit()
        if s["over"] is not None:
            self._finish_recording()
        if counted and self._checkpoints:
            self._checkpoint()
        self._handed = time.time() if s["over"] is None else None
        return resp

    def pause_clock(self, on):
        """Stop (on=True) or restart charging the model's own time. The runner stops it while the model tool is not running: a
        crashed tool being restarted, a model service that is down."""
        if on and self._handed is not None:
            self.s["model_s"] = self._model_time(time.time())
            self._uncharged = 0.0
            self._handed = None
        elif not on and self.s["over"] is None and self._handed is None:
            self._handed = time.time()

    def uncharge(self, seconds):
        """Seconds of the present wait for the model that are not its own time (a retry wait of the model service)."""
        self._uncharged += max(0.0, float(seconds))

    def thinking_expired(self):
        """Called while waiting for the model: charge its own time up to now and end the episode if that used up the budget.
        Returns True when the episode ended."""
        s, now = self.s, time.time()
        if s["over"] is not None or self._handed is None:
            return s["over"] is not None
        if self.thinking_left() > 0:
            return False
        s["model_s"] = self._model_time(now)
        self._handed, self._uncharged = None, 0.0
        self.external_end("budget_time")
        return True

    def _report(self, args):
        """Accept a report without querying the scene for an expected answer."""
        q, td = args.get("quantity"), args.get("todo")
        if (q is None) == (td is None):
            return dict(ok=False, error="give exactly one of quantity (to report a number) and todo (to note something to do)")
        if q is not None and "value" not in args:
            return dict(ok=False, error="a quantity needs a value (a number)")
        if td is not None and not args.get("item"):
            return dict(ok=False, error="a todo needs an item (what it is about)")
        s = self.s
        rec = dict(id=len(s["reports"]) + 1, t=round(self.sim_time(), 2), call=self.cur_call, kind="measure" if q is not None else "todo",
                   **{k: args[k] for k in ("quantity", "value", "unit", "todo", "item", "where", "note") if k in args})
        s["reports"].append(rec)
        self.event("robot", "robot_report", what=rec["kind"], **{k: v for k, v in rec.items() if k not in ("truth", "call", "t", "kind")})
        return dict(ok=True, id=rec["id"])

    def _done(self):
        s = self.s
        s["done"] = True
        self.event("robot", "done")
        self._end("done")

    # ---------------- end ----------------
    def _end(self, reason):
        s = self.s
        if s["over"] is not None:
            return
        s["over"] = reason
        self.event("harness", "episode_end", reason=reason)
        self._close_workspace()
        self.cameras.close()
        if reason != "sim_unstable":
            self._record_sounds()
            self._frame(force=True)

    def external_end(self, reason, detail=""):
        """The episode ended for an outside reason: the agent crashed, timed out, stopped by itself, or the wall time ran out."""
        if self.s["over"] is None:
            # A final bye or disconnect has no subsequent robot_call to settle
            # the outstanding model interval. Replay already has the logged time.
            if not self._replaying:
                self.pause_clock(True)
            self.cur_call = self.s["calls"] + 1
            self.last_hash = self.b.state_hash()
            extra = {"model_s": self.s["model_s"]}
            # Free text supplied to bye() may quote sensor output and is not needed for replay.
            args = dict(reason=reason, detail=detail)
            # The call commits the motion offset, including the last partial interval.
            self._end(reason)
            self._log_call(dict(call=self.cur_call, counted=False, tool="<external>", args=args, response=None,
                                t0=round(self.b.t, 4), t1=round(self.b.t, 4), wall_s=0.0, calls=self.s["calls"],
                                steps=self.s["steps"], over=reason, state_hash=self.last_hash, **extra))
            self._finish_recording()

    def _finish_recording(self):
        """Publish only after the terminal call and final motion frame are present."""
        s = self.s
        self.recording = dict(review="video", task_id=self.task.id, terminated=s["over"], perf=self._performance(),
                              efficiency=dict(robot_calls=s["calls"], sim_time_s=round(self.sim_time(), 3),
                                              model_time_s=s["model_s"], budget_used_s=self.used()),
                              images_taken=self.cameras.n, robot_truth_leaks=len(s.get("robot_leaks", [])))
        if s["over"] == "sim_unstable":
            self.recording["instability"] = dict(step=s["steps"], warnings=getattr(self.b, "instability", []))
        self.log.result(dict(state="finished", reason=s["over"], calls=s["calls"], recording=self.recording))

    def _close_workspace(self):
        # stop this episode's filtering proxy and move the workspace from its neutral path back into the episode folder
        if getattr(self, "_egress", None) is not None:
            self._egress.stop()
        # A resumed run may never start a new proxy. Its surviving workspace
        # must still return from the private neutral directory before sealing.
        if self.log.dir and os.path.islink(os.path.join(self.log.dir, WORKSPACE)):
            from .run_code import restore_workspace
            restore_workspace(os.path.join(self.log.dir, WORKSPACE))

    def _performance(self):
        s = self.s
        steps = max(s["steps"], 1)
        perf: dict[str, Any] = dict(steps=s["steps"], wall_step_s=round(self.wall["step"], 3), wall_loop_s=round(self.wall["loop"], 3),
                    step_ms=round(1000 * self.wall["step"] / steps, 4), harness_overhead_ms_per_step=round(1000 * (self.wall["loop"] - self.wall["step"]) / steps, 4),
                    steps_per_s=round(s["steps"] / self.wall["loop"], 1) if self.wall["loop"] else 0.,
                    realtime_factor=round(self.sim_time() / self.wall["loop"], 3) if self.wall["loop"] else 0.)
        iw = self.cameras.wall
        perf["images"] = dict(n=len(iw), backend=type(self.cameras.images).__name__, first_s=iw[0] if iw else None, rest_mean_s=round(sum(iw[1:]) / len(iw[1:]), 3) if len(iw) > 1 else None,
                              total_s=round(sum(iw), 2))
        if self._stream:
            perf["images"]["stream"] = dict(self.cameras.images.metrics)
        return perf

    # ---------------- checkpoints ----------------
    def capture(self):
        """Collect state at a committed call or idle boundary."""
        return dict(backend=self.b.capture(), scene=self._recovery_scene(), episode=copy.deepcopy(self.s), cur_call=self.cur_call,
                    warm_hand=getattr(self, "_warm_hand", False),
                    wall_step=self.wall["step"], wall_loop=self.wall["loop"],
                    n_img=self.cameras.n, image_times=tuple(self.cameras.wall))

    def _recovery_scene(self):
        return {k: getattr(self, "start_info", {}).get(k) for k in ("model_fingerprint", "assets_digest")}

    def restore(self, snap):
        if snap["scene"] != self._recovery_scene():
            raise ValueError("The recovery scene or simulation assets changed")
        self.b.restore(snap["backend"])
        self.s = copy.deepcopy(snap["episode"])
        self.cur_call = snap["cur_call"]
        self._warm_hand = snap["warm_hand"]
        # Keep the timing numerator and step count on the same prefix. The new
        # process has its own wall-clock deadline and must keep its start time.
        self.wall.update(step=snap["wall_step"], loop=snap["wall_loop"])
        self.cameras.n = snap.get("n_img", 0)
        self.cameras.wall[:] = snap["image_times"]
        self._cp_steps = self.s["steps"]
        self.last_hash = self.b.state_hash()

    def fast_forward(self, audit_rows, mute=True):
        """Replays the calls already made according to the log and checks the state hash after each call. Used by replay and resume.
        Returns the calls that do not match: [(call number, hash in the log, hash now)]."""
        self._replaying = True
        try:
            return self._fast_forward(audit_rows, mute)
        finally:
            self._replaying = False
            self._recorded_result = None
            self._repeat_blocked = 0
            self._wait_end = None

    def _repeat_depth(self, row):
        """Recompute a retained depth call without overwriting what the agent saw."""
        import io

        import numpy as np

        checked = False
        expected = row["response"]["result"]
        digest = row.get("depth_sha256")
        if not digest or expected.get("ok") is not True:
            raise RuntimeError("Missing or inconsistent depth receipt during recovery")

        def verify(call_id, path, image):
            nonlocal checked
            if (call_id, path) != (expected.get("call_id"), expected.get("path")):
                raise RuntimeError("Different depth call ID/path during recovery")
            # Use the camera's NPY format, but never open the historical file for writing.
            data = io.BytesIO()
            np.lib.format.write_array(data, image, allow_pickle=False)
            if hashlib.sha256(data.getbuffer()).hexdigest() != digest:
                raise RuntimeError("Recomputed depth differs from the recording")
            if _depth_receipt(self.log.dir, self.b, row["args"], row["response"]) != digest:
                raise RuntimeError("Recorded depth file missing or changed during recovery")
            checked = True

        self.b._verify_depth = verify
        try:
            reply = self.robot_call(row["tool"], row["args"], key=row.get("key"))
        finally:
            del self.b._verify_depth
        if not checked or reply.get("result", {}).get("ok") is not True:
            raise RuntimeError("Could not reproduce recorded depth call during recovery")

    def _fast_forward(self, audit_rows, mute):
        self.wall["start"] = time.time()
        self.log.mute, bad = mute, []
        for row in audit_rows:
            self.last_hash = None
            target = row.get("control_step", row.get("steps", self.s["steps"]) if row["tool"] == "<external>" else self.s["steps"])
            gap = target - self.s["steps"]
            self._repeat_blocked = row.get("blocked_steps", 0)
            self._wait_end = row.get("steps") if row["tool"] == "wait" else None
            if gap < 0 or self._repeat_blocked < 0 or target + self._repeat_blocked > row.get("steps", target):
                raise ValueError("Invalid continuous clock boundary")
            if gap:
                self._handed = None
                self._replay_steps(gap, background=True)
            if row["tool"] == "<external>":
                self.s["model_s"] = float(row.get("model_s", self.s["model_s"]))
                self.external_end(row["over"], row["args"].get("detail", ""))
            else:
                self._recorded_result = (row.get("response") or {}).get("result")
                if row["tool"] == "run_code" and "python" in row:
                    self._recorded_result = dict(ok=row["python"].get("ok") is True)
                self._handed = None                              # the model's time cannot be reproduced: it is taken from the log
                self.s["model_s"] = float(row.get("model_s", self.s["model_s"]))
                if (self._check_depth_tail and row["tool"] == "robot" and isinstance(row["args"], dict)
                        and row["args"].get("op") == "depth"
                        and ("depth_sha256" in row or row["response"]["result"].get("ok") is True)):
                    self._repeat_depth(row)
                else:
                    self.robot_call(row["tool"], row["args"], key=row.get("key"))
                if mute and row.get("key") is not None and "response" in row:
                    self.s["last_resp"] = copy.deepcopy(row["response"])
                if row.get("over") == "wall_cap" and self.s["over"] is None:
                    self._end(row["over"])
            # A skipped call has no replayed hash, even if the current state happens to match.
            if (self.last_hash is None or self.last_hash != row.get("state_hash")
                    or self.s["steps"] != row.get("steps", self.s["steps"])):
                bad.append((row["call"], row.get("state_hash"), self.last_hash))
        self.log.mute = False
        self.hash_mismatch = bad
        return bad

    def catch_up(self, rows):
        """Silently replay committed calls since the opening or latest snapshot."""
        if rows and self.depth_archive == "quantized" and self.log.dir:
            self._check_depth_tail = True
            try:
                bad = self.fast_forward(rows, mute=True)
            finally:
                self._check_depth_tail = self.log.mute = False
        elif rows:
            # Preserve image files already handed to the agent. The depth tool still
            # advances its counters and visits the same camera during replay.
            self.b._verify_depth = lambda *_: None
            try:
                bad = self.fast_forward(rows, mute=True)
            finally:
                del self.b._verify_depth
                self.log.mute = False
        else:
            bad = []
        self._cp_at = time.monotonic()
        self._cp_steps = self.s["steps"]
        return bad
