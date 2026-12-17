"""The MuJoCo-side Blender render client: starts a resident Blender process, sends poses frame by frame and gets images back.

    br = BlenderRenderer(model, look)
    br.render(data, "overview", "a.png", res=(1600, 900), samples=256)
Optional:
    br = BlenderRenderer(model, look, settings=presets.STANDARD)      # default render settings of this process
    br.render(data, cam, out, settings={...}, state=visual_state)     # per-frame settings override; state is the visual timeline's state at this instant
    br.render_views(data, [("overview", "a.png"), ("desk", "b.png")]) # several views at one instant: the scene is synchronised once
    br.set_look(dict(sun=..., lights=...))                            # rebuild only lights / sky / exterior, without restarting the process
    br.last_stat / br.startup_stat                                    # timings reported by the render process
Pre-warming (start the process and load the scene while the caller does other work, e.g. the rest of an episode's set-up):
    br = BlenderRenderer(model, look, wait=False)                     # returns at once; the scene loads in the background
    br.render(data, cam, out, res=..., settings=..., wait=False, warmup=True)   # a warm-up frame: queued, not waited for (BVH, textures,
                                                                      # kernels); always rendered, before any later request
    br.ready / br.idle                                                # scene loaded / no queued request left (non-blocking)
    br.render(...)                                                    # the next request waits for everything queued before it
The setting keys are DEFAULTS in blender_worker.py; the three presets are in presets.py.
"""
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

from . import DEFAULT_RENDER_CACHE, RENDER_WORK_DIR
from .export import Exporter

BPY_PYTHON = sys.executable          # the render process runs on this interpreter, which has Blender's module (pip install -e ".[render]")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_worker.py")
_TIME = re.compile(r"Time:(\d+):(\d+\.\d+)")


def _screen_images(state):
    """Resolve recorded device image keys without changing literal text or the caller's state."""
    from .device_screens import resolve_screen
    return {k: resolve_screen(v) if k.startswith("image:") and isinstance(v, str) else v for k, v in state.items()}


def _daylight(look):
    from roboaide.render.presets import daylight
    look = daylight(look or {})
    if look.get("state0"):
        look = dict(look, state0=_screen_images(look["state0"]))
    return look


class BlenderRenderer:
    def __init__(self, model, look=None, workdir=None, verbose=False, settings=None, env=None, wait=True):
        """wait=False: return once the process is started; the scene loads in the background (ready says when it has) and the
        first request waits for it."""
        self._temporary = None
        if workdir is None:
            RENDER_WORK_DIR.mkdir(parents=True, exist_ok=True)
            self._temporary = tempfile.TemporaryDirectory(prefix="roboaide_render_", dir=RENDER_WORK_DIR)
            workdir = self._temporary.name
        self.dir = workdir
        self.exp = Exporter(model)
        t = time.time()
        look = _daylight(look)                            # daytime: the physical sun and sky of one site and time (presets.daylight)
        try:                                              # bodies on a free joint (they can be carried): the render process gives their
            import mujoco  # linked models shadow twins up front (blender_worker.force_instancing)
            free = {int(model.jnt_bodyid[j]) for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE}
            moving = set()
            for b in range(1, model.nbody):                # a free body and everything attached below it (parts that move with it)
                p = b
                while p > 0 and p not in free:
                    p = int(model.body_parentid[p])
                if p > 0:
                    moving.add(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "")
            look = dict(look, free_bodies=sorted(moving))
        except Exception:
            pass
        # Workers and their shard builders need the same library directory until this client exits.
        machine = dict(look.get("machine") or {})
        machine["cache_dir"] = machine.get("cache_dir") or str(DEFAULT_RENDER_CACHE)
        self.exp.write_static(self.dir, dict(look, machine=machine))
        self.verbose = verbose
        self.settings = dict(settings or {})
        self.n = 0
        self.last_stat, self.startup_stat, self.result = {}, {}, None
        self.phases = {}
        e = dict(os.environ)
        e.update(env or {})
        self._t0 = t
        self._pending = []              # requests sent but not waited for: (token, function run once it has arrived)
        self._held = None               # a warm-up request waiting for the scene to load: (request, token, done), see _send
        self._started = False           # "@@READY" consumed
        self._ready, self._idle = threading.Event(), threading.Event()
        self._count = threading.Lock()  # requests sent / finished, compared by the reader thread
        self._n_sent = self._n_done = 0
        self._lines = queue.Queue()
        self.proc = subprocess.Popen([BPY_PYTHON, WORKER, self.dir], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=e)
        # the process's output is read as it comes, by a thread of its own: a process left alone (pre-warming) never stalls on a
        # full pipe, and the caller can ask whether the scene is loaded without blocking
        threading.Thread(target=self._reader, daemon=True).start()
        if wait:
            self._start()

    def _reader(self):
        for line in self.proc.stdout:
            if line.startswith("@@READY"):
                self._t_ready = time.time()
                with self._count:       # a held warm-up goes now, unless another request came first (it went then, ahead of it)
                    if self._held is not None:
                        req, token, done = self._held
                        self._held = None
                        self._write(req)
                        self._pending.append((token, done))
                    self._ready.set()
            elif line.startswith("@@DONE") or line.startswith("@@ERROR"):     # every request ends with one of the two
                with self._count:
                    self._n_done += 1
                    if self._n_done >= self._n_sent:
                        self._idle.set()
            self._lines.put(line)
        self._lines.put(None)

    @property
    def ready(self):
        """The scene is loaded (the process printed @@READY); never blocks."""
        return self._ready.is_set()

    @property
    def idle(self):
        """The scene is loaded and every request sent so far has finished (a warm-up frame included); never blocks."""
        return self._ready.is_set() and (self._n_sent == 0 or self._idle.is_set())

    def _start(self):
        if self._started:
            return
        self._wait("@@READY")
        self._started = True
        self.startup_stat, self.last_stat = self.last_stat, {}
        self.startup_stat["client_total"] = round(getattr(self, "_t_ready", time.time()) - self._t0, 2)

    def wait_idle(self):
        """Block until the scene is loaded and every queued request has finished (a held warm-up included, see _drain)."""
        self._drain()

    def _drain(self):
        """Wait for the scene and for every request sent without waiting, in the order they were sent. A warm-up still held back
        (the scene not loaded yet) is sent first and waited for too (_release_held)."""
        self._release_held()
        self._start()
        while self._pending:
            token, done = self._pending.pop(0)
            try:
                self._wait(token)
            finally:
                if done is not None:
                    done()

    def _wait(self, token):
        tail = []
        marks = {}                      # Cycles' own progress lines carry the elapsed time: record when each phase first appears
        while True:
            line = self._lines.get()
            if line is None:                # the process has exited: leave the end mark for any later wait
                self._lines.put(None)
                break
            if self.verbose:
                print("[blender]", line.rstrip())
            tail = (tail + [line.rstrip()])[-25:]
            if line.startswith("@@STAT"):
                self.last_stat = json.loads(line[6:])
                if self.last_stat.get("headfx_fallback") and not getattr(self, "headfx_fallback", None):
                    self.headfx_fallback = self.last_stat["headfx_fallback"]     # the resident's head detail fell back to the plain look (resident_detail.py)
                    print("HEADFX_FALLBACK warning: the resident's head detail was not applied; this image has the textured-shell hair:", self.headfx_fallback, flush=True)
            elif line.startswith("@@RESULT"):
                self.result = json.loads(line[8:])
            elif line.startswith("@@ERROR"):
                raise RuntimeError("Blender process error:\n" + json.loads(line[7:]))
            elif line.startswith(token):
                self.phases = marks
                return
            else:
                m = _TIME.search(line)
                if m:
                    t = int(m.group(1)) * 60 + float(m.group(2))
                    for key, pat in (("sample0", "Sample 0/"), ("sample1", "Sample 1/"), ("denoise", "Denois"), ("finish", "Finish"), ("bvh", "BVH"), ("tex", "Loading")):
                        if pat in line:
                            marks.setdefault(key + "_first", t)
                            marks[key + "_last"] = t
                    marks["end"] = t
        raise RuntimeError("Blender process exited unexpectedly:\n" + "\n".join(tail))

    def _write(self, req):              # under self._count
        self._n_sent += 1
        self._idle.clear()
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()

    def _release_held(self):
        """Send a warm-up still held back (the scene not loaded yet) ahead of the request about to be sent. It used to be dropped
        then, to spare that image the warm-up's time; but the warm-up also measures each camera's auto exposure (agent_view.prewarm),
        so the images depended on whether the scene had loaded before the first image was asked for: a cold render cache or a busy
        machine darkened the robot's wrist views (s05: 28 dB against the same episode with the warm-up)."""
        with self._count:
            held, self._held = self._held, None
            if held is not None:
                self._write(held[0])
                self._pending.append((held[1], held[2]))

    def _drop_held(self):
        with self._count:
            held, self._held = self._held, None
        if held is not None and held[2] is not None:
            held[2]()

    def _send(self, req, token="@@DONE", wait=True, done=None, warmup=False):
        """Send one request. wait=False queues it: the next request (or close) waits for it; done runs once it has finished.
        warmup=True (with wait=False): while the scene still loads the request is held back and sent once it has loaded, or ahead of
        any other request that comes before that (_release_held), so it is always rendered and always first."""
        self._release_held()
        if warmup and not wait:
            with self._count:
                if not self._ready.is_set():
                    self._held = (req, token, done)
                    return
        if wait:
            self._drain()
        with self._count:
            self._write(req)
        if wait:
            try:
                self._wait(token)
            finally:
                if done is not None:
                    done()
        else:
            with self._count:
                self._pending.append((token, done))

    def _cam(self, data, camera):
        return dict(camera) if isinstance(camera, dict) else self.exp.camera(data, camera)

    def render(self, data, camera, out, res=(1280, 720), samples=96, settings=None, state=None, views=None, camera_extra=None, wait=True,
               done=None, warmup=False):
        """camera is a MuJoCo camera name (or dict(pos, mat, fovy)). Returns the render time (s).
        settings: render settings of this frame (over the defaults given at construction); state: visual state {"emission:name":
        value, ...}; views: [(camera, output path), ...]; when given, camera/out are ignored and these views are rendered one after
        another after a single scene synchronisation; camera_extra: keys added to the camera (dof, border etc.).
        wait=False: queue the frame and return None at once (a warm-up frame while the scene loads); the poses are read now; done
        (optional) is called once the frame has finished, in the thread that waits for it (the next request, or close if never).
        warmup=True (with wait=False): sent once the scene has loaded, or ahead of another request that comes before that (see
        _send)."""
        frame = os.path.join(self.dir, f"frame{self.n}.npz")
        self.n += 1
        self.exp.write_frame(data, frame)
        s = dict(self.settings)
        s.update(settings or {})
        req = dict(frame=frame, res=list(res), samples=samples, settings=s)
        if views:
            req["views"] = [dict(camera=dict(self._cam(data, c), **(camera_extra or {})), out=os.path.abspath(o)) for c, o in views]
        else:
            req["camera"] = dict(self._cam(data, camera), **(camera_extra or {}))
            req["out"] = os.path.abspath(out)
        if state is not None:
            req["state"] = _screen_images(state)
        t = time.time()
        def finished():
            if os.path.exists(frame):
                os.remove(frame)
            if done is not None:
                done()
        self._send(req, wait=wait, done=finished, warmup=warmup)
        return time.time() - t if wait else None

    def render_views(self, data, views, res=(1280, 720), samples=96, settings=None, state=None):
        return self.render(data, None, None, res=res, samples=samples, settings=settings, state=state, views=views)

    def set_look(self, look):
        """Change lights, sun, sky, the view outside the window and the visual target table (the matching keys of look) without
        restarting the process."""
        look = _daylight(dict(look))
        # a whole new lighting set (e.g. day to night): the night look has no sun, so the render process must be told to remove the
        # previous sun
        if "state0" in look and "sun" not in look:
            look["sun"] = None
        if "targets" in look:                         # targets from the objects' descriptions are kept; same-named scene targets take precedence
            look["targets"] = dict(self.exp.meta_targets, **look["targets"])
        self._send(dict(op="look", look=look))

    def exec(self, code):
        """For debugging: run a piece of Python in the render process and return the value of the variable _."""
        self.result = None
        self._send(dict(op="exec", code=code))
        return self.result

    def close(self):
        self._drop_held()
        if self._pending and self.proc.poll() is None:      # a queued frame nobody waits for (e.g. a warm-up at the end of a run)
            self.proc.kill()
            self.proc.wait()
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write(json.dumps(dict(quit=True)) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=20)
            except Exception:
                self.proc.kill()
                self.proc.wait()
        if self._temporary is not None:
            self._temporary.cleanup()
