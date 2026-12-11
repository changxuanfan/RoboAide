"""The MuJoCo-side Blender render client: starts a resident Blender process, sends poses frame by frame and gets images back.

    br = BlenderRenderer(model, look)
    br.render(data, "overview", "a.png", res=(1600, 900), samples=256)
Optional:
    br = BlenderRenderer(model, look, settings=presets.STANDARD)      # default render settings of this process
    br.render(data, cam, out, settings={...}, state=visual_state)     # per-frame settings override; state is the visual timeline's state at this instant
    br.render_views(data, [("overview", "a.png"), ("desk", "b.png")]) # several views at one instant: the scene is synchronised once
    br.set_look(dict(sun=..., lights=...))                            # rebuild only lights / sky / exterior, without restarting the process
    br.last_stat / br.startup_stat                                    # timings reported by the render process
The setting keys are DEFAULTS in blender_worker.py; the three presets are in presets.py.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time

from . import RENDER_WORK_DIR
from .export import Exporter

BPY_PYTHON = sys.executable          # the render process runs on this interpreter, which has Blender's module (pip install -e ".[render]")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender_worker.py")
_TIME = re.compile(r"Time:(\d+):(\d+\.\d+)")


def _home_sun(look):
    from roboaide.render.presets import home_sun
    return home_sun(look)


class BlenderRenderer:
    def __init__(self, model, look=None, workdir=None, verbose=False, settings=None, env=None):
        self._temporary = None
        if workdir is None:
            RENDER_WORK_DIR.mkdir(parents=True, exist_ok=True)
            self._temporary = tempfile.TemporaryDirectory(prefix="roboaide_render_", dir=RENDER_WORK_DIR)
            workdir = self._temporary.name
        self.dir = workdir
        self.exp = Exporter(model)
        t = time.time()
        look = _home_sun(look)                            # one sun direction for every room and the home (presets.SUN_DIR)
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
        self.exp.write_static(self.dir, look)
        self.verbose = verbose
        self.settings = dict(settings or {})
        self.n = 0
        self.last_stat, self.startup_stat, self.result = {}, {}, None
        self.phases = {}
        e = dict(os.environ)
        e.update(env or {})
        self.proc = subprocess.Popen([BPY_PYTHON, WORKER, self.dir], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=e)
        self._wait("@@READY")
        self.startup_stat, self.last_stat = self.last_stat, {}
        self.startup_stat["client_total"] = round(time.time() - t, 2)

    def _wait(self, token):
        tail = []
        marks = {}                      # Cycles' own progress lines carry the elapsed time: record when each phase first appears
        for line in self.proc.stdout:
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

    def _send(self, req, token="@@DONE"):
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        self._wait(token)

    def _cam(self, data, camera):
        return dict(camera) if isinstance(camera, dict) else self.exp.camera(data, camera)

    def render(self, data, camera, out, res=(1280, 720), samples=96, settings=None, state=None, views=None, camera_extra=None):
        """camera is a MuJoCo camera name (or dict(pos, mat, fovy)). Returns the render time (s).
        settings: render settings of this frame (over the defaults given at construction); state: visual state {"emission:name":
        value, ...}; views: [(camera, output path), ...]; when given, camera/out are ignored and these views are rendered one after
        another after a single scene synchronisation; camera_extra: keys added to the camera (dof, border etc.)."""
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
            req["state"] = state
        t = time.time()
        self._send(req)
        os.remove(frame)
        return time.time() - t

    def render_views(self, data, views, res=(1280, 720), samples=96, settings=None, state=None):
        return self.render(data, None, None, res=res, samples=samples, settings=settings, state=state, views=views)

    def set_look(self, look):
        """Change lights, sun, sky, the view outside the window and the visual target table (the matching keys of look) without
        restarting the process."""
        look = _home_sun(dict(look))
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
