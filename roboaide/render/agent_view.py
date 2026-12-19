"""Camera images for the model (the agent's view): through a resident Blender render process; the scene is loaded once, and for
each image only the poses and visual state that changed are synchronised.

MuJoCo's offscreen rendering cannot see the S01 room (its look exists only in Blender), so the robot model's observations must come
from here.

Two interfaces:

1. Direct calls (any script):

    from roboaide.render.agent_view import AgentView
    from roboaide.render import presets
    av = AgentView(model, presets.s01_look(scene["look"], "agent"))          # start the render process (cold start; it stays up)
    jpg = av.render(data, pos=(0, 0, 2.55), look_at=(0, 0, 0), up=(1, 0, 0), fovy=110, size=(1280, 720), state=world.visual_state)
    jpg = av.render_mj(data, "robot_head_cam", size=(1280, 720), state=...)   # a camera defined in MuJoCo (one mounted on a link follows it)
    jpg = av.render_body(data, body="robot_wrist", pos=(0.05, 0, 0.02), forward=(1, 0, 0), up=(0, 0, 1), fovy=70, ...)   # a camera on any body
    jpgs = av.render_many(data, [cam1, cam2, ...], size=..., state=...)      # several cameras at one instant: the scene is synchronised once
    av.close()

   Pre-warming (the first image otherwise waits for the process start, the scene load and Cycles' first frame: BVH, meshes,
   textures, ~20-50 s): start early and render a warm-up frame in the background, e.g. while the rest of an episode is set up:

    av = AgentView(model, look, wait=False)            # returns at once
    av.prewarm(data, state=...)                        # queues a warm-up frame at the preset's size; returns at once
    av.ready / av.idle                                 # scene loaded / warm-up finished (never block)
    jpg = av.render_mj(data, ...)                      # waits for whatever is still running, then renders as usual

   The warm-up frame changes no later image (the render process only takes the poses and state the next frame sends) and reads,
   never writes, the simulation's data.

   Returns JPEG bytes (also written to disk when out= gives a path). Camera dicts are written as in roboaide/harness/observe.py:
   dict(pos, look_at, fovy, up=optional, shift_x/shift_y=optional lens shift) or dict(mj_camera=name). Without up, world z is used; looking straight down (line of sight
   parallel to z), world x.

   A position and target specify a virtual viewpoint, not equipment installed in the home. Benchmark robots use
   their mounted cameras. Keep the renderer's 2 cm near clipping plane in mind when placing a lens inside a housing.

2. Image backend of the episode framework (the same call interface as observe.MujocoImages, a drop-in replacement):

    images = BlenderImages(look_fn=lambda b: presets.s01_look(b.scene_look, "agent"))      # or BlenderImages(look=a ready look)
    Cameras(ep, observation, images=images)            # an existing parameter in observe.py
    images.render(backend, cam, size) -> JPEG bytes

   backend needs model and data; when it has sim (the behaviour layer's World), sim.visual_state is used automatically, so lights
   and screen texts follow the simulation.

Render settings: presets.AGENT (854x480, 6 spp, OIDN HIGH/ACCURATE + guides, JPEG q85; its res is the default size) and
presets.AGENT_LOWRES (320x180, for comparison).
"""
import io
import math
import os
import tempfile
import time

import mujoco
import numpy as np

from . import RENDER_WORK_DIR, presets


def look_at_matrix(pos, look_at, up=None):
    """Camera orientation matrix (columns are the camera's x, y, z axes; the camera looks along -z with y up, the same convention
    in MuJoCo and Blender)."""
    pos, at = np.asarray(pos, float), np.asarray(look_at, float)
    z = pos - at
    n = np.linalg.norm(z)
    if n < 1e-9:
        raise ValueError("camera position and look-at point coincide")
    z /= n
    if up is None:
        up = (0.0, 0.0, 1.0) if abs(z[2]) < 0.999 else (1.0, 0.0, 0.0)
    x = np.cross(np.asarray(up, float), z)
    if np.linalg.norm(x) < 1e-9:                      # the given up direction is parallel to the line of sight
        x = np.cross((1.0, 0.0, 0.0) if abs(z[0]) < 0.9 else (0.0, 1.0, 0.0), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)


def _median_luminance(jpg, rects=None):
    """Median display luminance of the image, or of the parts rects = [(u0, v0, u1, v1), ...] (fractions of the width and height,
    from the top left) only."""
    from PIL import Image
    im = np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB").reduce(4), np.float32) / 255.0
    if rects:
        h, w = im.shape[:2]
        im = np.concatenate([im[int(v0 * h):max(int(v0 * h) + 1, int(np.ceil(v1 * h))), int(u0 * w):max(int(u0 * w) + 1, int(np.ceil(u1 * w)))].reshape(-1, 3)
                             for u0, v0, u1, v1 in rects])
    return float(np.median(im @ np.array([0.2126, 0.7152, 0.0722], np.float32)))


def _clipped(jpg):
    """Fraction of the image at display white (luminance >= 250 / 255)."""
    from PIL import Image
    im = np.asarray(Image.open(io.BytesIO(jpg)).convert("L"), np.uint8)
    return float((im >= 250).mean())


class AgentView:
    def __init__(self, model, look, settings=None, lowres_settings=None, verbose=False, env=None, wait=True):
        self.model = model
        look = presets.daylight(look)               # daytime looks: the physical sun and sky (so base exposure and limits below are its)
        self.settings = dict(presets.AGENT if settings is None else settings)
        self.lowres = dict(presets.AGENT_LOWRES if lowres_settings is None else lowres_settings)
        RENDER_WORK_DIR.mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(prefix="roboaide_view_", dir=RENDER_WORK_DIR)
        self.dir = self._temporary.name
        # env: extra environment of the render process (e.g. CUDA_VISIBLE_DEVICES of one card when a run spreads its cameras over cards)
        # wait=False: return while the scene still loads (pre-warming; ready / idle tell how far it got)
        # Cycles keeps CYCLES_CONCURRENT_STATES_FACTOR x (a GPU-dependent count) path states in flight; its default (about 3.5 M
        # states, 1.2 GB on an A100) is sized for large frames. A robot view has 0.4-0.5 M pixels: 0.5 holds more than a whole frame
        # of states and saves about 0.6 GB of VRAM per render process (images at noise level, render time +1 %; 0.25 saves 1 GB but
        # costs 3-4 % render time).
        # A value set by the caller or in the environment wins.
        env = dict(env or {})
        if "CYCLES_CONCURRENT_STATES_FACTOR" not in os.environ:
            env.setdefault("CYCLES_CONCURRENT_STATES_FACTOR", "0.5")
        from .blender import BlenderRenderer
        self.br = BlenderRenderer(model, look, verbose=verbose, settings=self.settings, env=env, wait=wait)
        self.n = 0
        self.last_seconds = 0.0
        # Auto exposure (auto_exposure of presets.AGENT): brightens and darkens automatically within a range, like a camera. The
        # range is limited (look["ae_limits"]): a camera's shutter, aperture and gain are finite, so late at night with only the
        # night light on the image should be dark, not brightened without limit.
        # Each camera reuses its last exposure compensation; after rendering, the median luminance of the image is measured and,
        # if outside [lo, hi], the compensation is changed and the image rendered again.
        # So only "this camera's first image" and "the image right after a light was switched" are rendered twice (changing only
        # the exposure does not trigger a scene synchronisation).
        self.base_exposure = float(look.get("exposure", 0.0))
        # limits of the exposure compensation for this lighting (presets DAY/EVENING/NIGHT["ae"]); they override up/down of the settings
        self.ae_limits = dict(look.get("ae_limits") or {})
        self.dark = not isinstance(look.get("sun"), dict)       # after dark (evening, night presets: no sun)
        self.ae_dv, self.ae_last, self.last_ae = {}, 0.0, []

    # ---- cameras
    def camera(self, data, cam):
        """Turn a camera dict into the dict(pos, mat, fovy) the render process wants. A camera dict may carry hide=[body names
        (with * allowed), ...]: these bodies are not shown from this view."""
        c = self._camera(data, cam)
        if cam.get("hide"):
            c["hide"] = list(cam["hide"])
        if cam.get("hide_camera"):                  # bodies not seen by this camera's rays but still lighting/shadowing the scene
            c["hide_camera"] = list(cam["hide_camera"])
        if cam.get("lights_camera") is False:       # light objects invisible to this camera (plan views from above the emitters)
            c["lights_camera"] = False
        for k in ("shift_x", "shift_y", "ortho"):   # lens shift (fractions of the larger image side, Blender's convention); absent = 0;
            if cam.get(k):                          # ortho: orthographic view of that height in metres (plans, top views); absent = perspective
                c[k] = float(cam[k])
        name = cam.get("name") or cam.get("mj_camera") or (("body:" + cam["body"]) if "body" in cam else None)
        if name:                                    # auto exposure keeps compensation per camera: cameras on moving links keep changing position, so they are known by name
            c["name"] = str(name)
        return c

    def _camera(self, data, cam):
        if "mj_camera" in cam:
            return self.br.exp.camera(data, cam["mj_camera"])
        if "body" in cam:
            b = self.model.body(cam["body"]).id
            R, p = data.xmat[b].reshape(3, 3), data.xpos[b]
            pos = p + R @ np.asarray(cam.get("pos", (0, 0, 0)), float)
            fwd = R @ np.asarray(cam.get("forward", (1, 0, 0)), float)
            up = R @ np.asarray(cam.get("up", (0, 0, 1)), float)
            return dict(pos=pos.tolist(), mat=look_at_matrix(pos, pos + fwd, up).ravel().tolist(), fovy=float(cam.get("fovy", 60.0)))
        return dict(pos=[float(x) for x in cam["pos"]], mat=look_at_matrix(cam["pos"], cam["look_at"], cam.get("up")).ravel().tolist(),
                    fovy=float(cam.get("fovy", 60.0)))

    def _settings(self, size, settings):
        s = dict(self.lowres if size[0] * size[1] <= 400 * 300 else self.settings)
        s.update(settings or {})
        s.pop("res", None)
        s["file_format"] = "PNG" if s.pop("lossless_video", False) else "JPEG"
        if s["file_format"] == "PNG":
            s["png_compression"] = 0
        return s

    def size(self, size=None):
        """The image size: the caller's, else the preset's res (presets.AGENT: 854x480), else 1280x720."""
        return tuple(size) if size else tuple(self.settings.get("res") or (1280, 720))

    # ---- auto exposure
    def _ae_params(self, ae, cam=None):
        """Auto-exposure parameters for one camera: the settings', then the lighting's limits (look ae_limits: the robot's own
        cameras), then for a camera not carried by a robot (a virtual room or home viewpoint) the review limits
        presets.REVIEW_AE, then the camera's own ae_limits (a camera row's)."""
        ae = dict(dict(target=0.48, lo=0.34, hi=0.64, up=2.6, down=1.5), **(ae if isinstance(ae, dict) else {}))
        ae.update(self.ae_limits)
        if cam is not None and not self._on_robot(cam):
            ae.update(presets.REVIEW_AE)
        if cam is not None and isinstance(cam.get("ae_limits"), dict):
            ae.update(cam["ae_limits"])
        return ae

    @staticmethod
    def _meter_rect(c, box, size):
        """A camera dict may carry meter=[world box [[x0, y0, z0], [x1, y1, z1]], ...]: auto exposure is then metered on the image parts
        those boxes cover only (a plan on the house's rooms, not the ground around it). The image part (u0, v0, u1, v1) a world box covers in the rendered camera c (dict(pos, mat, fovy[, ortho, shift_x, shift_y])):
        the bounding rectangle of its eight corners, clipped to the image."""
        R, p = np.asarray(c["mat"], float).reshape(3, 3), np.asarray(c["pos"], float)
        w, h = size
        asp = w / h
        uv = []
        for x in (box[0][0], box[1][0]):
            for y in (box[0][1], box[1][1]):
                for z in (box[0][2], box[1][2]):
                    q = R.T @ (np.array([x, y, z], float) - p)
                    if c.get("ortho"):
                        a, b = q[0] / (c["ortho"] / 2), q[1] / (c["ortho"] / 2)
                    else:
                        t = math.tan(math.radians(c["fovy"]) / 2) * max(-q[2], 1e-6)
                        a, b = q[0] / t, q[1] / t
                    a -= 2 * c.get("shift_x", 0.0) * max(asp, 1.0)
                    b -= 2 * c.get("shift_y", 0.0) * max(asp, 1.0)
                    uv.append(((a / asp + 1) / 2, (1 - b) / 2))
        uv = np.clip(np.asarray(uv), 0.0, 1.0)
        return (float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max()))

    def _fixed(self, data, cam, view):
        """Whether a camera renders at the fixed review exposure (presets.REVIEW_EXPOSURE): an indoor review camera. Not carried by a
        robot, not asking for its own metering (meter: plans; ae_limits: rows with their own limits), and under a roof: a ray straight
        up from the camera meets a geom within presets.ROOF_M (a ceiling or soffit). Under the open sky (the home's exteriors, views
        from above the house) the light is the daylight itself, several stops brighter, and the camera meters it."""
        if cam.get("meter") or cam.get("ae_limits") or self._on_robot(cam):
            return False
        gid = np.zeros(1, np.int32)
        up = mujoco.mj_ray(self.model, data, np.asarray(view["pos"], float), np.array([0.0, 0.0, 1.0]), None, 1, -1, gid)
        return 0.0 <= up <= presets.ROOF_M

    def _on_robot(self, cam):
        """Whether a camera dict is carried by a moving body (a robot camera): a model camera or body not fixed to the world."""
        m = self.model
        if "mj_camera" in cam:
            return int(m.body_rootid[m.cam_bodyid[m.camera(cam["mj_camera"]).id]]) != 0
        if "body" in cam:
            return int(m.body_rootid[m.body(cam["body"]).id]) != 0
        return False

    @staticmethod
    def _ae_key(cam):
        return cam.get("name") or str(tuple(round(float(x), 2) for x in cam["pos"]))

    @staticmethod
    def _ae_step(ae, dv, med):
        # the display value is about the linear value to the power 1/2.2; the factor 0.85 avoids overshooting
        return max(-ae["down"], min(ae["up"], dv + 0.85 * 2.2 * math.log2(ae["target"] / max(med, 0.02))))

    # ---- rendering
    def render_many(self, data, cams, size=None, state=None, settings=None, outs=None):
        """Render several cameras at one instant; returns a list of JPEG bytes. state: visual state (world.visual_state). size: (w, h),
        default the preset's res."""
        self.br.wait_idle()                         # a queued warm-up first: it may have measured these cameras' exposure
        size = self.size(size)
        s = self._settings(size, settings)
        ae = s.pop("auto_exposure", None)
        views = []
        for k, c in enumerate(cams):
            out = outs[k] if outs else os.path.join(self.dir, f"v{self.n}_{k}.{'png' if s['file_format'] == 'PNG' else 'jpg'}")
            views.append((self.camera(data, c), out))
        self.n += 1
        t0 = time.time()
        res = []
        if not ae:
            self.br.render(data, None, None, res=tuple(size), settings=s, state=state, views=views)
            res = [self._read(out) for _, out in views]
        else:
            ae0 = ae
            self.last_ae = []
            for (cam, out), src in zip(views, cams):
                if self._fixed(data, src, cam):             # an indoor review camera: one render at the fixed review exposure
                    e = presets.REVIEW_EXPOSURE["after_dark" if self.dark else "day"]
                    self.br.render(data, None, None, res=tuple(size), settings=dict(s, exposure=e), state=state, views=[(cam, out)])
                    jpg = self._read(out)
                    self.last_ae.append((round(e - self.base_exposure, 2), round(_median_luminance(jpg), 3), 1))
                    res.append(jpg)
                    continue
                ae = self._ae_params(ae0, src)
                rect = [self._meter_rect(cam, bx, size) for bx in src["meter"]] if src.get("meter") else None   # metered on those boxes only
                key = self._ae_key(cam)
                dv = max(-ae["down"], min(ae["up"], self.ae_dv.get(key, self.ae_last)))   # a carried-over value within this camera's limits
                self.br.render(data, None, None, res=tuple(size), settings=dict(s, exposure=self.base_exposure + dv), state=state, views=[(cam, out)])
                jpg, n = self._read(out), 1
                med = _median_luminance(jpg, rect)
                while n < ae.get("renders", 2):             # renders: at most this many per image (2: one correction)
                    if ae["lo"] <= med <= ae["hi"]:
                        # clip: at most this fraction at white (highlight-weighted metering, a review camera's); then half a stop down
                        if not (ae.get("clip") and med > ae["lo"] and _clipped(jpg) > ae["clip"]):
                            break
                        dv2 = max(-ae["down"], dv - 0.5)
                    else:
                        dv2 = self._ae_step(ae, dv, med)
                    if abs(dv2 - dv) <= 0.2:
                        break
                    dv = dv2
                    self.br.render(data, None, None, res=tuple(size), settings=dict(s, exposure=self.base_exposure + dv), state=state, views=[(cam, out)])
                    jpg, n = self._read(out), n + 1
                    med = _median_luminance(jpg, rect)
                self.ae_dv[key] = self.ae_last = dv
                self.last_ae.append((round(dv, 2), round(med, 3), n))
                res.append(jpg)
        self.last_seconds = time.time() - t0
        if not outs:
            for _, out in views:
                os.remove(out)
        return res

    @property
    def ready(self):
        """The scene is loaded (never blocks)."""
        return self.br.ready

    @property
    def idle(self):
        """The scene is loaded and nothing queued is still rendering, a warm-up frame included (never blocks)."""
        return self.br.idle

    def prewarm(self, data, state=None, size=None, settings=None, cams=None):
        """Queue a warm-up frame and return at once: Cycles builds its scene (acceleration structures, meshes, textures, kernels)
        at the size and settings later images use, so the first real image only synchronises what changed since. The image is
        thrown away. Without cams the camera does not matter (Cycles builds the whole scene for any view). cams: the cameras the
        first images will come from (camera dicts as in render_many); with auto exposure on, the warm-up renders them and each
        one's exposure compensation is measured from it, as a first image would be, so the first real image of such a camera is
        not rendered twice. Reads data now, in the caller's thread. The warm-up is always rendered before the first image, also
        when that image is asked for before the scene has loaded (it then waits for the warm-up too): the exposures it measures
        must not depend on how fast the scene loaded."""
        size = self.size(size)
        s = self._settings(size, settings)
        ae = s.pop("auto_exposure", None)
        if ae:                                       # as render_many sends it (an exposure change alone does not resync the scene)
            s["exposure"] = self.base_exposure + self.ae_last
        if cams and ae:
            views = [(self.camera(data, c), os.path.join(self.dir, f"prewarm_{k}.jpg")) for k, c in enumerate(cams)]
        else:
            views = [(dict(pos=[0.0, 0.0, 1.5], mat=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], fovy=60.0), os.path.join(self.dir, "prewarm.jpg"))]
        dv0, ae = self.ae_last, (self._ae_params(ae) if cams and ae else None)

        def measured():                              # runs once the warm-up has finished (in the thread that waits for it)
            if ae is None:
                return
            for cam, out in views:
                if not os.path.exists(out):
                    continue
                med = _median_luminance(self._read(out))
                dv = dv0
                if not ae["lo"] <= med <= ae["hi"]:
                    dv2 = self._ae_step(ae, dv0, med)
                    if abs(dv2 - dv0) > 0.2:
                        dv = dv2
                self.ae_dv.setdefault(self._ae_key(cam), dv)
        self.br.render(data, None, None, res=tuple(size), settings=s, state=state, views=views, wait=False, done=measured,
                       warmup=True)

    @staticmethod
    def _read(path):
        with open(path, "rb") as f:
            return f.read()

    def render(self, data, pos, look_at, up=None, fovy=60.0, size=None, state=None, settings=None, out=None):
        """Render the current simulation state from a camera position, look-at point, up direction and vertical field of view
        (degrees). Returns JPEG bytes."""
        return self.render_many(data, [dict(pos=pos, look_at=look_at, up=up, fovy=fovy)], size, state, settings, [out] if out else None)[0]

    def render_mj(self, data, camera_name, size=None, state=None, settings=None, out=None):
        """A camera defined in the MuJoCo model (fixed or mounted on a robot link; its pose is taken from the current data)."""
        return self.render_many(data, [dict(mj_camera=camera_name)], size, state, settings, [out] if out else None)[0]

    def render_body(self, data, body, pos=(0, 0, 0), forward=(1, 0, 0), up=(0, 0, 1), fovy=60.0, size=None, state=None, settings=None, out=None):
        """A camera attached to a body: pos, forward and up are in the body's frame and move with it."""
        return self.render_many(data, [dict(body=body, pos=pos, forward=forward, up=up, fovy=fovy)], size, state, settings, [out] if out else None)[0]

    def close(self):
        self.br.close()
        self._temporary.cleanup()


class BlenderImages:
    """Image backend of the episode framework, with the same call interface as MujocoImages in roboaide/harness/observe.py:
    render(backend, cam, size) -> JPEG bytes. The render process starts on the first image (cold start) and stays up; a new model
    (a new episode's scene) restarts it."""

    def __init__(self, look=None, look_fn=None, settings=None, lowres_settings=None):
        self.look, self.look_fn = look, look_fn
        self.settings, self.lowres_settings = settings, lowres_settings
        self.av, self.model = None, None
        self.latest = None

    def _view(self, backend, wait=True):
        if self.av is None or self.model is not backend.model:
            self.latest = None
            if self.av is not None:
                self.av.close()
            look = self.look if self.look is not None else self.look_fn(backend)
            from .visual_channels import physical_look
            self.av, self.model = AgentView(backend.model, physical_look(backend, look), self.settings, self.lowres_settings, wait=wait), backend.model
        return self.av

    def prewarm(self, backend, cams=None):
        """Start the render process for this backend's scene and queue a warm-up frame, without waiting (see AgentView.prewarm):
        call it as soon as the episode's model and data exist; the first image then costs about as much as any other. cams: the
        cameras the agent will look through (e.g. [dict(mj_camera="robot/head_camera")]), so their exposure is set up too. Reads
        the backend's data now; changes nothing in the simulation. Calling it again for the same model does nothing."""
        if self.av is not None and self.model is backend.model:
            return
        self._view(backend, wait=False).prewarm(backend.data, state=self._state(backend), cams=cams)

    def prime(self, backend, cam, size):
        """Fill the worker's exact-frame cache. Do not advance camera exposure history."""
        view = self._view(backend)
        view.br.wait_idle()
        self.latest = None
        saved = view.ae_dv.copy(), view.ae_last, view.last_ae
        try:
            image = self.render(backend, cam, size)
            if not image or view.br.last_stat.get("unresolved") or view.br.last_stat.get("headfx_fallback"):
                raise RuntimeError(f"Camera preparation failed: {view.br.last_stat}")
        finally:
            view.ae_dv, view.ae_last, view.last_ae = saved

    @property
    def ready(self):
        """The render process has loaded the scene and finished any warm-up frame (False before prewarm or the first image)."""
        return self.av is not None and self.av.idle

    @staticmethod
    def _state(backend):
        """What the picture shows besides the poses: the behaviours' visual state (screens, lamps), the resident's eyes (closed while
        he sleeps at the start), and the liquid (what stands in containers, wet patches, a stream being poured)."""
        from .visual_channels import recorded_state
        return recorded_state(backend)

    @staticmethod
    def _key(backend, cam, size, state):
        # A restore or a display change can occur at an identical timestamp.
        # No scene export or RPC is necessary for an unchanged mounted view.
        if not cam.get("mj_camera") or set(cam) - {"mj_camera", "mount"}:
            return None
        import json
        d = backend.data
        return (id(backend.model), backend.t, tuple(size), cam["mj_camera"],
                d.qpos.tobytes(), d.mocap_pos.tobytes(), d.mocap_quat.tobytes(),
                d.cam_xpos.tobytes(), d.cam_xmat.tobytes(), backend.model.geom_rgba.tobytes(),
                json.dumps(state, sort_keys=True))

    def render(self, backend, cam, size):
        view = self._view(backend)
        state = self._state(backend)
        key = self._key(backend, cam, size, state)
        if self.latest is not None and key == self.latest[0]:
            # Priming defers the exposure history until the first real request.
            _, image, history = self.latest
            view.ae_dv, view.ae_last, view.last_ae = history
            return image
        self.latest = None
        image = view.render_many(backend.data, [cam], size, state=state)[0]
        stats = view.br.last_stat or {}
        if key is not None and image and not stats.get("unresolved") and not stats.get("headfx_fallback"):
            self.latest = key, image, (view.ae_dv.copy(), view.ae_last, view.last_ae)
        return image

    def freeze(self, backend, requests):
        """Keep one private MuJoCo model and data buffer for the resident renderer."""
        import copy

        import mujoco

        from roboaide.resident.posed_garments import bind_camera_copy

        view = self._view(backend)
        state = copy.deepcopy(self._state(backend))
        if len(requests) == 1 and self.latest is not None:
            if self._key(backend, *requests[0], state) == self.latest[0]:
                _, image, history = self.latest
                view.ae_dv, view.ae_last, view.last_ae = history
                return backend.t, lambda _: image
        self.latest = None
        if not hasattr(view, "snapshot"):
            model = copy.copy(backend.model)
            bind_camera_copy(backend.model, model)
            view.snapshot = mujoco.MjData(model)
            view.model = view.br.exp.model = model
        data = view.snapshot
        for field in ("xpos", "xmat", "xquat", "geom_xpos", "geom_xmat", "qpos",
                      "cam_xpos", "cam_xmat", "mocap_pos", "mocap_quat", "bvh_aabb_dyn"):
            if hasattr(data, field):
                np.copyto(getattr(data, field), getattr(backend.data, field))
        data.time = backend.data.time
        for field in ("geom_rgba", "geom_contype", "geom_conaffinity", "geom_size", "geom_aabb", "geom_rbound"):
            np.copyto(getattr(view.model, field), getattr(backend.model, field))

        def render(index):
            cam, size = requests[index]
            return view.render_many(data, [cam], size, state=state)[0]

        return backend.t, render

    def render_many(self, backend, cams, size):
        self.latest = None
        return self._view(backend).render_many(backend.data, cams, size, state=self._state(backend))

    def close(self):
        self.latest = None
        if self.av is not None:
            self.av.close()
            self.av = None
