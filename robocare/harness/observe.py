"""Observation on the robot side: camera rendering. (run_code is in harness/run_code/.)

Benchmark robots request images from their mounted cameras with the look tool. They do not receive fixed views.
The generic interface also supports virtual viewpoints registered by a scene for other callers. These are not
physical devices installed in the home. Images are never pushed automatically.
Rendering happens in the sim server process; images are saved under images/ in the robot's workspace (so its run_code programs can read
them too), and the RPC carries only relative paths, at most MAX_IMAGES_PER_CALL per call.
Choosing cameras and registering saved images follow RoboTeam (MIT, github.com/changxuanfan/RoboTeam): runtime/world/service.py
selected_cameras and sim/render/image.py.
"""

import os
import time

from robocare.render.presets import AGENT, SensorFrame, encode_frame

MAX_IMAGES_PER_CALL = 4
SIZES = {
    "camera": tuple(AGENT["res"]),
    "camera_lowres": (320, 180),
    "ground_truth": tuple(AGENT["res"]),
}  # per-camera sizes are capped by the observation condition
OBSERVATIONS = tuple(SIZES)


class MujocoImages:
    """Offscreen backend. Mounted sensors return SensorFrame, virtual views return JPEG bytes.
    A camera's lens shift (shift_x / shift_y) is not applied here (MuJoCo's free camera has none): the picture is the unshifted view."""

    def __init__(self, *, proxy=False):
        self.proxy = proxy
        self._collision = None
        self.r = {}
        self._devices = None

    def render(self, backend, cam, size):
        m = backend.model
        # The default near plane scales with the full world extent. In HOME this can
        # clip an entire handheld appliance. Keep the change local to the RGB pass.
        znear = m.vis.map.znear
        try:
            if m.stat.extent > 0:
                m.vis.map.znear = min(znear, 0.02 / m.stat.extent)
            return self._render(backend, cam, size)
        finally:
            m.vis.map.znear = znear

    def _render(self, backend, cam, size):
        import mujoco
        import numpy as np
        from PIL import Image

        m, d = backend.model, backend.data
        w, h = size
        if self._devices is None:
            from robocare.render.gl_devices import prepare

            look = getattr(backend, "scene_look", None) or {}
            self._devices = prepare(
                m,
                getattr(backend, "scene_id", None),
                {"images": look.get("images", {}), "object_displays": look.get("object_displays", {})},
            )
        if size not in self.r:
            m.vis.global_.offwidth, m.vis.global_.offheight = (
                max(m.vis.global_.offwidth, w),
                max(m.vis.global_.offheight, h),
            )
            # Do not truncate a whole-apartment view at the renderer's default capacity.
            slots = m.ngeom + m.nskin + m.nsite + m.ntendon + len(self._devices.mounts)
            self.r[size] = mujoco.Renderer(m, h, w, max_geom=max(10000, slots + 512))
        r = self.r[size]
        from robocare.resident.posed_garments import update_skin_scene

        def update(camera):
            if not self.proxy:
                r.update_scene(d, camera=camera)
                return
            if self._collision is None:
                from robocare.render.gl_devices import CollisionProxy

                self._collision = CollisionProxy(m)
            self._collision.update(r, m, d, camera)

        if "mj_camera" in cam:
            update(cam["mj_camera"])
        else:
            c = mujoco.MjvCamera()
            pos, at = np.asarray(cam["pos"], float), np.asarray(cam["look_at"], float)
            v = at - pos
            c.type, c.lookat[:] = mujoco.mjtCamera.mjCAMERA_FREE, at
            c.distance = float(np.linalg.norm(v))
            c.azimuth, c.elevation = (
                float(np.degrees(np.arctan2(v[1], v[0]))) if abs(v[0]) + abs(v[1]) > 1e-6 else 90.0,
                float(np.degrees(np.arcsin(v[2] / max(c.distance, 1e-9)))),
            )
            old = m.vis.global_.fovy
            m.vis.global_.fovy = cam.get("fovy", 60.0)
            try:
                update(c)
            finally:
                m.vis.global_.fovy = old
        update_skin_scene(m, d, r.scene)
        draw = getattr(backend, "draw_camera_geometry", None)
        if draw is not None:
            draw(r.scene)
        visual = getattr(getattr(backend, "sim", None), "visual_state", None)
        if visual or self._devices.mounts:
            visual = visual or {}
            self._devices.add(r.scene, m, d, visual)
        rgb = r.render()
        if visual:
            self._devices.draw(r, rgb, visual)
        calibration = backend.robot.capture_calibration(cam["sensor"], size) if "sensor" in cam else None
        return encode_frame(Image.fromarray(rgb), calibration)


class MujocoProxyImages(MujocoImages):
    """Diagnostic geometry, not material appearance. Keep this name distinct in image and performance logs."""

    def __init__(self):
        super().__init__(proxy=True)

    def close(self):
        for renderer in self.r.values():
            renderer.close()
        self.r.clear()


def scene_images(kind, *, time="day", look_fn=None):
    """Bind the selected camera to a completed room."""
    from robocare.render import presets

    if kind == "lumen":
        from robocare.render.lumen import Appearance, LumenImages

        if look_fn is None:

            def look_fn(backend):
                return presets.s01_look(backend.scene_look, "agent", time=time)

        return LumenImages(Appearance(look_fn=look_fn))
    raise ValueError(f"Unknown scene renderer {kind}")


IMAGE_BACKENDS = {"mujoco": MujocoImages}


def check_renderer(expected, images):
    """Never let the stand-in default silently replace a requested renderer."""
    if expected == "lumen":
        from robocare.render.lumen import LumenImages

        if isinstance(images, LumenImages):
            return
    elif isinstance(images, MujocoImages) and images.proxy is (expected == "mujoco_proxy"):
        return
    raise RuntimeError(f"Expected {expected} RGB, got {type(images).__name__}; refusing to substitute another renderer")


class Cameras:
    def __init__(self, ep, observation, images=None):
        self.ep, self.observation, self.images = ep, observation, images or MujocoImages()
        self.expected_images = None  # set from the live manifest only; replay and capture never render
        b = ep.b
        self.fixed = (
            {} if getattr(b.robot, "ROBOT_CAMERAS_ONLY", False) else dict(getattr(b.reg, "cameras", {}))
        )  # the line-up robot layer never gets the room cameras
        rc = b.robot.cameras() if hasattr(b.robot, "cameras") else {}
        self.robot = {
            n: dict(mj_camera=c, mount=b.model.body(b.model.cam_bodyid[b.model.camera(c).id]).name)
            for n, c in rc.items()
        }
        if hasattr(b.robot, "capture_calibration"):
            for name, camera in self.robot.items():
                camera["sensor"] = name
        self.hand = {
            n for n in rc if getattr(b.robot, "moves_with_hand", lambda n: False)(n)
        }  # cameras that move with a hand: their pictures are turned upright when taken
        self.turns = (
            {n: int(b.robot.upright_turns(n)) for n in rc if n not in self.hand}
            if hasattr(b.robot, "upright_turns")
            else {}
        )  # a camera mounted on its side: its picture is given upright
        self.sizes = (
            {n: tuple(b.robot.colour_size(n, SIZES[observation])) for n in rc}
            if hasattr(b.robot, "colour_size")
            else {}
        )  # each camera's own proportions
        self.n = 0
        self.wall = []  # time to produce each image (wall seconds); the first includes the image backend's cold start

    def prepare(self):
        """Warm the selected renderer and its live views before the first tool call."""
        renderer = self.images
        if renderer is None or not hasattr(renderer, "prime") or not self.robot:
            return None
        name = next((n for n in self.robot if "head" in n), next(iter(self.robot)))
        size = self.sizes.get(name, SIZES[self.observation])
        if getattr(self, "expected_images", None) == "lumen":
            order = [name, *(key for key in self.robot if key != name)]
            renderer.mounted = tuple((self.robot[key], self.sizes.get(key, SIZES[self.observation])) for key in order)
        renderer.prime(self.ep.b, self.robot[name], size)
        return name

    def close(self):
        if hasattr(self.images, "close"):
            self.images.close()

    def names(self):
        return sorted(self.fixed) + sorted(self.robot)

    def public(self):
        """List mounted cameras and, for callers that allow them, virtual views with pose and field of view."""
        import math

        w, h = SIZES[self.observation]

        def K(
            fovy, sx=0.0, sy=0.0
        ):  # pinhole intrinsics (pixels): square pixels, vertical field of view fovy; principal point at the
            f = (h / 2) / math.tan(
                math.radians(fovy) / 2
            )  # image center, moved by a lens shift (fractions of the larger side)
            return dict(
                fx=round(f, 2), fy=round(f, 2), cx=w / 2 - sx * max(w, h), cy=h / 2 + sy * max(w, h), width=w, height=h
            )

        return dict(
            fixed=[
                dict(
                    name=n,
                    pos=c["pos"],
                    look_at=c["look_at"],
                    up=[0, 0, 1]
                    if abs(c["pos"][0] - c["look_at"][0]) + abs(c["pos"][1] - c["look_at"][1]) > 1e-6
                    else [1, 0, 0],
                    fovy=c.get("fovy", 60.0),
                    intrinsics=K(c.get("fovy", 60.0), c.get("shift_x", 0.0), c.get("shift_y", 0.0)),
                    desc=c.get("desc", ""),
                    **{k: c[k] for k in ("shift_x", "shift_y") if c.get(k)},
                )
                for n, c in sorted(self.fixed.items())
            ],
            robot=[
                dict(
                    name=n,
                    mount=c["mount"],
                    image_size=list(self._given(n)),
                    **(
                        {"note": "mounted on its side; the picture is given upright"}
                        if self.turns.get(n, 0) % 2
                        else {}
                    ),
                    **(
                        {
                            "note": "moves with the hand; the picture is turned to the quarter turn nearest to upright, so width and height may be exchanged"
                        }
                        if n in self.hand
                        else {}
                    ),
                )
                for n, c in sorted(self.robot.items())
            ],
            image_size=list(SIZES[self.observation]),
            max_per_call=MAX_IMAGES_PER_CALL,
        )

    def _given(self, n):
        """(width, height) of camera n's picture as the model gets it."""
        w, h = self.sizes.get(n, SIZES[self.observation])
        return (h, w) if self.turns.get(n, 0) % 2 else (w, h)

    def shoot(self, names):
        """Takes pictures. Returns ([{id, camera, path, t, width, height}], error message). path is relative to the robot's workspace."""
        ep = self.ep
        names = list(dict.fromkeys(names))
        bad = [n for n in names if n not in self.fixed and n not in self.robot]
        if bad:
            return [], f"there is no camera {bad}; the cameras are {self.names()}"
        if len(names) > MAX_IMAGES_PER_CALL:
            return [], f"at most {MAX_IMAGES_PER_CALL} images per call"
        if names and ep.log.dir and not ep.log.mute and self.expected_images is not None:
            check_renderer(self.expected_images, self.images)
        out, size = [], SIZES[self.observation]
        frozen = None
        # Fixed-step checks also need a single publication for a camera group.
        # Episode.during runs synchronously when the clock is stopped.
        if names and ep.log.dir and not ep.log.mute and (len(names) > 1 or getattr(ep, "continuous", False)):
            impl = self.images
            if hasattr(impl, "freeze"):
                requests = [(self.fixed.get(n) or self.robot[n], self.sizes.get(n, size)) for n in names]
                stamp, frozen = impl.freeze(ep.b, requests)
        for index, n in enumerate(names):
            self.n += 1
            rel = os.path.join("images", f"{self.n:04d}_{n}.jpg")
            size = self.sizes.get(n, SIZES[self.observation])
            rec = dict(id=self.n, camera=n, path=rel, t=round(ep.sim_time(), 2), width=size[0], height=size[1])
            if ep.log.dir and not ep.log.mute:
                w0 = time.time()
                try:
                    if frozen:
                        data = ep.during(lambda i=index: frozen(i), camera=True)
                        if ep.s["over"] is not None:
                            return [], "episode ended during capture"
                        observed = stamp
                    else:
                        data = self.images.render(ep.b, self.fixed.get(n) or self.robot[n], size)
                        observed = getattr(self.images, "observed_at", None)
                    if observed is not None:
                        rec["t"] = round(ep.sim_time() - (ep.b.t - observed), 3)
                    if isinstance(data, SensorFrame):
                        rec.update(data.calibration)
                        rec["width"], rec["height"] = rec["intrinsics"]["width"], rec["intrinsics"]["height"]
                        data = data.jpeg
                    elif "sensor" in self.robot.get(n, {}):
                        raise RuntimeError("Missing exposure calibration for mounted RGB camera")
                except Exception as e:  # a broken image back end ends the run as a harness failure; it is never replaced by another renderer
                    ep.event(
                        "harness",
                        "image_backend_failed",
                        backend=type(self.images).__name__,
                        error=f"{type(e).__name__}: {e}"[:300],
                    )
                    raise RuntimeError(
                        f"image back end {type(self.images).__name__} failed: {type(e).__name__}: {e}"
                    ) from e
                self.wall.append(round(time.time() - w0, 3))
                p = os.path.join(ep.log.dir, "workspace", rel)
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p, "wb") as f:
                    f.write(data)
                if getattr(ep, "debug", False):
                    from .media import capture

                    capture(ep.log, rel, data, float(ep.b.t if observed is None else observed))
                rec["bytes"] = len(data)
                missing = self.images.unresolved() if hasattr(self.images, "unresolved") else []
                # The worker reports the actual device after startup. Keep this in the run log, not the robot reply.
                impl = getattr(self.images, "impl", self.images)
                worker = getattr(getattr(impl, "av", None), "br", None)
                device = (getattr(worker, "startup_stat", None) or {}).get("device")
                ep.log.image(
                    dict(
                        rec,
                        call=ep.cur_call,
                        render_wall_s=self.wall[-1],
                        backend=type(self.images).__name__,
                        **({"render_device": device} if device else {}),
                        **({"unresolved": missing} if missing else {}),
                    )
                )
            out.append(rec)
        if frozen:
            for record in out:
                record["age_s"] = round(max(0.0, ep.b.t - stamp), 3)
        return out, None
