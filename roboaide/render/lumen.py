"""Asynchronous offscreen Lumen transport. Physics exclusively owns mjData."""

import copy
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import threading
import time
import zlib
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from roboaide.paths import ROOT

from .blender import _screen_images
from .visual_channels import recorded_state

MAX_AGE = 1.0


@dataclass(frozen=True)
class Capture:
    stamp: float
    camera: str
    size: tuple
    frame: Path | dict | None
    lens: dict
    state: dict
    pose: tuple | None = None

    def discard(self):
        if isinstance(self.frame, Path):
            self.frame.unlink(missing_ok=True)

    @property
    def key(self):
        return (self.stamp, self.camera, self.size)


class ImageStream:
    """One in-flight request and one replaceable pending request, with exact reads."""

    def __init__(self, draw):
        self.draw = draw
        self.frames = deque(maxlen=1)
        self.last_capture = None
        self.can_submit = threading.Event()
        self.can_submit.set()
        self.pending = self.active = self.error = None
        self.dropped = 0
        self.complete = 0
        self.stopping = False
        self.cv = threading.Condition()
        self.worker = threading.Thread(target=self._run, name="Lumen", daemon=True)
        self.worker.start()

    def _check(self):
        if self.error is not None:
            raise RuntimeError(f"Lumen stream failed: {self.error}") from self.error
        if self.stopping:
            raise RuntimeError("Lumen stream closed")

    def _lookup(self, key):
        return next((jpg for k, jpg in reversed(self.frames) if k == key), None)

    def latest(self):
        # Both references remain alive after another publication, even if
        # the caller takes seconds to write the requested JPEG.
        with self.cv:
            self._check()
            return (self.last_capture, self.frames[-1][1]) if self.frames else (None, None)

    def get(self, key, snapshot, wait=False):
        # The only producer is the physics thread. Snapshot outside the lock.
        with self.cv:
            self._check()
            jpg = self._lookup(key)
            if jpg is not None:
                return jpg
            known = key == self.active or (self.pending and key == self.pending.key)
        if not known:
            request = snapshot()
            with self.cv:
                if self.stopping or self.error:
                    request.discard()
                    self._check()
                if self.pending:
                    self.pending.discard()
                    self.dropped += 1
                self.can_submit.clear()
                self.pending = request
                self.cv.notify_all()
        if wait:
            with self.cv:
                while True:
                    self._check()
                    jpg = self._lookup(key)
                    if jpg is not None:
                        return jpg
                    self.cv.wait()

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending is not None or self.stopping)
                if self.stopping:
                    return
                item, self.pending = self.pending, None
                self.active = item.key
            try:
                jpg = self.draw(item)
                if not jpg:
                    raise ValueError("Empty Lumen image")
            except Exception as exc:
                with self.cv:
                    self.error = exc
                    self.cv.notify_all()
                return
            finally:
                item.discard()
            with self.cv:
                self.active = None
                if self.stopping:
                    return
                self.complete += 1
                if not self.pending:
                    self.can_submit.set()
                self.frames.append((item.key, jpg))
                self.last_capture = item
                self.cv.notify_all()

    def close(self):
        with self.cv:
            self.stopping = True
            if self.pending:
                self.pending.discard()
                self.pending = None
            self.cv.notify_all()
        self.worker.join(timeout=15)
        with self.cv:
            self.frames.clear()
            self.last_capture = None


INSTALL = Path(ROOT) / ".cache" / "unreal"


def installation():
    paths = [INSTALL / "UnrealEditor", INSTALL / "RaFrame.uproject"]
    if any(not path.is_file() for path in paths):
        raise RuntimeError("Configure the local RaFrame build. See docs/lumen.md")
    return [path.resolve() for path in paths]


def lens(camera, size):
    # MuJoCo camera local -Z is forward and Y up. UE is left-handed with X forward.
    flip = np.diag([1.0, -1.0, 1.0])
    m = flip @ np.asarray(camera["mat"]).reshape(3, 3)
    r = np.stack([-m[:, 2], m[:, 0], m[:, 1]], axis=1)
    angles = np.degrees(
        [np.arcsin(np.clip(r[2, 0], -1, 1)), np.arctan2(r[1, 0], r[0, 0]), np.arctan2(-r[2, 1], r[2, 2])]
    )
    hfov = math.degrees(2 * math.atan(size[0] / size[1] * math.tan(math.radians(camera["fovy"]) / 2)))
    return dict(camera=[*(flip @ camera["pos"] * 100), *angles], hfov=hfov, size=list(size))


class Editor:
    def __init__(self, folder, pack=None):
        self.folder = folder
        editor, project = installation()
        for name in ("user", "tmp", "home", "xdg", "gl", "ddc"):
            (folder / name).mkdir(mode=0o700)
        # Give each process its own writable project. No shared maps or asset transactions.
        local = folder / project.stem
        local.mkdir()
        for sub in ("Binaries", "Config", "Source"):
            shutil.copytree(project.parent / sub, local / sub)
        # An editor import can cross the autosave interval during warmup.
        # Saving thousands of disposable assets blocks subsequent observations.
        prefs = local / "Config" / "DefaultEditorPerProjectUserSettings.ini"
        prefs.write_text("[/Script/UnrealEd.EditorLoadingSavingSettings]\nbAutoSaveEnable=False\n")
        shutil.copyfile(project, local / project.name)
        # Scope the pools to this one offscreen camera. Configure them
        # before the first viewport allocates the default editor pools.
        with (local / "Config" / "DefaultEngine.ini").open("a") as cfg:
            cfg.write(
                "\n[SystemSettings]\n"
                "r.Nanite.Streaming.StreamingPoolSize=192\n"
                "r.RenderTargetPoolMin=128\n"
                "r.LumenScene.SurfaceCache.AtlasSize=3072\n"
                "r.Shadow.Virtual.MaxPhysicalPages=2048\n"
            )
        self.content = local / "Content"
        self.content.mkdir()
        self.assets = None
        if pack is not None:
            identity = hashlib.sha256(b"RaFrame /Game/Online static meshes v1")
            for path in (editor, project, *sorted((project.parent / "Binaries").rglob("*.so"))):
                st = path.stat()
                identity.update(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode())
            self.assets = pack / ("native-" + identity.hexdigest()[:16])
            if self.assets.exists():
                (self.content / "Online").symlink_to(self.assets / "Online")
                shutil.copyfile(self.assets / "meshes.json", folder / "meshes.json")

        gpu = os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if not gpu.isdigit():
            raise RuntimeError("Select a numeric GPU for offscreen Vulkan")
        pci = subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=pci.bus_id", "--format=csv,noheader"], text=True
        ).strip()
        pci = pci.lower()[-12:].replace(":", "_").replace(".", "_")
        env = dict(
            CUDA_VISIBLE_DEVICES=gpu,
            DRI_PRIME="pci-" + pci + "!",
            MESA_VK_DEVICE_SELECT_FORCE_DEFAULT_DEVICE="1",
            LANG="C.UTF-8",
            PATH="/usr/bin:/bin",
            RA_TEST=str(folder),
            SDL_AUDIODRIVER="dummy",
            TMPDIR=str(folder / "tmp"),
            XDG_RUNTIME_DIR=str(folder / "xdg"),
            HOME=str(folder / "home"),
            XDG_CACHE_HOME=str(folder / "home/cache"),
            __GL_SHADER_DISK_CACHE_PATH=str(folder / "gl"),
            XDG_DATA_DIRS=str(INSTALL / "share") + ":/usr/local/share:/usr/share",
            LD_LIBRARY_PATH=":".join(str(p) for p in sorted(INSTALL.glob("lib*")) if p.is_dir()),
        )
        if self.assets is not None:
            from .lumen_assets import cache_root

            ddc = cache_root() / "ddc"
            ddc.mkdir(exist_ok=True)
            env["UE-LocalDataCachePath"] = str(ddc)
        else:
            env["UE-LocalDataCachePath"] = str(folder / "ddc")
        if Path("/etc/vulkan/icd.d/nvidia_icd.json").exists():
            env["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
        script = Path(__file__).with_name("lumen_editor.py")
        args = [
            editor,
            local / project.name,
            "-vulkan",
            "-sm6",
            "-RenderOffscreen",
            "-unattended",
            "-NoSplash",
            "-vmapoolevict",
            "-nosound",
            "-NoP4",
            "-NoMessaging",
            "-DisablePlugins=UdpMessaging,TcpMessaging",
            "-NoLiveCoding",
            "-NoCrashDialog",
            "-NoTraceServer",
            "-NoSendAnalytics",
            "-NoAnalytics",
            "-NoWebBrowser",
            "-NoZenAutoLaunch",
            "-NoAssetRegistryCache",
            "-DDC=(Local)",
            "-DDC-NoDefaultGraph",
            "-nopause",
            "-stdout",
            "-FullStdOutLogOutput",
            "-NoLoadingScreen",
            "-ResX=854",
            "-ResY=480",
            "-NumCores=6",
            "-ini:Engine:[DevOptions.Shaders]:ShaderCompilerCoreCountThreshold=1,[DevOptions.Shaders]:PercentageUnusedShaderCompilingThreads=50,[HTTP]:bEnableHttp=False,[HTTP]:bUseNullHttp=True",
            f"-UserDir={folder}/user",
            f"-abslog={folder}/engine.log",
            f"-ExecutePythonScript={script}",
        ]
        with (folder / "console.log").open("wb") as log:
            self.proc = subprocess.Popen(
                args, cwd=editor.parents[3], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        self.seq = 0

    def capture(self, packet):
        self.seq += 1
        if self.seq == 1 and self.assets is not None:
            packet["save_assets"] = True
        packet["seq"] = self.seq
        root = self.folder
        path = root / "pending"
        path.write_text(json.dumps(packet, allow_nan=False))
        path.replace(root / "request.json")
        reply = root / "reply.json"
        # The connected house imports several large glTF files sequentially.
        limit = 3600 if len(packet.get("chunks", ())) > 1 else 1500
        deadline = time.monotonic() + (limit if self.seq == 1 else 30)
        while not reply.exists():
            if (root / "error.json").exists():
                raise RuntimeError(json.loads((root / "error.json").read_text()))
            if self.proc.poll() is not None or time.monotonic() > deadline:
                with (root / "console.log").open("rb") as log:
                    log.seek(max(0, os.fstat(log.fileno()).st_size - 6000))
                    raise RuntimeError("UE exited or timed out: " + log.read().decode(errors="replace"))
            time.sleep(0.002)
        receipt = json.loads(reply.read_bytes())
        reply.unlink()
        if receipt["seq"] != self.seq:
            raise RuntimeError("Stale Lumen response")
        if (
            self.seq == 1
            and self.assets is not None
            and not self.assets.exists()
            and (root / "meshes.json").is_file()
            and not (self.content / "Online").is_symlink()
        ):
            with tempfile.TemporaryDirectory(dir=self.assets.parent) as stage:
                shutil.copytree(self.content / "Online", Path(stage) / "Online")
                shutil.copyfile(root / "meshes.json", Path(stage) / "meshes.json")
                try:
                    os.rename(stage, self.assets)
                except OSError:
                    if not self.assets.exists():
                        raise
        rgb = root / "frame0000.rgb"
        raw = rgb.read_bytes()
        rgb.unlink()
        if zlib.crc32(raw) != int(receipt["crc"], 16) or len(raw) != 3 * math.prod(packet["size"]):
            raise RuntimeError("Incomplete Lumen readback")
        image = Image.frombytes("RGB", tuple(packet["size"]), raw)
        stream = io.BytesIO()
        image.save(stream, "JPEG", quality=85)
        return stream.getvalue()

    def close(self):
        (self.folder / "stop").touch()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def near_view(points, camera, size):
    """Keep full clothing fits if the skinned bounds touch the padded frustum."""
    if not len(points):
        return False
    # Reject only when every vertex is beyond the same plane. A face
    # crossing the view can have all its vertices outside different edges.
    y = math.tan(math.radians(camera["fovy"]) / 2)
    x = y * size[0] / size[1]
    planes = np.array([[1, 0, x], [-1, 0, x], [0, 1, y], [0, -1, y], [0, 0, 1]])
    planes = planes @ np.asarray(camera["mat"]).reshape(3, 3).T
    thresholds = planes @ camera["pos"] + 0.25 * np.linalg.norm(planes, axis=1)
    for plane, limit in zip(planes.astype(np.float32), thresholds):
        if (points @ plane).min() > limit:
            return False
    return True


class PoseExporter:
    """The consumer owns a private model for distance queries and clothing fits.

    No views of live physics buffers cross the queue. Capture both geometry
    transforms and the mutable masks of devices that can park or reveal parts.
    All input rows retain the ordering of the static stage.
    """

    def __init__(self, exporter):
        import mujoco

        from roboaide.resident.posed_garments import bind_camera_copy

        self.exporter = copy.copy(exporter)
        self.model = copy.copy(exporter.model)
        self.exporter.model = self.model
        self.data = mujoco.MjData(self.model)
        bind_camera_copy(exporter.model, self.model)
        self.last_skin = None

    def stable_skin(self, vertices):
        # Avoid re-uploading the entire resident for a few micrometres of
        # settling. The reference is the last sent mesh, never an average.
        if self.last_skin is not None and np.max(np.abs(vertices - self.last_skin), initial=0) <= 1e-5:
            return self.last_skin
        self.last_skin = vertices.copy()
        return self.last_skin

    @staticmethod
    def inputs(model, data):
        return (
            data.xpos,
            data.xmat,
            data.xquat,
            data.geom_xpos,
            data.geom_xmat,
            data.qpos,
            model.geom_rgba,
            model.geom_contype,
            model.geom_conaffinity,
            model.geom_size,
            model.geom_aabb,
            model.geom_rbound,
        )

    @classmethod
    def snapshot(cls, backend):
        return tuple(a.copy() for a in cls.inputs(backend.model, backend.data))

    def arrays(self, pose, camera=None, size=None):
        for dst, src in zip(self.inputs(self.model, self.data), pose, strict=True):
            np.copyto(dst, src)

        # Outside the view keep the current bone-driven mesh for reflections
        # and shadows. Visible people get the same detailed fit as offline.
        def visible(points):
            return camera is None or near_view(points, camera, size)

        return self.exporter.frame_arrays(self.data, fit_clothing_if=visible, filter_skin=self.stable_skin)


class LumenImages:
    """Drive a prepared Lumen scene directly from the robot world."""

    def __init__(self, source):
        # Keep the authored look, never a reference to a Cycles client.
        self.look = getattr(source, "look", None)
        self.look_fn = getattr(source, "look_fn", None)
        self.settings = getattr(source, "settings", None)
        self.allow_build = False
        self.cache_gib = 64
        self.stream = self.editor = None
        self.serial = 0
        self.exposures = {}
        self.previous_camera = None
        self.metrics = dict(rendered=0, late=0, skipped=0, max_ms=0.0, total_ms=0.0, snapshot_ms=0.0)

    def prewarm(self, backend, cams):
        from . import RENDER_WORK_DIR

        if hasattr(self, "work"):
            return
        RENDER_WORK_DIR.mkdir(parents=True, exist_ok=True)
        self.leases = ExitStack()
        self.work = tempfile.TemporaryDirectory(prefix="lumen-", dir=RENDER_WORK_DIR)
        self.path = Path(self.work.name)

    def bind_opening(self, backend):
        """Resolve the static pack against the opening, even on a later restore."""
        from .lumen_assets import prepare
        from .lumen_scene import Scene

        if getattr(self, "scene", None) is not None:
            return
        if not hasattr(self, "work"):
            self.prewarm(backend, [])
        opening = recorded_state(backend) or {}
        self.exp, spec, self.pack = prepare(
            self.path, backend, self, opening, self.leases, allow_build=self.allow_build
        )
        self.scene = Scene(self.path, spec, backend.model, _screen_images(opening))

    def start(self, backend):
        if self.editor is None:
            self.bind_opening(backend)
            self.editor = Editor(self.path, self.pack)

    def _draw(self, capture):
        begin = time.monotonic()
        frame = (
            self.poses.arrays(capture.pose, capture.lens, capture.size) if capture.pose is not None else capture.frame
        )
        packet = self.scene.packet(frame, capture.state)
        sync = time.monotonic()
        packet.update(lens(capture.lens, capture.size))
        # Balance once per mounted camera, then lock exposure. A switch off must
        # actually darken a room. Never adapt using future states or a hidden view.
        from .agent_view import _median_luminance

        camera = capture.camera
        # Reset temporal history *before* metering a different lens. Resetting
        # after warm-up loses Lumen's accumulated indirect lighting.
        if self.previous_camera is not None and camera != self.previous_camera:
            packet["cut"] = True
        if camera not in self.exposures:
            packet["ev"] = 6.72
            preview = self.editor.capture(packet)
            packet["layers"] = {}
            packet["objects"] = {}
            packet.pop("cut", None)
            packet["settle"] = True
            median = _median_luminance(preview, None)
            adjustment = 1.8 * math.log2(max(median, 0.02) / 0.46)
            self.exposures[camera] = 6.72 + min(1.6, max(-1.6, adjustment))
        packet["ev"] = self.exposures[camera]
        self.previous_camera = camera
        jpg = self.editor.capture(packet)
        if not self.metrics["rendered"] and hasattr(self, "pack"):
            from .lumen_assets import account

            account(self.pack, self.cache_gib)
        if self.metrics["rendered"]:
            elapsed = round(1000 * (time.monotonic() - begin), 2)
            self.metrics["total_ms"] += elapsed
            self.metrics["max_ms"] = max(self.metrics["max_ms"], elapsed)
            self.metrics["late"] += int(elapsed > 1000 * MAX_AGE)
            self.metrics["sync_ms"] = self.metrics.get("sync_ms", 0.0) + (sync - begin) * 1000
        self.metrics["rendered"] += 1
        return jpg

    def _get(self, backend, cam, size, wait):
        key = (backend.t, cam["mj_camera"], tuple(size))

        def snapshot():
            t = time.perf_counter()
            self.serial += 1

            pose = self.poses.snapshot(backend)
            c = self.exp.camera(backend.data, key[1])
            state = _screen_images(recorded_state(backend) or {})
            captured = Capture(*key, None, c, json.loads(json.dumps(state)), pose)
            elapsed = 1000 * (time.perf_counter() - t)
            if self.serial == 1:
                self.metrics["startup_snapshot_ms"] = round(elapsed, 2)
            else:
                self.metrics["snapshot_ms"] += elapsed
            return captured

        return self.stream.get(key, snapshot, wait=wait)

    def prime(self, backend, cam, size):
        self.head = cam, size
        self.start(backend)
        if self.stream is None:
            self.poses = PoseExporter(self.exp)
            self.stream = ImageStream(self._draw)
        self._get(backend, cam, size, True)

    def submit(self, backend, *, endpoint=False):
        if self.stream is None or not hasattr(self, "head"):
            return
        if endpoint or self.stream.can_submit.is_set():
            self._get(backend, *self.head, False)

    def render(self, backend, cam, size):
        if self.stream is None:
            self.prime(backend, cam, size)
        previous, jpg = self.stream.latest()
        self.observed_at = backend.t
        if previous and previous.key[1:] == (cam["mj_camera"], tuple(size)):
            age = backend.t - previous.stamp
            if age == 0:
                return jpg
            if 0 < age <= MAX_AGE and cam == self.head[0]:
                # A stopped camera can still see an object moving. Bound both
                # camera and scene drift, and require the same discrete state.
                lens_now = self.exp.camera(backend.data, cam["mj_camera"])
                if (
                    np.max(np.abs(np.subtract(lens_now["mat"], previous.lens["mat"]))) < 0.002
                    and np.linalg.norm(np.subtract(lens_now["pos"], previous.lens["pos"])) < 0.002
                    and np.max(np.abs(backend.data.xpos - previous.pose[0]), initial=0) < 0.002
                    and np.max(np.abs(backend.data.xmat - previous.pose[1]), initial=0) < 0.002
                    and np.array_equal(backend.model.geom_rgba, previous.pose[6])
                    and json.loads(json.dumps(_screen_images(recorded_state(backend) or {}))) == previous.state
                ):
                    self.observed_at = previous.stamp
                    return jpg
        return self._get(backend, cam, size, True)

    def close(self):
        if self.stream:
            self.stream.close()
            self.metrics["skipped"] = self.stream.dropped
        if self.editor:
            self.editor.close()
            self.editor = None
        if self.stream:
            self.stream.worker.join(timeout=5)
            self.stream = None
        self.poses = None
        if hasattr(self, "work"):
            self.work.cleanup()
            del self.work
            self.leases.close()
        self.exp = self.scene = None
