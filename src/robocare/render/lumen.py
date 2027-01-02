"""Asynchronous offscreen Lumen transport. Physics exclusively owns mjData."""

import copy
import fcntl
import hashlib
import json
import math
import mmap
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from collections import deque
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from robocare import cores, paths
from robocare.paths import ROOT

from . import DEFAULT_LUMEN_CACHE_GIB, GPU_GATE, _request_lumen_rt, water_fx
from .presets import encode_frame
from .scene_inputs import screen_images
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
    extra: tuple = ()

    @property
    def views(self):
        return ((self.camera, self.size, self.lens), *self.extra)

    def discard(self):
        if isinstance(self.frame, Path):
            self.frame.unlink(missing_ok=True)

    @property
    def key(self):
        return (self.stamp, self.camera, self.size, *((n, size) for n, size, _ in self.extra))


def _bundle(results):
    """Publish all images together. The editor receiver completes in FIFO order."""
    if len(results) == 1:
        return results[0]
    if not isinstance(results[-1], Future):
        return tuple(results)
    bundle = Future()

    def complete(_):
        try:
            bundle.set_result(tuple(f.result() for f in results))
        except Exception as exc:
            bundle.set_exception(exc)

    results[-1].add_done_callback(complete)
    return bundle


class ImageStream:
    """Bounded in-flight snapshots and one replaceable pending snapshot."""

    def __init__(self, draw, capacity=2):
        self.capacity = capacity
        self.draw = draw
        self.frames = deque(maxlen=1)
        self.last_capture = None
        self.can_submit = threading.Event()
        self.can_submit.set()
        self.pending = self.error = None
        self.active = set()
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
            known = key in self.active or (self.pending and key == self.pending.key)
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

    def _publish(self, item, result):
        with self.cv:
            self.active.remove(item.key)
            if self.stopping:
                return
            try:
                jpg = result.result() if isinstance(result, Future) else result
                if not jpg:
                    raise ValueError("Empty Lumen image")
                self.complete += 1
                self.frames.append((item.key, jpg))
                self.last_capture = item
            except Exception as exc:
                self.error = exc
            if not self.pending:
                self.can_submit.set()
            self.cv.notify_all()

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(
                    lambda: (
                        self.stopping or self.error or (self.pending is not None and len(self.active) < self.capacity)
                    )
                )
                if self.stopping or self.error:
                    return
                item, self.pending = self.pending, None
                self.active.add(item.key)
            try:
                # Submission consumes the pose. Release it before waking
                # a caller that may immediately reuse the same scratch path.
                try:
                    result = self.draw(item)
                finally:
                    item.discard()
                if isinstance(result, Future):
                    # The editor's one FIFO receiver finishes frames in submission order.
                    result.add_done_callback(lambda f, capture=item: self._publish(capture, f))
                    with self.cv:
                        if not self.pending and len(self.active) < self.capacity:
                            self.can_submit.set()
                else:
                    self._publish(item, result)
            except Exception as exc:
                with self.cv:
                    self.error = exc
                    self.cv.notify_all()
                return

    def drain(self):
        with self.cv:
            self.cv.wait_for(lambda: self.error or self.stopping or (not self.pending and not self.active))
            self._check()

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
    paths = [INSTALL / "UnrealEditor", INSTALL / "RoboCareRenderer.uproject"]
    if any(not path.is_file() for path in paths):
        raise RuntimeError("Configure the local RoboCareRenderer build. See docs/lumen.md")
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


MAX_WIDTH, MAX_HEIGHT = 1920, 1080  # RoboCareRenderer's two independent readback limits
SLOT_BYTES = MAX_WIDTH * MAX_HEIGHT * 3


def _render_size(size):
    """Supersample without changing the lens, returned pixels or RGB slot layout."""
    width, height = size
    if not (0 < width <= MAX_WIDTH and 0 < height <= MAX_HEIGHT):
        raise ValueError(f"Unsupported Lumen camera resolution: {size}")
    scale = min(1.5, MAX_WIDTH / width, MAX_HEIGHT / height)
    return round(width * scale), round(height * scale)


def _downsample(image, size, workers):
    """Parallelize the 3:2 reduction without changing Lanczos taps or rounding."""
    if workers is None or image.size != (1920, 1080) or size != (1280, 720):
        return image.resize(size, Image.Resampling.LANCZOS)

    def strip(top):
        # Lanczos has radius three. Four extra output rows cover the filter
        # and keep each crop aligned to the same integer input pixel grid.
        lo, hi = max(0, top - 4), min(720, top + 180 + 4)
        source = image.crop((0, lo * 3 // 2, 1920, hi * 3 // 2))
        scaled = source.resize((1280, hi - lo), Image.Resampling.LANCZOS)
        return scaled.crop((0, top - lo, 1280, top - lo + 180))

    pending = [(y, workers.submit(strip, y)) for y in (0, 180, 360)]
    result = Image.new(image.mode, size)
    result.paste(strip(540), (0, 540))
    for y, future in pending:
        result.paste(future.result(), (0, y))
    return result


class EditorDisconnected(RuntimeError):
    """Transport loss before a complete frame, distinct from a scene error."""


def _startup_activity(pid, folder):
    """Linux editor and compiler activity, including workers launched by other threads."""
    pending = [str(pid)]
    ticks = {}
    while pending:
        current = pending.pop()
        if current in ticks:
            continue
        process = Path("/proc") / current
        # The process name in parentheses can contain spaces. Include CPU
        # time of children which have already exited and been waited for.
        fields = (process / "stat").read_bytes().rsplit(b")", 1)[1].split()
        ticks[current] = sum(map(int, fields[11:15]))
        for children in process.glob("task/*/children"):
            pending.extend(children.read_text().split())
    stamps = tuple(p.stat().st_mtime_ns for p in folder.glob("*.log"))
    return stamps, frozenset(ticks), sum(ticks.values()) / os.sysconf("SC_CLK_TCK")


# Leave headroom in the simulator launcher's 4200 s connection window.
# A first Vulkan SM6 build can take more than 30 min under contention.
SHADER_TIMEOUT_S = 3600
WARM_TIMEOUT_S = 1800


def shader_key(editor, config):
    digest = hashlib.sha256(editor.with_suffix(".modules").read_bytes())
    digest.update(config.read_bytes())
    return ".ready-" + digest.hexdigest()


def _shader_cache(editor, config, folder, resources, cancel=None):
    """Compile global shaders once on a cold host, including concurrent batch launches.

    The gate only controls startup load. Unreal checks its own derived data
    keys and the application still checks scene and opening identities.
    """
    root = Path(paths.USER_CACHE) / "unreal-ddc"
    try:
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        marker = root / shader_key(editor, config)
        if marker.exists():
            return root, None
        lock = resources.enter_context(marker.with_suffix(".lock").open("a"))
        started = time.monotonic()
        deadline = started + SHADER_TIMEOUT_S
        report_at = started + 30
        while not marker.exists():
            if cancel is not None and cancel.is_set():
                raise CancelledError()
            now = time.monotonic()
            if now >= report_at:
                print(f"Waiting for shared Unreal shaders ({now - started:.0f}s)", file=sys.stderr, flush=True)
                report_at = now + 30
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise RuntimeError("Timed out waiting for the first Unreal shader build") from None
                time.sleep(0.25)
            else:
                if not marker.exists():
                    return root, marker
        lock.close()
        return root, None
    except OSError:
        # A read-only home can still render using disposable derived data.
        return folder / "ddc", None


def configure_shaders(config, *, hardware):
    """Configure the disposable project copy used by warmup and capture."""
    with config.open("a") as cfg:
        cfg.write(
            "\n[SystemSettings]\n"
            # The editor script sets histogram bounds in linear luminance.
            "r.DefaultFeature.AutoExposure.Method=0\n"
            "r.DefaultFeature.AutoExposure.ExtendDefaultLuminanceRange=0\n"
            "r.Nanite.Streaming.StreamingPoolSize=192\n"
            "r.RenderTargetPoolMin=128\n"
            "r.LumenScene.SurfaceCache.AtlasSize=3072\n"
            "r.Shadow.Virtual.MaxPhysicalPages=6144\n"
            # With no editor viewport, distance-based streaming may leave
            # nearby cabinet faces at their lowest mip across camera cuts.
            "r.Streaming.FullyLoadUsedTextures=1\n"
            # This process only consumes its own immutable native library.
            "AssetRegistry.DisableDirectoryWatcher=1\n"
        )
        # Keep histories per camera. Trim idle Vulkan heaps between bursts
        # and reuse opaque probes for that same view's translucent lighting.
        cfg.write(
            "RHI.TransientAllocator.MinimumHeapSize=32\n"
            "RHI.TransientAllocator.GarbageCollectLatency=4\n"
            "r.Lumen.TranslucencyVolume.ShareRadianceCacheWithOpaque=1\n"
        )
        if hardware:
            cfg.write("r.DistanceFields.SupportEvenIfHardwareRayTracingSupported=0\n")
        elif os.environ.get(GPU_GATE):
            # Leave room for software distance fields when editors share a GPU.
            cfg.write("r.Lumen.ScreenProbeGather.RadianceCache.ProbeResolution=20\n")
    if hardware:
        _enable_lumen_rt(config)


def _enable_lumen_rt(config):
    # This is the disposable per-editor copy. Keep the installed project and
    # the separate path-tracing renderer unchanged.
    text = config.read_text()
    if "r.RayTracing=False" not in text or "r.Lumen.HardwareRayTracing=False" not in text:
        raise RuntimeError("Unexpected RoboCareRenderer configuration for automatic Lumen RT")
    text = text.replace("r.RayTracing=False", "r.RayTracing=True\nr.SkinCache.CompileShaders=True\nr.PathTracing=False")
    config.write_text(text.replace("r.Lumen.HardwareRayTracing=False", "r.Lumen.HardwareRayTracing=True"))


def vulkan_environment(gpu):
    """Give diagnostics and the editor the same driver libraries and ICD selection."""
    env = dict(
        CUDA_VISIBLE_DEVICES=gpu,
        XDG_DATA_DIRS=str(INSTALL / "share") + ":/usr/local/share:/usr/share",
        LD_LIBRARY_PATH=":".join(str(p) for p in sorted(INSTALL.glob("lib*")) if p.is_dir()),
    )
    if Path("/etc/vulkan/icd.d/nvidia_icd.json").exists():
        env["VK_ICD_FILENAMES"] = "/etc/vulkan/icd.d/nvidia_icd.json"
    return env


def _vulkan_adapter(gpu, env):
    # CUDA_VISIBLE_DEVICES does not constrain Vulkan, and the Mesa DRI_PRIME
    # selection layer is optional. UE expects a Vulkan enumeration index.
    try:
        target = (
            subprocess.check_output(
                ["nvidia-smi", "-i", gpu, "--query-gpu=uuid", "--format=csv,noheader"], text=True, timeout=30
            )
            .strip()
            .lower()
            .removeprefix("gpu-")
        )
    except FileNotFoundError:
        # Without an NVIDIA driver, the user-selected index belongs to
        # Vulkan itself. Never reinterpret a CUDA index on an NVIDIA host.
        if Path("/dev/nvidiactl").exists() or "nvidia" in env.get("VK_ICD_FILENAMES", "").lower():
            raise RuntimeError("Cannot identify the NVIDIA adapter without nvidia-smi") from None
        target = None
    probe = Path(__file__).with_name("vulkan_devices.py")
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(probe)], env=env, capture_output=True, text=True, timeout=60
    )
    if result.returncode:
        raise RuntimeError(f"Could not enumerate Vulkan devices for GPU {gpu}: {result.stderr[-500:]}")
    devices = json.loads(result.stdout)
    if target is None:
        if not gpu.isdigit() or int(gpu) >= len(devices):
            raise RuntimeError(f"Vulkan adapter {gpu} is unavailable")
        return int(gpu)
    if not target or devices.count(target) != 1:
        raise RuntimeError(
            f"NVIDIA GPU {gpu} does not match a unique Vulkan adapter. Check the Vulkan driver and device access."
        )
    return devices.index(target)


class Editor:
    def __init__(
        self,
        folder,
        pack=None,
        *,
        buffers=2,
        transient=False,
        build=None,
        library=None,
        path_samples=0,
        gpu=None,
        cancel=None,
    ):
        self._build_cancel = cancel
        if buffers not in (2, 3, 4):
            raise ValueError("Expected two, three or four RGB slots")
        self.capacity = buffers
        self.buffers = buffers
        self.folder = folder
        self.path_samples = path_samples
        editor, project = installation()
        for name in ("user", "tmp", "home", "xdg", "gl", "ddc"):
            (folder / name).mkdir(mode=0o700)
        # Give each process its own writable project. No shared maps or asset transactions.
        local = folder / project.stem
        local.mkdir()
        # The runtime only needs the prebuilt module. Copying Source here
        # triggers a target discovery build in every temporary project.
        for sub in ("Binaries", "Config"):
            shutil.copytree(project.parent / sub, local / sub)
        # An editor import can cross the autosave interval during warmup.
        # Saving thousands of disposable assets blocks subsequent observations.
        prefs = local / "Config" / "DefaultEditorPerProjectUserSettings.ini"
        prefs.write_text("[/Script/UnrealEd.EditorLoadingSavingSettings]\nbAutoSaveEnable=False\n")
        shutil.copyfile(project, local / project.name)
        # Scope the pools to this offscreen renderer. Configure them
        # before the first viewport allocates the default editor pools.
        config = local / "Config" / "DefaultEngine.ini"
        if path_samples:
            if not 2 <= path_samples <= 1024:
                raise ValueError("Use 2 to 1024 offline path tracing samples")
            config.write_text(
                config.read_text().replace(
                    "r.RayTracing=False", "r.RayTracing=True\nr.SkinCache.CompileShaders=True\nr.PathTracing=True"
                )
            )
            (folder / "path-samples").write_text(str(path_samples))
        self.content = local / "Content"
        self.content.mkdir()
        if library:
            from .lumen_bundle import check_native

            check_native(library)
            (self.content / "Online").symlink_to((library / "Online").resolve(strict=True))
        if build:
            # Keep editor source records relative to the project content root.
            (self.content / "Inputs").mkdir()
            for file in build:
                target = self.content / "Inputs" / file.name
                shutil.copyfile(file, target)
                os.utime(target, (1, 1))
        self.assets = None
        if pack is not None:
            identity = hashlib.sha256(b"RoboCareRenderer /Game/Online static meshes v1")
            for path in (editor, project, *sorted((project.parent / "Binaries").rglob("*.so"))):
                st = path.stat()
                identity.update(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode())
            self.assets = pack / ("native-" + identity.hexdigest()[:16])
            if self.assets.exists():
                (self.content / "Online").symlink_to(self.assets / "Online")
                shutil.copyfile(self.assets / "meshes.json", folder / "meshes.json")

        gpu = str(gpu) if gpu is not None else os.getenv("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if not gpu.isdigit():
            raise RuntimeError("Select a numeric GPU for offscreen Vulkan")
        hardware = not path_samples and not build and _request_lumen_rt(gpu)
        configure_shaders(config, hardware=hardware)
        if hardware:
            (folder / "lumen-rt").touch()
        if os.environ.get(GPU_GATE):
            (folder / "shared-gpu").touch()
        if transient:
            (folder / "early-import").touch()
        # The native meshes are shared read-only. Keep optional weave maps
        # beside the existing per-editor frame inputs, outside the UE project.
        fabric = Path(paths.ASSETS) / "resident" / "clothes"
        if not path_samples and not build and fabric.is_dir():
            (folder / "weaves").symlink_to(fabric, target_is_directory=True)
        env = dict(
            # Do not enumerate build SDKs or retain MSBuild workers here.
            UE_SKIP_UBT_SDK_SETUP="1",
            MSBUILDDISABLENODEREUSE="1",
            LANG="C.UTF-8",
            PATH="/usr/bin:/bin",
            ROBOCARE_FRAME_DIR=str(folder),
            SDL_AUDIODRIVER="dummy",
            TMPDIR=str(folder / "tmp"),
            XDG_RUNTIME_DIR=str(folder / "xdg"),
            HOME=str(folder / "home"),
            XDG_CACHE_HOME=str(folder / "home/cache"),
            __GL_SHADER_DISK_CACHE_PATH=str(folder / "gl"),
            **vulkan_environment(gpu),
        )
        self._config = config
        script = Path(__file__).with_name("lumen_editor.py")
        args = [
            editor,
            local / project.name,
            f"-graphicsadapter={_vulkan_adapter(gpu, env)}",
            "-vulkan",
            "-sm6",
            "-RenderOffscreen",
            # Drive temporal effects with the review frame interval. Real
            # delays between requests must not set the exposure time step.
            "-UseFixedTimeStep",
            "-FPS=20",
            "-unattended",
            "-NoSplash",
            "-vmapoolevict",
            "-nosound",
            "-NoP4",
            "-NoMessaging",
            "-DisablePlugins=UdpMessaging,TcpMessaging",
            # UE can still mount UdpMessaging as a dependency. Keep editor
            # discovery and debugger broadcasts out of other sessions.
            "-UDPMESSAGING_TRANSPORT_ENABLE=false",
            "-NoLiveCoding",
            # The Linux RT heartbeat can block in thread-local destructor
            # registration while the main thread loads rendering modules.
            "-norenderthread",
            "-NoCrashDialog",
            "-NoTraceServer",
            "-NoSendAnalytics",
            "-NoAnalytics",
            "-ini:EditorSettings:[/Script/UnrealEd.AnalyticsPrivacySettings]:bSendUsageData=False",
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
            f"-NumCores={cores.render_threads(1)}",
            f"-UserDir={folder}/user",
            f"-abslog={folder}/engine.log",
            f"-ExecutePythonScript={script}",
        ]
        # UE 5.9 registers the two GPU simulation texture settings in
        # CascadeVertexFactories, even for projects without particle effects.
        if (editor.parents[2] / "Plugins/FX/Cascade/Binaries/Linux/libUnrealEditor-CascadeVertexFactories.so").exists():
            args.append("-EnablePlugins=Cascade")
        if not path_samples:
            # UE executes this command after loading the modules. Start
            # the render thread here, before the first camera warms up.
            args.append("-ExecCmds=ToggleRenderingThread")
        self._command = args, env
        self._launch()

    def _launch(self):
        args, env = self._command
        folder, buffers = self.folder, self.buffers
        # Fixed host slots. Each is owned until its reply has been consumed.
        self.slots = threading.BoundedSemaphore(buffers)
        self.readbacks = ThreadPoolExecutor(1, thread_name_prefix="RGB")
        self.channel = self.reader = None
        self.seq = 0
        self._stalled = False
        self.asynchronous = False
        self.timings = dict(frames=0, readback_ms=0.0, encode_ms=0.0, async_frames=0, transfer_ms=0.0)
        self.resources = ExitStack()
        self.resize_workers = None
        try:
            if len(os.sched_getaffinity(0)) >= 6:
                self.resize_workers = self.resources.enter_context(ThreadPoolExecutor(3, thread_name_prefix="Lanczos"))
            ddc, marker = _shader_cache(args[0], self._config, folder, self.resources, self._build_cancel)
            # UnixPlatformMisc replaces '-' with '_' before calling getenv.
            if self._build_cancel is not None and self._build_cancel.is_set():
                raise CancelledError()
            env["UE_LocalDataCachePath"] = str(ddc)
            env.pop("ROBOCARE_SHADER_READY", None)
            self._cold_build = marker is not None
            if marker:
                env["ROBOCARE_SHADER_READY"] = str(marker)
            # A large host may run many editors. Only the first compiler
            # needs half the host, others need a handful of workers.
            cores = len(os.sched_getaffinity(0))
            unused = 50 if marker else max(50, 100 - max(1, 400 // cores))
            args = [
                *args,
                "-ini:Engine:[DevOptions.Shaders]:ShaderCompilerCoreCountThreshold=1,"
                f"[DevOptions.Shaders]:PercentageUnusedShaderCompilingThreads={unused},"
                "[HTTP]:bEnableHttp=False,[HTTP]:bUseNullHttp=True",
            ]
            # Containers often have a small /dev/shm. Reserve the entire mapping
            # before UE sees it so an allocation failure cannot cause SIGBUS.
            for place in ("/dev/shm", folder):
                try:
                    pixels = self.resources.enter_context(tempfile.NamedTemporaryFile(dir=place, delete_on_close=False))
                    os.posix_fallocate(pixels.fileno(), 0, buffers * SLOT_BYTES)
                    break
                except OSError:
                    if place == folder:
                        raise
            self.pixel_path = Path(pixels.name)
            self.pixels = self.resources.enter_context(
                mmap.mmap(pixels.fileno(), buffers * SLOT_BYTES, access=mmap.ACCESS_READ)
            )
            self.listener = self.resources.enter_context(socket.socket(socket.AF_UNIX))
            env["ROBOCARE_PIXELS"] = pixels.name
            env["ROBOCARE_SOCKET"] = "robocare-" + os.urandom(24).hex()
            self.listener.bind("\0" + env["ROBOCARE_SOCKET"])
            self.listener.listen(1)
            with (folder / "console.log").open("wb") as log:
                self.proc = subprocess.Popen(
                    args, cwd=args[0].parents[3], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
        except BaseException:
            self.resources.close()
            raise

    def restart_opening(self):
        """Restart only while the complete opening packet is still available."""
        self.close()
        root = self.folder
        for name in ("stop", "ready.json", "preload.json", "imported.json", "parameters.json"):
            (root / name).unlink(missing_ok=True)
        # The first packet consumes slot 1. Later warmup views carry no
        # deformation, so the original snapshot can be resubmitted intact.
        first = root / "deform1.bin"
        if first.is_file():
            first.replace(root / "deform.bin")
        if self.assets is not None and not (self.content / "Online").is_symlink():
            # Never load a registry from a partially saved editor import.
            (root / "meshes.json").unlink(missing_ok=True)
            online = self.content / "Online"
            if online.exists():
                shutil.rmtree(online)
            if self.assets.exists():
                online.symlink_to(self.assets / "Online")
                shutil.copyfile(self.assets / "meshes.json", root / "meshes.json")
        self._launch()

    def set_buffers(self, count):
        """Diagnostic sweep only. Drain the stream before changing the working set."""
        if count not in (2, 3, 4) or count > self.capacity:
            raise ValueError("Unsupported RGB slot count")
        self.readbacks.submit(lambda: None).result()
        self.buffers = count
        self.slots = threading.BoundedSemaphore(count)

    def _loader_idle(self):
        if getattr(self, "channel", None) is not None:
            return False
        try:
            with (self.folder / "engine.log").open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 2048))
                return b"LogModuleManager: InternalLoadLibrary:" in log.read().rstrip().split(b"\n")[-1]
        except OSError:
            return False

    def _watch_opening(self, done):
        # Catch the Linux module loader hang before the Python script
        # connects. Keep the long deadline for actual shader or asset work.
        # A stalled editor may have a heartbeat while its main thread waits
        # indefinitely. Require two quiet minutes with the same workers, no
        # log progress and under two CPU seconds across the whole tree.
        last = None
        baseline = since = 0.0
        started = time.monotonic()
        report_at = started + 60
        while not done.is_set() and self.proc.poll() is None:
            try:
                logs, workers, cpu = _startup_activity(self.proc.pid, self.folder)
            except OSError:
                # A worker can disappear during sampling. With restricted
                # procfs, the existing connection and read deadlines apply.
                last = None
            else:
                now = time.monotonic()
                if now >= report_at:
                    phase = "first frame" if self.channel is not None else "editor startup"
                    if self.channel is None and self._cold_build:
                        phase = "cold shader cache"
                    print(
                        f"Unreal {phase} after {now - started:.0f}s, {len(workers)} processes, "
                        f"{cpu:.0f}s cumulative CPU time",
                        file=sys.stderr,
                        flush=True,
                    )
                    report_at = now + 60
                if last != (logs, workers) or cpu - baseline >= 2:
                    last, baseline, since = (logs, workers), cpu, now
                elif (now - since >= 120 or now - since >= 30 and self._loader_idle()) and not done.is_set():
                    self._stalled = True
                    self.proc.kill()
                    return
            done.wait(10)

    def capture(self, packet, *, raw=False, pipeline=False, calibration=None):
        if self.seq or self.path_samples:
            return self._submit(packet, raw, pipeline, calibration)
        # Watch connection, initial scene upload and the first readback.
        # A long import making progress retains its full time allowance.
        done = threading.Event()
        watcher = threading.Thread(target=self._watch_opening, args=(done,), name="Lumen startup", daemon=True)
        watcher.start()
        try:
            return self._submit(packet, raw, pipeline, calibration)
        finally:
            done.set()
            watcher.join()

    def _submit(self, packet, raw, pipeline, calibration=None):
        output = tuple(packet["size"])
        if packet.get("supersample") and not self.path_samples:
            packet = dict(packet, size=_render_size(output))
        self.slots.acquire()
        try:
            self.seq += 1
            seq = self.seq
            slot = seq % self.buffers
            root = self.folder
            if self.channel is None:
                self.listener.settimeout(1)
                started = time.monotonic()
                deadline = started + (SHADER_TIMEOUT_S if self._cold_build else WARM_TIMEOUT_S)
                while self.channel is None:
                    try:
                        self.channel = self.resources.enter_context(self.listener.accept()[0])
                    except TimeoutError:
                        if self.path_samples:
                            # A failed Vulkan profile is known before the editor
                            # compiles shaders or opens the control socket.
                            with (root / "console.log").open("rb") as log:
                                startup = log.read(1 << 20)
                            if (
                                b"Vulkan RayTracing disabled because of failed profile check" in startup
                                or b"Ray tracing is disabled. Reason:" in startup
                            ):
                                raise RuntimeError(
                                    "Unreal path tracing unavailable: the engine disabled hardware ray tracing. "
                                    "Check the Vulkan RT profile and driver. No Lumen fallback."
                                ) from None
                        if self.proc.poll() is not None:
                            self._channel_error()
                        now = time.monotonic()
                        if now >= deadline:
                            with (root / "console.log").open("rb") as log:
                                log.seek(max(0, os.fstat(log.fileno()).st_size - 1800))
                                tail = log.read().decode(errors="replace")
                            phase = "cold shader cache" if self._cold_build else "editor startup"
                            status = f"Unreal {phase} after {now - started:.0f}s"
                            raise RuntimeError(
                                f"{status} timed out before connection. Last log output: {tail}"
                            ) from None
                self.reader = self.resources.enter_context(self.channel.makefile("rb"))
                if self.assets is not None:
                    packet["save_assets"] = True
            if packet.get("layers"):
                (root / "deform.bin").replace(root / f"deform{slot}.bin")
            packet.update(seq=seq, slot=slot, asynchronous=self.asynchronous)
            self.channel.settimeout(3600 if seq == 1 or self.path_samples else 30)
            self.channel.sendall(json.dumps(packet, allow_nan=False, separators=(",", ":")).encode() + b"\n")
            future = self.readbacks.submit(self._receive, seq, tuple(packet["size"]), raw, output, calibration)
        except BaseException as exc:
            self.slots.release()
            if isinstance(exc, ConnectionError):
                self._channel_error(exc)
            if (self.folder / "error.json").is_file():
                raise RuntimeError(json.loads((self.folder / "error.json").read_text())["error"]) from None
            raise
        return future if pipeline else future.result()

    def _receive(self, seq, size, raw, output, calibration):
        try:
            return self._read(seq, size, raw, output, calibration)
        finally:
            self.slots.release()

    def _channel_error(self, cause=None):
        # A crash during preloading can close the socket before the first
        # request. Preserve diagnostics before cleanup removes the work area.
        error = self.folder / "error.json"
        if error.is_file():
            raise RuntimeError(json.loads(error.read_text())["error"]) from cause
        with (self.folder / "console.log").open("rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size - 2500))
            reason = "Unreal stalled during startup" if self._stalled else "Unreal closed the frame channel"
            raise EditorDisconnected(reason + ": " + log.read().decode(errors="replace")) from cause

    def _read(self, seq, size, raw, output=None, calibration=None):
        root = self.folder
        try:
            message = self.reader.readline(65536)
        except ConnectionError as exc:
            self._channel_error(exc)
        if not message:
            self._channel_error()
        receipt = json.loads(message)
        if "error" in receipt:
            raise RuntimeError(receipt["error"])
        if seq == 1:
            # Both processes hold the mapping. Drop its name even for a long run.
            self.pixel_path.unlink(missing_ok=True)
        if seq == 1:
            self.hardware_lumen = bool(receipt.get("hardware_lumen", False))
            if hasattr(self, "timings"):
                self.timings["hardware_lumen"] = self.hardware_lumen
        if receipt.get("path_samples", 0) != self.path_samples:
            raise RuntimeError("Unverified Unreal path tracing result")
        if receipt["seq"] != seq:
            raise RuntimeError("Stale Lumen response")
        if (
            seq == 1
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
        start = time.perf_counter()
        offset = seq % self.buffers * SLOT_BYTES
        # _receive owns this slot until it returns. Verify the mapped
        # bytes in place and let Pillow make the single owned RGB copy.
        with memoryview(self.pixels)[offset : offset + 3 * math.prod(size)] as rgb:
            if zlib.crc32(rgb) != int(receipt["crc"], 16):
                raise RuntimeError("Incomplete Lumen readback")
            image = Image.frombytes("RGB", size, rgb)
        if output is not None and size != output:
            image = _downsample(image, output, getattr(self, "resize_workers", None))
        encoding = time.perf_counter()
        if not raw:
            image = encode_frame(image, calibration)
        if seq > 2:
            self.timings["frames"] += 1
            self.timings["readback_ms"] += receipt["readback_ms"]
            self.timings["async_frames"] += int(receipt["async_copy"])
            self.timings["transfer_ms"] += 1000 * (encoding - start)
            self.timings["encode_ms"] += 1000 * (time.perf_counter() - encoding)
        return image

    def close(self):
        try:
            self._shutdown()
        finally:
            self.readbacks.shutdown(wait=True)
            self.resources.close()

    def _shutdown(self):
        (self.folder / "stop").touch()
        if self.channel is not None:
            try:
                self.channel.shutdown(socket.SHUT_WR)  # Wake an idle editor immediately.
            except OSError:
                pass  # Already disconnected.
        cancel = getattr(self, "_build_cancel", None)
        stopping = cancel is not None and cancel.is_set()
        try:
            self.proc.wait(timeout=1 if stopping else 10)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2 if stopping else 5)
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

        from robocare.resident.posed_garments import bind_camera_copy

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
            *((data.flexvert_xpos,) if getattr(model, "nflex", 0) else ()),
        )

    @classmethod
    def snapshot(cls, backend):
        return tuple(a.copy() for a in cls.inputs(backend.model, backend.data))

    def arrays(self, pose, camera=None, size=None, extra=()):
        for dst, src in zip(self.inputs(self.model, self.data), pose, strict=True):
            np.copyto(dst, src)

        # Prime the fit before handoff, even if the first wrist view misses
        # the resident. Subsequent offscreen frames can use the base mesh.
        def visible(points):
            return (
                self.last_skin is None
                or camera is None
                or near_view(points, camera, size)
                or any(near_view(points, other, resolution) for _, resolution, other in extra)
            )

        return self.exporter.frame_arrays(self.data, fit_clothing_if=visible, filter_skin=self.stable_skin)


@dataclass(frozen=True)
class Appearance:
    """A room supplies either a resolved look or a function of the initialized world."""

    look: dict | None = None
    look_fn: object = None
    settings: dict | None = None


class ViewHistory:
    """Compare poses only within the same optical stream, in metres and radians."""

    def __init__(self):
        self.previous = {}
        self.steady = False

    def observe(self, name, optics):
        pos = np.asarray(optics["pos"], dtype=float)
        axes = np.asarray(optics["mat"], dtype=float).reshape(3, 3)
        fovy = float(optics["fovy"])
        previous = self.previous.pop(name, None)
        self.previous[name] = (pos.copy(), axes.copy(), fovy)
        if len(self.previous) > 3:
            del self.previous[next(iter(self.previous))]
        self.steady = False
        if previous is None:
            return 0
        last, basis, angle = previous
        distance = math.dist(pos, last)
        # trace(R_old.T @ R_new) avoids yaw wrap and includes wrist roll.
        cosine = (float(np.sum(axes * basis)) - 1.0) * 0.5
        self.steady = distance <= 0.04 and cosine >= math.cos(math.radians(2.5)) and abs(angle - fovy) <= 1.0
        if distance > 0.65 or cosine < math.cos(math.radians(45)) or abs(angle - fovy) > 18:
            return 2
        if distance > 0.22 or cosine < math.cos(math.radians(16)) or abs(angle - fovy) > 7:
            return 1
        return 0


class LumenImages:
    """Drive a prepared Lumen scene directly from the robot world."""

    def __init__(self, source, *, realtime=False):
        self.set_source(source)
        self.allow_build = True
        self.path_samples = 0
        self.mist_ports = ()
        self.published = paths.LUMEN_ASSETS
        self.library = self.published if self.published and (self.published / "library.json").is_file() else None
        self.export_dir = None
        self.transient = paths.NO_LUMEN_CACHE
        self.pipeline = True
        self.realtime = realtime
        self.gpu_gate = os.environ.get(GPU_GATE)
        self.buffers = 3 if self.gpu_gate else 2
        self.all_views = True
        self.mounted = ()
        self.cache_gib = DEFAULT_LUMEN_CACHE_GIB
        self.stream = self.editor = None
        self.serial = 0
        self.exposures = {}
        self.history = ViewHistory()
        self.previous_camera = None
        self.metrics = dict(rendered=0, late=0, skipped=0, max_ms=0.0, total_ms=0.0, snapshot_ms=0.0)

    def set_source(self, source):
        # Share only the authored appearance inputs with the renderer.
        self.look = getattr(source, "look", None)
        self.look_fn = getattr(source, "look_fn", None)
        self.settings = getattr(source, "settings", None)

    def prewarm(self, backend, cams, *, hint=None):
        from . import RENDER_WORK_DIR

        if hasattr(self, "work"):
            return
        RENDER_WORK_DIR.mkdir(parents=True, exist_ok=True)
        self.leases = ExitStack()
        self.work = tempfile.TemporaryDirectory(prefix="lumen-", dir=RENDER_WORK_DIR)
        self.path = Path(self.work.name)
        if self.library:
            if hint:
                from .lumen_bundle import preload

                preload(self.library, self.path, hint)
            self.editor = Editor(self.path, buffers=self.buffers, library=self.library, path_samples=self.path_samples)

    def bind_opening(self, backend):
        """Resolve the static pack against the opening, even on a later restore."""
        from .lumen_assets import prepare
        from .lumen_scene import Scene

        if getattr(self, "scene", None) is not None:
            return
        if not hasattr(self, "work"):
            self.prewarm(backend, [])
        if self.transient:
            self.editor = Editor(self.path, buffers=self.buffers, transient=True, path_samples=self.path_samples)
        opening = recorded_state(backend) or {}
        self.exp, spec, self.pack = prepare(
            self.path, backend, self, opening, self.leases, allow_build=self.allow_build, transient=self.transient
        )
        self.scene = Scene(self.path, spec, backend.model, screen_images(opening), balance=not self.path_samples)
        self.mist_ports = self.scene.mist_ports

    def start(self, backend):
        self.bind_opening(backend)
        if self.editor is None:
            self.editor = Editor(self.path, self.pack, buffers=self.buffers, path_samples=self.path_samples)

    def _view(self, packet, camera, size, optics, *, mounted, raw, pipeline):
        packet.update(lens(optics, size))
        packet["wrist"] = camera.rsplit("/", 1)[-1] in ("wrist_left_rgb", "wrist_right_rgb")
        # Match rays and pixel footprints across demand, stream and replay.
        # Raw readback only changes encoding. Wrist optics stay native.
        if not packet["wrist"] and not self.path_samples:
            packet["supersample"] = True
        if mounted or raw:
            packet["view"] = camera
        elif self.previous_camera is not None and camera != self.previous_camera:
            packet["cut"] = True
        self.previous_camera = camera
        if not self.path_samples:
            motion = self.history.observe(camera, optics)
            if motion:
                packet["motion"] = motion
            elif self.history.steady:
                packet["steady"] = True
        # UE meters the current HDR image per view before tonemapping.
        # Only controlled diagnostics request a fixed exposure.
        if camera in self.exposures:
            packet["ev"] = self.exposures[camera]
        if "calibration" in optics:
            return self.editor.capture(packet, pipeline=pipeline, raw=raw, calibration=optics["calibration"])
        if pipeline or raw:
            return self.editor.capture(packet, pipeline=pipeline, raw=raw)
        return self.editor.capture(packet)

    def _draw(self, capture, *, raw=False):
        begin = time.monotonic()
        frame = (
            self.poses.arrays(capture.pose, capture.lens, capture.size, capture.extra)
            if capture.pose is not None
            else capture.frame
        )
        pose_ms = (time.monotonic() - begin) * 1000
        state = water_fx.at_time(capture.state, capture.stamp)
        if self.mist_ports:
            state = water_fx.with_mist(state, capture.stamp, frame, self.mist_ports)
        packet = self.scene.packet(frame, state)
        sync = time.monotonic()
        pipeline = (
            self.stream is not None
            and threading.current_thread() is self.stream.worker
            and self.metrics["rendered"] > 0
            and self.pipeline
        )
        # Scene packets are consumed in order. Only the first view changes the
        # world, including its liquids, displays, skin and moving lights.
        # An on-demand wrist can follow the head without a cut. Each primed
        # mount keeps its own view history even on a one-camera request.

        views = capture.views

        def render():
            batch = (
                pipeline
                and not raw
                and capture.pose is not None
                and not self.realtime
                and len(views) > 1
                and len({name for name, _, _ in views}) == len(views)
            )
            results = []
            for i, (name, size, optics) in enumerate(views):
                view = packet if i == 0 else {"objects": {}, "layers": {}}
                if batch and i + 1 < len(views):
                    view["more_views"] = True
                results.append(
                    self._view(view, name, size, optics, mounted=capture.pose is not None, raw=raw, pipeline=pipeline)
                )
            return _bundle(results)

        try:
            jpg = self._shared_draw(render) if self.gpu_gate and self.metrics["rendered"] else render()
        except EditorDisconnected as exc:
            # Only the first synchronous group contains the entire world.
            # Replaying later deltas on a fresh editor would corrupt the view.
            closing = self.stream is not None and self.stream.stopping
            if closing or self.metrics["rendered"] or self.path_samples:
                raise
            print(f"Lumen warmup interrupted. {str(exc).partition(':')[0]}. Restarting once.", flush=True)
            self.metrics["warmup_retries"] = 1
            self.editor.restart_opening()
            self.history = ViewHistory()
            self.previous_camera = None
            jpg = render()
        if not self.metrics["rendered"] and getattr(self, "pack", None) is not None:
            from .lumen_assets import account

            account(self.pack, self.cache_gib)
        elif not self.metrics["rendered"] and self.transient:
            # The first synchronous reply confirms the importer has consumed
            # the last file. Retain only the live editor and display inputs.
            for path in self.path.glob("lumen*.glb"):
                path.unlink()

        def finished(_=None):
            elapsed = round(1000 * (time.monotonic() - begin), 2)
            self.metrics["total_ms"] += elapsed
            self.metrics["max_ms"] = max(self.metrics["max_ms"], elapsed)
            self.metrics["late"] += int(elapsed > 1000 * MAX_AGE)
            # Pose preparation includes resident clothing. It is part of
            # sync_ms, measured once per shared frame, even for a camera rig.
            self.metrics["pose_ms"] = self.metrics.get("pose_ms", 0.0) + pose_ms
            self.metrics["max_pose_ms"] = max(self.metrics.get("max_pose_ms", 0.0), pose_ms)
            self.metrics["sync_ms"] = self.metrics.get("sync_ms", 0.0) + (sync - begin) * 1000
            if hasattr(self.editor, "timings"):
                self.metrics.update(self.editor.timings)
            self.metrics["rendered"] += len(views)
            self.metrics["sets"] = self.metrics.get("sets", 0) + 1

        if isinstance(jpg, Future):
            jpg.add_done_callback(finished)
        elif self.metrics["rendered"]:
            finished()
        else:
            self.metrics["rendered"] = len(views)
        return jpg

    def _snapshot(self, backend, requests):
        start = time.perf_counter()
        self.serial += 1
        pose = self.poses.snapshot(backend)
        views = []
        for cam, size in requests:
            name = cam["mj_camera"]
            optics = self.exp.camera(backend.data, name)
            if "sensor" in cam:
                # The physics owner is still here. Never query the live robot on the readback worker.
                optics = dict(optics, calibration=backend.robot.capture_calibration(cam["sensor"], size))
            views.append((name, tuple(size), optics))
        state = json.loads(json.dumps(screen_images(recorded_state(backend) or {})))
        elapsed = 1000 * (time.perf_counter() - start)
        if self.serial == 1:
            self.metrics["startup_snapshot_ms"] = round(elapsed, 2)
        else:
            self.metrics["snapshot_ms"] += elapsed
        return Capture(backend.t, views[0][0], views[0][1], None, views[0][2], state, pose, tuple(views[1:]))

    def _get(self, backend, cam, size, wait):
        key = (backend.t, cam["mj_camera"], tuple(size))
        return self.stream.get(key, lambda: self._snapshot(backend, [(cam, size)]), wait=wait)

    def prime(self, backend, cam, size):
        self.head = cam, size
        self.start(backend)
        self.start_stream(backend)

    def _shared_draw(self, render):
        # Prepare pose and clothing before taking the GPU. Keep the whole rig
        # together through the last outstanding readback.
        # This lock is independent of startup so a new episode's warmup
        # cannot block another episode's live camera for its entire duration.
        with open(self.gpu_gate + ".draw", "a") as lock:
            start = time.monotonic()
            fcntl.flock(lock, fcntl.LOCK_EX)
            wait_ms = (time.monotonic() - start) * 1000
            self.metrics["gpu_wait_ms"] = self.metrics.get("gpu_wait_ms", 0) + wait_ms
            result = render()
            return result.result() if isinstance(result, Future) else result

    def start_stream(self, backend):
        if self.stream is not None:
            self.stream.drain()
            self.stream.close()
        self.rig = self.mounted if self.all_views and len(self.mounted) == 3 else (self.head,)
        self.extra_keys = tuple((c["mj_camera"], tuple(size)) for c, size in self.rig[1:])
        if getattr(self, "poses", None) is None:
            self.poses = PoseExporter(self.exp)
        # Slots count images. At most two adjacent multi-view snapshots can
        # overlap, even with four transfer slots.
        capacity = self.editor.buffers if len(self.rig) == 1 else 2
        gate = self.gpu_gate
        self.stream = ImageStream(self._draw, capacity)
        if gate and not self.metrics["rendered"]:
            # Preloading can overlap. Only the first three-view draw has to
            # wait for the other editor on this GPU to release its scratch space.
            with open(gate, "a") as lock:
                start = time.monotonic()
                fcntl.flock(lock, fcntl.LOCK_EX)
                self.metrics["warmup_wait_ms"] = round((time.monotonic() - start) * 1000, 2)
                self._push(backend, True)
        else:
            self._push(backend, True)
        if gate and self.editor.hardware_lumen:
            self.editor.asynchronous = True

    def _push(self, backend, wait):
        cam, size = self.rig[0]
        key = (backend.t, cam["mj_camera"], tuple(size), *self.extra_keys)
        return self.stream.get(key, lambda: self._snapshot(backend, self.rig), wait=wait)

    def submit(self, backend, *, endpoint=False):
        if not self.realtime or self.stream is None or not hasattr(self, "head"):
            return
        if self.stream.error:
            self.stream._check()
        if endpoint or self.stream.can_submit.is_set():
            self._push(backend, False)

    @staticmethod
    def _same_scene(backend, previous):
        return (
            np.max(np.abs(backend.data.xpos - previous.pose[0]), initial=0) < 0.002
            and np.max(np.abs(backend.data.xmat - previous.pose[1]), initial=0) < 0.002
            and np.array_equal(backend.model.geom_rgba, previous.pose[6])
            and json.loads(json.dumps(screen_images(recorded_state(backend) or {}))) == previous.state
        )

    def _reuse(self, backend, cam, size):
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
                    and self._same_scene(backend, previous)
                ):
                    self.observed_at = previous.stamp
                    return jpg
        return None

    def _indices(self, requests):
        rig = getattr(self, "rig", ())
        if len(rig) < 2:
            return None
        keys = [(cam["mj_camera"], tuple(size)) for cam, size in rig]
        wanted = [(cam.get("mj_camera"), tuple(size)) for cam, size in requests]
        if any(key not in keys for key in wanted):
            return None
        return [keys.index(key) for key in wanted]

    def _cached_set(self, backend, indices):
        prior, images = self.stream.latest()
        if prior is None or not prior.extra:
            return None
        age = backend.t - prior.stamp
        if not 0 <= age <= MAX_AGE:
            return None
        if age:
            for idx in indices:
                name, _, optics = prior.views[idx]
                now = self.exp.camera(backend.data, name)
                if (
                    np.max(np.abs(np.subtract(now["mat"], optics["mat"]))) >= 0.002
                    or np.linalg.norm(np.subtract(now["pos"], optics["pos"])) >= 0.002
                ):
                    return None
            if not self._same_scene(backend, prior):
                return None
        self.observed_at = prior.stamp
        return images

    def render(self, backend, cam, size):
        if self.stream is None:
            self.prime(backend, cam, size)
        if not self.realtime:
            self.observed_at = backend.t
            return self._get(backend, cam, size, True)
        indices = self._indices([(cam, size)])
        if indices is not None:
            images = self._cached_set(backend, indices)
            if images is None:
                self.observed_at = backend.t
                images = self._push(backend, True)
            return images[indices[0]]
        return self._reuse(backend, cam, size) or self._get(backend, cam, size, True)

    def freeze(self, backend, requests):
        """Freeze one world for all views before returning control to the physics owner."""
        if self.stream is None:
            self.prime(backend, *requests[0])
        indices = self._indices(requests) if self.realtime else None
        if not self.realtime or indices is not None:
            # The on-demand worker has no background producer. Pin exactly the
            # requested optics and one world before physics resumes, then let
            # the observation worker wait for the complete result.
            images = self._cached_set(backend, indices) if self.realtime else None
            if images is not None:
                return self.observed_at, lambda i: images[indices[i]]
            capture = self._snapshot(backend, self.rig if self.realtime else requests)
            self.observed_at = capture.stamp

            def view(index):
                nonlocal images
                if images is None:
                    images = self.stream.get(capture.key, lambda: capture, wait=True)
                if not capture.extra:
                    return images
                return images[indices[index] if self.realtime else index]

            return capture.stamp, view
        if len(requests) == 1:
            cached = self._reuse(backend, *requests[0])
            if cached:
                return self.observed_at, lambda _: cached
        capture = self._snapshot(backend, requests)
        frames = [
            Capture(capture.stamp, name, size, None, optics, capture.state, capture.pose)
            for name, size, optics in capture.views
        ]
        self.observed_at = capture.stamp

        def render(index):
            item = frames[index]
            return self.stream.get(item.key, lambda: item, wait=True)

        return capture.stamp, render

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
