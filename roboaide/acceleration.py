"""Select one MuJoCo installation per process, before constructing any model."""
import hashlib
import sys
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from importlib import metadata
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / ".rm"
ENGINES = ("rm", "official")
_lock = threading.RLock()
_runtime = None
_native = None
_override = ContextVar("roboaide_dispatch_override", default=None)


def current():
    override = _override.get()
    if override is None:
        return _native
    return _extension() if override else None


def _extension():
    try:
        from .physics import _accelerated
    except ImportError as exc:
        raise RuntimeError("RM requires the compiled device scheduler. Run accelerators/install.py.") from exc
    return _accelerated


@contextmanager
def fast_devices(enabled=True):
    """Scoped controls for diagnostics outside normal Benchmark execution."""
    token = _override.set(enabled)
    try:
        yield
    finally:
        _override.reset(token)


def _installed():
    try:
        return metadata.version("mujoco-core")
    except metadata.PackageNotFoundError:
        return ""


def _fingerprint(root):
    """Hash the loaded package's native engine, Python bindings and plugins."""
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.so*")):
        if path.is_file():
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            with path.open("rb") as stream:
                h.update(hashlib.file_digest(stream, "sha256").digest())
    return h.hexdigest()


def configure(engine=None):
    """Use RM by default, or explicitly select the official core. Never substitute a requested or recorded engine."""
    global _runtime, _native
    with _lock:
        if engine is not None and engine not in ENGINES:
            raise ValueError(f"Unknown engine {engine!r}")
        if _runtime is None:
            installed = _installed()
            if engine is None:
                engine = "rm"
            if engine == "rm" and "+roboaide.rm" not in installed:
                if "mujoco" in sys.modules:
                    raise RuntimeError("MuJoCo is already loaded. Start a fresh process to select RM.")
                if not (LOCAL / "mujoco/__init__.py").is_file():
                    raise RuntimeError("RM is missing. Run accelerators/install.py or use --engine official.")
                sys.path.insert(0, str(LOCAL))
            import mujoco
            root = Path(mujoco.__file__).resolve().parent
            # Check the distribution next to the actual module, even with multiple wheels on sys.path.
            versions = [d.version for d in metadata.distributions(path=[str(root.parent)], name="mujoco-core")]
            core = versions[0] if len(versions) == 1 else ""
            if (len(versions) > 1 or (engine == "rm" and core != "4.1.0+roboaide.rm")
                    or (engine == "official" and "+roboaide." in core)):
                raise RuntimeError(f"Expected {engine}, found {versions}. Select the matching installation in a fresh process.")
            _native = _extension() if engine == "rm" else None
            dispatch_hash = None
            if _native is not None:
                with open(_native.__file__, "rb") as stream:
                    dispatch_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            _runtime = dict(engine=engine, core=core or mujoco.__version__, native_sha256=_fingerprint(root),
                            dispatch_sha256=dispatch_hash)
        if engine is not None and engine != _runtime["engine"]:
            raise RuntimeError("Cannot switch physics engines in a running process. Start a new process.")
        native = current()
        if native is not _native:
            raise RuntimeError("Device dispatch must match the selected engine")
        return dict(_runtime, dispatch="native" if native is not None else "python")


def verify(manifest):
    """Recordings select an engine by name only. Paths are local installation decisions."""
    if "runtime" not in manifest:
        return
    expected = manifest["runtime"]
    if not isinstance(expected, dict) or expected.get("engine") not in ENGINES:
        raise RuntimeError("Invalid recorded runtime")
    if configure(expected["engine"]) != expected:
        raise RuntimeError("Recorded engine, bindings, plugins or device dispatch differ")
