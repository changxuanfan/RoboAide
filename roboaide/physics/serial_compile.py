"""Serial MuJoCo compiles for single-threaded processes.

MuJoCo's compiler processes meshes in a thread pool of its own (compiler usethread, default true): up to one thread per mesh, for
example about 48 for a room on a 96-core host, and OMP_NUM_THREADS / MKL_NUM_THREADS / OPENBLAS_NUM_THREADS do not limit it. A -j 48 run of
single-thread workers therefore ran ~88 runnable threads on the 48 cores the job was given while the rooms built (oversubscribed), and
every small per-asset compile (materials.body_inertials, measure_asset) spawned up to one thread per collision piece.

install() makes every compile of this process serial when the process is meant to run on one thread: OMP_NUM_THREADS=1 (the
standard thread count; a scheduler running one-thread jobs sets it). install(force=True) / uninstall() switch it explicitly (tests). MjSpec.compile sets spec.compiler.usethread = False first; MjModel.from_xml_string
gets <compiler usethread="false"/> right after its <mujoco> tag (MJCF allows several compiler elements; the other settings stay);
MjModel.from_xml_path (e.g. the TIAGo reference compile) goes through MjSpec.from_file + the serial compile.
The compiled model is bit-identical (tests/unit/physics/test_serial_compile.py). Installed by roboaide.physics on import; idempotent.
"""
import os
import re

_OPEN = re.compile(r"<mujoco\b[^>]*?>")
_TAG = '<compiler usethread="false"/>'


def wanted(env=None):
    n = (os.environ if env is None else env).get("OMP_NUM_THREADS")
    return n is not None and n.strip() == "1"


def serial_xml(xml):
    m = _OPEN.search(xml)
    if m is None or m.group(0).endswith("/>"):
        return xml
    return xml[:m.end()] + _TAG + xml[m.end():]


def install(force=False):
    """Returns True when installed (now or before)."""
    import mujoco
    if getattr(mujoco.MjSpec.compile, "_serial", False):
        return True
    if not (force or wanted()):
        return False
    spec_compile, from_xml_string, from_xml_path = mujoco.MjSpec.compile, mujoco.MjModel.from_xml_string, mujoco.MjModel.from_xml_path

    def compile(self, *a, **k):
        self.compiler.usethread = False
        return spec_compile(self, *a, **k)

    def from_string(xml, *a, **k):
        return from_xml_string(serial_xml(xml), *a, **k)
    def from_path(path, *a, **k):
        if a or k:                                             # an assets dict: left to MuJoCo as is
            return from_xml_path(path, *a, **k)
        return mujoco.MjSpec.from_file(path).compile()
    compile._serial = from_string._serial = from_path._serial = True
    compile._orig, from_string._orig, from_path._orig = spec_compile, from_xml_string, from_xml_path
    mujoco.MjSpec.compile = compile
    mujoco.MjModel.from_xml_string = staticmethod(from_string)
    mujoco.MjModel.from_xml_path = staticmethod(from_path)
    return True


def uninstall():
    import mujoco
    if getattr(mujoco.MjSpec.compile, "_serial", False):
        mujoco.MjSpec.compile = mujoco.MjSpec.compile._orig
        mujoco.MjModel.from_xml_string = staticmethod(mujoco.MjModel.from_xml_string._orig)
        mujoco.MjModel.from_xml_path = staticmethod(mujoco.MjModel.from_xml_path._orig)
