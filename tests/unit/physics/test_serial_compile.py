"""roboaide/physics/serial_compile.py: single-threaded processes compile MuJoCo models serially, bit-identically.

1. wanted(): on for OMP_NUM_THREADS=1 (the standard thread count of a single-core job), off otherwise.
2. serial_xml(): the compiler tag goes right after the <mujoco ...> tag; other compiler settings (angle="radian") still apply.
3. One asset (fill_plunger, 16 collision pieces) through MjModel.from_xml_string, MjSpec.compile and MjModel.from_xml_path (the
   XML written to a temporary file), installed vs not: peak
   threads added to the process during the compile (sampled every 1 ms) and every MjModel array byte for byte.
4. With --room R: R built in two subprocesses (both OMP_NUM_THREADS=1), uninstall() vs install(force=True): every MjModel array byte for
   byte, and the threads each build added to its process.

    PYTHONPATH=. .venv/bin/python tests/unit/physics/test_serial_compile.py [--room s04]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from tests.helpers import ROOT, Check


class Peak:
    def __init__(self):
        self.n, self._stop = 0, threading.Event()

    def __enter__(self):
        self.base = len(os.listdir("/proc/self/task"))
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.n = max(self.n, len(os.listdir("/proc/self/task")))
            time.sleep(0.001)

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.n -= self.base + 1              # threads added during the block (the sampler itself not counted)


def peak(compile_, mode, tries=5):
    """(threads added during the compile, model). A threaded compile is repeated (up to tries times) until the 1 ms sampler sees
    its pool: on a loaded machine the pool's threads can come and go between two samples."""
    best = -1
    for _ in range(tries if mode == "threaded" else 1):
        with Peak() as p:
            m = compile_()
        best = max(best, p.n)
        if best > 4:
            break
    return best, m


def arrays(m):
    import numpy as np
    return {k: np.ascontiguousarray(getattr(m, k)) for k in dir(m) if not k.startswith("_") and isinstance(getattr(m, k, None), np.ndarray)}


def same(a, b):
    return sorted(k for k in set(a) | set(b) if k not in a or k not in b or a[k].dtype != b[k].dtype or a[k].shape != b[k].shape
                  or a[k].tobytes() != b[k].tobytes())


def unit(C):
    import mujoco

    from roboaide.physics import serial_compile
    from roboaide.physics.asset import Asset
    C.ok("wanted: OMP_NUM_THREADS=1", serial_compile.wanted({"OMP_NUM_THREADS": "1"}))
    C.ok("not wanted: OMP_NUM_THREADS=8 / unset", not serial_compile.wanted({"OMP_NUM_THREADS": "8"}) and not serial_compile.wanted({}))
    x = serial_compile.serial_xml('<mujoco model="a"><compiler angle="radian"/><worldbody><body euler="0 0 1.5"><geom size=".1"/></body></worldbody></mujoco>')
    C.ok("serial_xml: tag right after <mujoco ...>", x.startswith('<mujoco model="a"><compiler usethread="false"/><compiler angle="radian"/>'), x[:70])

    a = Asset("fill_plunger")
    xml = f'<mujoco><asset>{a.asset_xml}</asset><worldbody>{a.body_xml(fixed=False)}</worldbody></mujoco>'
    path = os.path.join(tempfile.mkdtemp(prefix="roboaide_serialcompile_xml_"), "asset.xml")
    with open(path, "w") as f:
        f.write(xml)
    serial_compile.uninstall()
    res = {}
    for mode in ("threaded", "serial"):
        if mode == "serial":
            serial_compile.install(force=True)
        n1, m1 = peak(lambda: mujoco.MjModel.from_xml_string(xml), mode)
        n2, m2 = peak(lambda: mujoco.MjSpec.from_string(xml).compile(), mode)
        n3, m3 = peak(lambda: mujoco.MjModel.from_xml_path(path), mode)
        res[mode] = (n1, n2, arrays(m1), arrays(m2), n3, arrays(m3))
    serial_compile.uninstall()
    t, s = res["threaded"], res["serial"]
    C.ok("asset: the compiler's own pool when threaded (from_xml_string, MjSpec.compile, from_xml_path)", t[0] > 4 and t[1] > 4 and t[4] > 4,
         (t[0], t[1], t[4]))
    C.ok("asset: serial compiles add no thread", s[0] <= 0 and s[1] <= 0 and s[4] <= 0, (s[0], s[1], s[4]))
    C.ok("asset: from_xml_string arrays bit-identical", not same(t[2], s[2]), same(t[2], s[2])[:8])
    C.ok("asset: MjSpec.compile arrays bit-identical", not same(t[3], s[3]), same(t[3], s[3])[:8])
    C.ok("asset: from_xml_path arrays bit-identical", not same(t[5], s[5]), same(t[5], s[5])[:8])
    serial_compile.install()


def build_one(room, dump, flag):
    import numpy as np

    from roboaide.physics import serial_compile
    serial_compile.uninstall() if flag == "0" else serial_compile.install(force=True)
    with Peak() as p:
        from tests.stress import common
        B = common.build(room)
    np.savez(dump, **arrays(B.model))
    import mujoco
    with open(dump + ".json", "w") as f:
        json.dump(dict(peak=p.n, serial=bool(getattr(mujoco.MjSpec.compile, "_serial", False))), f)


def room(C, name):
    import numpy as np
    work = tempfile.mkdtemp(prefix="roboaide_serialcompile_")
    res = {}
    for flag in ("0", "1"):
        dump = os.path.join(work, f"m{flag}.npz")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        r = subprocess.run([sys.executable, __file__, "--build-one", name, dump, flag], cwd=ROOT, env=env, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        if not C.ok(f"{name}: build with serial compile {'off' if flag == '0' else 'on'}", r.returncode == 0, r.stdout[-300:]):
            return
        z = np.load(dump)
        res[flag] = ({k: z[k] for k in z.files}, json.load(open(dump + ".json")))
    (a, ja), (b, jb) = res["0"], res["1"]
    C.ok(f"{name}: switch off / on as asked", not ja["serial"] and jb["serial"])
    C.ok(f"{name}: threads the build added beyond its imports, threaded vs serial", jb["peak"] < ja["peak"], (ja["peak"], jb["peak"]))
    d = same(a, b)
    C.ok(f"{name}: every MjModel array bit-identical ({len(a)} arrays)", not d, d[:10])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--build-one":
        build_one(sys.argv[2], sys.argv[3], sys.argv[4])
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("--room", default=None)
    a = ap.parse_args()
    C = Check("serial MuJoCo compiles in single-threaded processes")
    unit(C)
    if a.room:
        room(C, a.room)
    C.done()
