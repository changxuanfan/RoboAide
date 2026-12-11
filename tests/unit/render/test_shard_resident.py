"""A scene with a resident builds from shard libraries.

Regression: a shard build process (blender_worker.py SCENE --shard JOB) makes no skins (build_skins runs in the render process only),
but it still called resident_detail.bl_setup on the scene's skin list, which then held None: AttributeError 'NoneType' .name, the
shard failed and the render process stopped. Every scene with a resident skin failed on an empty cache (for example S04 day and
night); scenes without people never reached that line.
The check: S04 occupied (the published bathroom with S01's resident in his braked wheelchair), rendered by one render process
from an EMPTY shard cache (every shard built here, CPU device, 160x90, one sample), must start, render and report its shards.
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_shard_resident.py   (a few minutes: S04's shards are built from nothing)"""
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check


def main():
    c = Check("shard_resident")
    from benchmark.s04 import room as R
    from roboaide.render import presets
    from roboaide.render.agent_view import AgentView
    model, data, resident, scene, driver = R.compile_occupied()
    c.ok("S04 occupied has resident skins", int(model.nskin) > 0, f"nskin {int(model.nskin)}")
    look = dict(scene["look"])
    work = os.path.join(tempfile.gettempdir(), "roboaide-tests", "render")
    os.makedirs(work, exist_ok=True)
    cache = tempfile.mkdtemp(prefix="shard_resident_", dir=work)
    cores = max(1, len(os.sched_getaffinity(0)))          # the cores this process may use
    look["machine"] = dict(look.get("machine") or {}, cache_dir=cache, cache_keys="content", device="cpu",
                           cache_gb=50.0, shard_procs=cores, threads=cores)
    look.setdefault("thin_glass", True)
    c0 = [float(v) for v in model.stat.center]                      # a view of the room from above its centre
    view = dict(pos=[c0[0] + 1.0, c0[1] + 1.0, 2.0], look_at=[c0[0], c0[1], 0.6], fovy=70.0, name="c")
    av = None
    try:
        av = AgentView(model, look, settings=dict(presets.AGENT_LOWRES), env={"CUDA_VISIBLE_DEVICES": ""})
        cold = av.br.startup_stat.get("shards") or {}
        jpg = av.render_many(data, [view], size=(160, 90), settings=dict(samples=1))[0]
        c.ok("start-up from an empty shard cache with a resident in the scene", cold.get("built", 0) > 0 and cold.get("shards", 0) > 0,
             f"shards {cold.get('shards')}, built {cold.get('built')}, dynamic {cold.get('dynamic')}")
        c.ok("a frame renders", bool(jpg) and len(jpg) > 500, f"{len(jpg or b'')} bytes")
    except Exception as e:
        why = ""                                     # the failing shard build's own error (its log is kept with the cache)
        logs = os.path.join(cache, "shards", "logs")
        for f in sorted(os.listdir(logs)) if os.path.isdir(logs) else []:
            lines = [ln.strip() for ln in open(os.path.join(logs, f), errors="replace") if ln.strip()]
            if any(ln.startswith("Traceback") for ln in lines):
                why = f" | shard log {f}: {lines[-1][:300]}"
                break
        c.ok("start-up from an empty shard cache with a resident in the scene", False, f"{type(e).__name__}{why}")
        cache = None                                 # kept for inspection
    finally:
        if av is not None:
            av.close()
        if cache:
            shutil.rmtree(cache, ignore_errors=True)
    c.done()


if __name__ == "__main__":
    main()
