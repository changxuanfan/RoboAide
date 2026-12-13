"""roboaide/physics/model_cache.py on a toy model (no room is built; seconds): what the home load cache relies on.

    .venv/bin/python tests/scenes/home/test_model_cache.py

A graph of closures, views and tensors bound to one model/data pair is pickled, loaded onto a second, identical pair, and must act on
the second pair exactly as the original acts on the first (readers read it, writers write it, shared memory stays shared); the graph
digest must agree between the two and change when a value changes; the input fingerprint must notice edited, re-timed and added files."""
import functools
import os
import shutil
import sys
import tempfile
import weakref

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import mujoco
import numpy as np

from roboaide.physics import model_cache
from tests.helpers import Check

XML = '<mujoco><worldbody><body name="b"><freejoint/><geom size=".1"/></body></worldbody></mujoco>'


def pair():
    m = mujoco.MjModel.from_xml_string(XML)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return m, d


def make(m, d):
    """Objects of the kinds the home build holds: closures over views of the data, writers into the model, bound builtins, a recursive
    local function, a module, a scratch MjData, an ordinary array and its view, tensors sharing storage, weak and id-keyed caches."""
    import torch
    tup = (d.xpos[1], d.xmat[1].reshape(3, 3))
    arr = m.body_mass
    base = np.arange(10.0)
    t = torch.arange(12.0).reshape(4, 3)

    def rec(n):
        return 0 if n == 0 else rec(n - 1) + 1
    scratch = mujoco.MjData(m)
    scratch.qpos[2] = 3.0
    return dict(read=lambda: tup, write=lambda x: arr.__setitem__(1, x), item=functools.partial(d.qpos.item, 2), base=base, view=base[2:5],
                rec=rec, mod=np, scratch=scratch, grav=m.opt.gravity, t=t, trow=t[1], tview=t.numpy()[1:3],
                weak=weakref.WeakKeyDictionary({m: {"parked": 1}}))


def main():
    C = Check("model_cache: pickling bound to a model/data pair, graph digest, input fingerprints")
    m, d = pair()
    import importlib  # the closures must belong to an importable module, not __main__
    obj = importlib.import_module("tests.scenes.home.test_model_cache").make(m, d)
    blob, rep = model_cache.dumps(obj, m, d)
    C.ok("pickled: closures, views, scratch data, tensors", rep["functions"] >= 3 and rep["mj_views"] >= 3 and rep["scratch_data"] == 1, rep)
    m2, d2 = pair()
    o = model_cache.loads(blob, m2, d2)
    C.ok("graph digest equal after loading", model_cache.graph_digest(obj, m, d) == model_cache.graph_digest(o, m2, d2))
    d2.qpos[2] = 7.0
    mujoco.mj_forward(m2, d2)
    C.ok("a reader reads the new data", float(o["read"]()[0][2]) == 7.0 and float(obj["read"]()[0][2]) == 0.0)
    C.ok("a bound builtin reads the new data", o["item"]() == 7.0)
    o["write"](3.5)
    C.ok("a writer writes the new model", m2.body_mass[1] == 3.5 and m.body_mass[1] != 3.5)
    o["base"][3] = 99
    C.ok("a view of an array stays a view", o["view"][1] == 99)
    o["t"][1, 0] = -5
    C.ok("tensors and their numpy views share storage", float(o["trow"][0]) == -5 and o["tview"][0, 0] == -5)
    C.ok("a recursive local function works", o["rec"](5) == 5)
    C.ok("a module comes back as the module", o["mod"] is np)
    C.ok("a scratch MjData belongs to the new model, its arrays as they were", o["scratch"].model is m2 and o["scratch"].qpos[2] == 3.0)
    m2.opt.gravity[2] = -1
    C.ok("a view of an option struct is a view", o["grav"][2] == -1)
    C.ok("a weak dict keyed by the model is keyed by the new model", o["weak"].get(m2) == {"parked": 1})
    ids = model_cache.wrap_id_keyed({"cache": {id(m): "model", id(d): "data", 5: "x"}}, m, d)
    oi = model_cache.loads(model_cache.dumps(ids, m, d)[0], m2, d2)
    C.ok("a dict keyed by id(model) / id(data) is re-keyed", oi["cache"].get(id(m2)) == "model" and oi["cache"].get(id(d2)) == "data")
    C.ok("the digest changes with a value", model_cache.graph_digest(obj, m, d) != model_cache.graph_digest(o, m2, d2))
    C.raises("an unpicklable object is refused (strict)", lambda: model_cache.dumps(dict(f=open(__file__)), m, d), model_cache.StrictError)
    # input fingerprints
    tmp = tempfile.mkdtemp(prefix="statecache_")
    try:
        p = os.path.join(tmp, "a.json")
        open(p, "w").write("{}")
        sc = {}
        C.ok("a file changed just now is not trusted by its stat key (racy)", model_cache.file_digest(p, sc) and p not in sc)
        import time
        time.sleep(model_cache.RACY_S + 0.1)
        d0 = model_cache.file_digest(p, sc)
        C.ok("a file's digest is reused while its stat key holds", model_cache.file_digest(p, sc) == d0 and p in sc)
        st = os.stat(p)
        open(p, "w").write("[]")
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
        C.ok("an edit that keeps size and mtime is still seen (ctime)", model_cache.file_digest(p, sc) != d0)
        l0 = model_cache.listing_digest(tmp)
        open(os.path.join(tmp, "b.json"), "w").close()
        C.ok("a file added to a folder changes its listing", model_cache.listing_digest(tmp) != l0)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    C.done()


if __name__ == "__main__":
    main()
