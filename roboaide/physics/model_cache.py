"""A built scene stored on disk and loaded back exactly: the compiled model (.mjb), the MjData, and the Python objects built around them
(behaviour Worlds, people, their closures), plus the fingerprint of every input that made them. Used by benchmark/home/cache.py.

Python objects that refer to the model and data are pickled with GraphPickler:
  - the model and data themselves are stored as references: they are written once (.mjb and the data arrays) and the loaded ones take
    their place; a dict keyed by id(model) / id(data) (wrap_id_keyed) is keyed by the loaded ones' ids;
  - numpy arrays that are views into the model's or the data's memory (d.xpos[b], m.dof_damping, partial(d.qpos.item, i)) are stored
    as "field, byte offset, shape, strides" and come back as views into the loaded model / data (the closures keep reading live state);
    views of an ordinary array stay views of that array; arrays that own their memory come back owning it; torch tensors are stored
    per shared storage (tensors and numpy views of them keep sharing it);
  - local functions and lambdas (World readers and writers, a person's helpers) are stored as their module, the location of their code
    in that module's live code (qualified name, first line, ordinal), defaults and closure cells; modules by name; MuJoCo enums by
    value; weak dicts and references; other MjData objects of the same model (a World's scratch data) as a fresh MjData of the loaded
    model with the arrays that differ from a fresh one written back.
Anything else that cannot be stored this way raises (strict): the caller then keeps the cold build and stores nothing.

graph_digest() is a digest of such a graph that two processes can compare (values exactly, sharing as back references, views by what
they view, functions by code location and closure contents): equal for a cold build and the same build loaded.

Inputs: a Tracer records every file Python opens for reading and every directory it lists while a build runs; MuJoCo's own reads
(mesh, texture, skin files named in the model XML) are taken from the XML passed to MjSpec.from_string / from_file. Each file is
fingerprinted by content (sha256), with a stat shortcut (size, mtime_ns, ctime_ns, inode unchanged -> the stored digest; not for a
file changed within RACY_S of being read)."""
import hashlib
import importlib
import io
import json
import marshal
import os
import pathlib
import pickle
import re
import sys
import threading
import types
import weakref

import mujoco
import numpy as np

PROTOCOL = 5
MODEL_STRUCTS = ("opt", "stat", "vis")


# ------------------------------------------------------------------------------------------------------------------ memory maps
def _arrays(obj, structs=()):
    """(name, array) of every non-empty numpy field of an MjModel / MjData, nested option/statistic structs included ("opt.gravity")."""
    out = []
    for name in dir(obj):
        if name.startswith("_"):
            continue
        try:
            v = getattr(obj, name)
        except Exception:
            continue
        if isinstance(v, np.ndarray):
            out.append((name, v))
    for s in structs:
        sub = getattr(obj, s)
        for name in dir(sub):
            if name.startswith("_"):
                continue
            try:
                v = getattr(sub, name)
            except Exception:
                continue
            if isinstance(v, np.ndarray):
                out.append((f"{s}.{name}", v))
    return out


def _field(obj, name):
    for part in name.split("."):
        obj = getattr(obj, part)
    return obj


def _root(a):
    """The array at the end of a view chain (through numpy bases and memoryviews of arrays)."""
    b = a
    while True:
        nb = b.base
        if isinstance(nb, memoryview) and isinstance(nb.obj, np.ndarray):
            nb = nb.obj
        if not isinstance(nb, np.ndarray):
            return b
        b = nb


def _owns(b):
    """True for an array that owns its memory: no base, or plain bytes (an array loaded from a pickle)."""
    base = b.base.obj if isinstance(b.base, memoryview) else b.base
    return base is None or isinstance(base, (bytes, bytearray))


def mod_of(t):
    return (getattr(t, "__module__", "") or "").split(".")[0]


def _ptr(a):
    return a.__array_interface__["data"][0]


class _MemMap:
    """Address ranges of the model's and the data's arrays, to recognise a view into them."""
    def __init__(self, owners):
        self.ranges = []
        for tag, obj, structs in owners:
            for name, a in _arrays(obj, structs):
                if a.nbytes:
                    self.ranges.append((_ptr(a), _ptr(a) + a.nbytes, tag, name))
        self.ranges.sort()
        self.starts = [r[0] for r in self.ranges]

    def find(self, ptr, nbytes):
        import bisect
        i = bisect.bisect_right(self.starts, ptr) - 1
        if i < 0:
            return None
        lo, hi, tag, name = self.ranges[i]
        if lo <= ptr and ptr + max(nbytes, 0) <= hi:
            return tag, name, ptr - lo
        return None


# ------------------------------------------------------------------------------------------------------------------ rebuild helpers
_EMPTY = "__statecache_empty_cell__"


_CODES = {}


def _module_codes(module):
    """{(qualname, first line, ordinal): code object} of every function body reachable in a module's live code (its functions, the
    methods of its classes, their nested functions and lambdas), in a fixed order."""
    if module in _CODES:
        return _CODES[module]
    mod = importlib.import_module(module)
    out, seen, count = {}, set(), {}

    def code(c):
        if id(c) in seen:
            return
        seen.add(id(c))
        k = (c.co_qualname, c.co_firstlineno)
        n = count.get(k, 0)
        count[k] = n + 1
        out[k + (n,)] = c
        for x in c.co_consts:
            if isinstance(x, types.CodeType):
                code(x)

    def obj(o, depth=0):
        if isinstance(o, (staticmethod, classmethod)):
            o = o.__func__
        if isinstance(o, property):
            for f in (o.fget, o.fset, o.fdel):
                if f is not None:
                    obj(f, depth)
            return
        if isinstance(o, types.FunctionType) and o.__module__ == module:
            code(o.__code__)
        elif isinstance(o, type) and o.__module__ == module and depth < 4 and id(o) not in seen:
            seen.add(id(o))
            for v in list(vars(o).values()):
                obj(v, depth + 1)
    for v in list(vars(mod).values()):
        obj(v)
    _CODES[module] = out
    return out


def _code_ref(c, module):
    """A name for a code object of `module` (qualname, line, ordinal), or None when the module's live code does not hold it."""
    for k, v in _module_codes(module).items():
        if v is c:
            return k
    return None


def _mk_function(code, module, name, ncells):
    mod = importlib.import_module(module)
    closure = tuple(types.CellType() for _ in range(ncells)) or None
    if isinstance(code, tuple):
        c = _module_codes(module).get(code)
        if c is None:
            raise LookupError(f"{module}: no code {code} (the code changed since it was stored)")
    else:
        c = marshal.loads(code)
    return types.FunctionType(c, mod.__dict__, name, None, closure)


def _set_function(f, state):
    defaults, kwdefaults, cells, fdict, qualname = state
    f.__defaults__ = defaults
    f.__kwdefaults__ = kwdefaults
    for c, v in zip(f.__closure__ or (), cells):
        if not (isinstance(v, str) and v == _EMPTY):
            c.cell_contents = v
    if fdict:
        f.__dict__.update(fdict)
    f.__qualname__ = qualname


def _owned_array(raw, dtype, shape, order, writeable):
    out = np.empty(shape, dtype=dtype, order=order)
    if out.size:
        out.reshape(-1, order="A")[...] = np.frombuffer(raw, dtype=dtype)
    out.flags.writeable = writeable
    return out


def _view_of(base, offset, shape, strides, dtype):
    return np.ndarray(shape, dtype=dtype, buffer=base, offset=offset, strides=strides)


_LOAD = threading.local()


class _TStorage:
    """One torch storage, written once however many tensors and numpy arrays share it."""
    __slots__ = ("st",)

    def __init__(self, st):
        self.st = st

    def __reduce__(self):
        import torch
        raw = torch.empty(0, dtype=torch.uint8).set_(self.st).numpy()
        return _load_storage, (raw.tobytes(),)


def _load_storage(raw):
    import torch
    return torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).untyped_storage()


def _torch_dtype(name):
    import torch
    return getattr(torch, name.split(".", 1)[1])


def _rebuild_tensor(st, offset, size, stride, dtype, requires_grad, param):
    import torch
    t = torch.empty(0, dtype=_torch_dtype(dtype)).set_(st, offset, size, stride)
    if param:
        return torch.nn.Parameter(t, requires_grad=requires_grad)
    return t.requires_grad_(requires_grad) if requires_grad else t


def _view_of_storage(st, offset, shape, strides, dtype):
    import torch
    raw = torch.empty(0, dtype=torch.uint8).set_(st).numpy()
    return np.ndarray(shape, dtype=dtype, buffer=raw, offset=offset, strides=strides)


def _mj_view(tag, name, offset, shape, strides, dtype):
    owner = _LOAD.owners[tag]
    base = _field(owner, name)
    return np.ndarray(shape, dtype=dtype, buffer=base, offset=offset, strides=strides)


def _owner(tag):
    return _LOAD.owners[tag]


def _scratch_data(arrays):
    """Another MjData of the loaded model (e.g. a World's scratch data for its constant recomputation): a fresh MjData with every array
    that differed from a fresh one written back (so all its arrays are as they were)."""
    d = mujoco.MjData(_LOAD.owners["M"])
    for name, v in arrays.items():
        a = _field(d, name)
        if a.shape == v.shape:
            a[...] = v
    return d


class _IdOf:
    """Stands for id(model) / id(data) in a dict key (caches keyed by the model's id): the loaded model's id on loading."""
    __slots__ = ("tag",)

    def __init__(self, tag):
        self.tag = tag

    def __reduce__(self):
        return _id_of, (self.tag,)


def _id_of(tag):
    return id(_LOAD.owners[tag])


class _IdKeyed:
    """A dict keyed by id(model) / id(data) (a module cache), wrapped for pickling: the pickler cannot intercept plain dicts."""
    __slots__ = ("items",)

    def __init__(self, d):
        self.items = list(d.items())


def _id_keyed(items):
    return dict(items)


def _weak_keys(items):
    return weakref.WeakKeyDictionary(items)


def _weak_values(items):
    return weakref.WeakValueDictionary(items)


def _weak_ref(obj):
    return None if obj is None else weakref.ref(obj)


def _mj_enum(name, value):
    return getattr(mujoco, name)(value)


def _resolve(module, qualname):
    obj = importlib.import_module(module)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    return obj


# ------------------------------------------------------------------------------------------------------------------ pickler
class StrictError(TypeError):
    pass


class GraphPickler(pickle.Pickler):
    """Pickles an object graph bound to one model/data pair (see the module text). report: counts of what was stored specially."""
    def __init__(self, file, model, data, strict=True):
        super().__init__(file, protocol=PROTOCOL)
        self.model, self.data, self.strict = model, data, strict
        self.mem = _MemMap([(t, o, st) for t, o, st in (("M", model, MODEL_STRUCTS), ("D", data, ())) if o is not None])
        self.report = dict(functions=0, modules=0, mj_views=0, array_views=0, scratch_data=0, other_models=0)
        self._storages = {}
        self._fresh = None
        self.ids = {id(o): tag for tag, o in (("M", model), ("D", data)) if o is not None}

    def reducer_override(self, obj):
        if obj is self.model and obj is not None:
            return _owner, ("M",)
        if obj is self.data and obj is not None:
            return _owner, ("D",)
        t = type(obj)
        if t is types.FunctionType:
            return self._function(obj)
        if t is types.ModuleType:
            self.report["modules"] += 1
            return importlib.import_module, (obj.__name__,)
        if t is np.ndarray:
            return self._array(obj)
        if mod_of(t) == "torch" and t.__name__ in ("Tensor", "Parameter"):
            return self._tensor(obj)
        if t is mujoco.MjData:
            if self.model is not None and obj.model is self.model:
                self.report["scratch_data"] += 1
                if self._fresh is None:
                    self._fresh = dict(_arrays(mujoco.MjData(self.model)))
                diff = {n: np.array(a) for n, a in _arrays(obj)
                        if n not in self._fresh or self._fresh[n].shape != a.shape or self._fresh[n].tobytes() != a.tobytes()}
                return _scratch_data, (diff,)
            self.report["other_models"] += 1
            return NotImplemented
        if t is mujoco.MjModel:
            self.report["other_models"] += 1
            return NotImplemented
        if t is _IdKeyed:
            self.report["id_keyed"] = self.report.get("id_keyed", 0) + 1
            return _id_keyed, ([((_IdOf(self.ids[k]) if type(k) is int and k in self.ids else k), v) for k, v in obj.items],)
        if t is weakref.WeakKeyDictionary:
            return _weak_keys, (list(obj.items()),)
        if t is weakref.WeakValueDictionary:
            return _weak_values, (list(obj.items()),)
        if t is weakref.ReferenceType:
            r = obj()
            return _weak_ref, (r,)
        mod = getattr(t, "__module__", "") or ""
        if mod == "mujoco._enums" and hasattr(mujoco, t.__name__):
            return _mj_enum, (t.__name__, int(obj))
        if mod.startswith("mujoco") and self.strict:
            raise StrictError(f"cannot store a {mod}.{t.__name__} (a view into a MuJoCo struct)")
        if t in (threading.Thread, type(threading.Lock()), type(threading.RLock())) or isinstance(obj, (types.GeneratorType, io.IOBase)):
            raise StrictError(f"cannot store a {t.__name__}")
        return NotImplemented

    def _function(self, f):
        mod, qn = f.__module__, f.__qualname__
        if mod and mod != "__main__":
            try:
                if _resolve(mod, qn) is f:
                    return NotImplemented                                     # importable by name: pickled by reference
            except Exception:
                pass
        if not mod or mod == "__main__":
            raise StrictError(f"cannot store the function {qn} of {mod!r} (no importable module)")
        self.report["functions"] += 1
        cells = []
        for c in f.__closure__ or ():
            try:
                cells.append(c.cell_contents)
            except ValueError:
                cells.append(_EMPTY)
        ref = _code_ref(f.__code__, mod)
        if ref is None:
            self.report["marshal_code"] = self.report.get("marshal_code", 0) + 1
        return (_mk_function, (ref if ref is not None else marshal.dumps(f.__code__), mod, f.__name__, len(f.__closure__ or ())),
                (f.__defaults__, f.__kwdefaults__, tuple(cells), dict(f.__dict__) or None, qn), None, None, _set_function)

    def _owned(self, a):
        """An array that owns its memory comes back as one (no base), so a loaded graph has the same shape as the cold one."""
        if a.dtype.hasobject or not (a.flags.c_contiguous or a.flags.f_contiguous):
            return NotImplemented
        order = "C" if a.flags.c_contiguous else "F"
        return _owned_array, (a.tobytes(order=order), a.dtype.str, a.shape, order, bool(a.flags.writeable))

    def _storage(self, st):
        key = (st.data_ptr(), st.nbytes())
        h = self._storages.get(key)
        if h is None:
            h = self._storages[key] = _TStorage(st)
        return h

    def _tensor(self, x):
        if x.device.type != "cpu" or x.is_sparse or (x.requires_grad and not x.is_leaf) or type(x).__name__ not in ("Tensor", "Parameter"):
            if self.strict:
                raise StrictError(f"cannot store a torch tensor on {x.device} (sparse {x.is_sparse}, leaf {x.is_leaf})")
            return NotImplemented
        self.report["tensors"] = self.report.get("tensors", 0) + 1
        return _rebuild_tensor, (self._storage(x.untyped_storage()), x.storage_offset(), tuple(x.shape), tuple(x.stride()), str(x.dtype),
                                 bool(x.requires_grad), type(x).__name__ == "Parameter")

    def _array(self, a):
        if a.base is None:
            return self._owned(a)
        hit = self.mem.find(_ptr(a), a.nbytes if a.size else 0)
        if hit is not None:
            self.report["mj_views"] += 1
            tag, name, off = hit
            return _mj_view, (tag, name, off, a.shape, a.strides, a.dtype.str)
        b = _root(a)
        if _owns(b):
            if b is a:
                return self._owned(a)                                         # owns its memory (e.g. an array loaded from a pickle)
            if b.flags.c_contiguous:
                self.report["array_views"] += 1
                return _view_of, (b, _ptr(a) - _ptr(b), a.shape, a.strides, a.dtype.str)
        owner = b.base.obj if isinstance(b.base, memoryview) else b.base
        if owner is not None and mod_of(type(owner)) == "torch" and type(owner).__name__ in ("Tensor", "Parameter") and owner.device.type == "cpu":
            st = owner.untyped_storage()
            if st.data_ptr() <= _ptr(a) and _ptr(a) + a.nbytes <= st.data_ptr() + st.nbytes():
                self.report["tensor_views"] = self.report.get("tensor_views", 0) + 1
                return _view_of_storage, (self._storage(st), _ptr(a) - st.data_ptr(), a.shape, a.strides, a.dtype.str)
        if self.strict:
            raise StrictError(f"cannot store an array view of a {type(owner).__name__} (shape {a.shape}) that is neither the model, "
                              "the data, an ordinary array nor a CPU tensor")
        return NotImplemented


def dumps(obj, model, data, strict=True):
    buf = io.BytesIO()
    p = GraphPickler(buf, model, data, strict=strict)
    p.dump(obj)
    return buf.getvalue(), p.report


def loads(blob, model, data):
    _LOAD.owners = {"M": model, "D": data}
    try:
        return pickle.loads(blob)
    finally:
        _LOAD.owners = None


# ------------------------------------------------------------------------------------------------------------------ MjData
def data_arrays(d):
    return {n: np.array(a) for n, a in _arrays(d)}


DATA_SCALARS = ("time",)


def restore_data(model, arrays, state, scalars):
    """A new MjData of `model` with the saved state (mj_setState, full integration state), forwarded, and then every saved array
    written back exactly (so even values the last forward did not produce come back as they were)."""
    d = mujoco.MjData(model)
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_setState(model, d, state, spec)
    mujoco.mj_forward(model, d)
    for name, v in arrays.items():
        a = _field(d, name)
        if a.shape == v.shape:
            a[...] = v
    for k, v in scalars.items():
        try:
            setattr(d, k, v)
        except Exception:
            pass
    return d


def get_state(model, d):
    spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
    s = np.empty(mujoco.mj_stateSize(model, spec))
    mujoco.mj_getState(model, d, s, spec)
    return s


def digest_arrays(pairs):
    """sha256 over (name, dtype, shape, bytes) of each array, in name order."""
    h = hashlib.sha256()
    for name, a in sorted(pairs, key=lambda x: x[0]):
        a = np.ascontiguousarray(a)
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(memoryview(a).cast("B") if a.size else b"")
    return h.hexdigest()


def model_digest(m):
    return digest_arrays(_arrays(m, MODEL_STRUCTS))


def data_digest(d):
    return digest_arrays(_arrays(d))


def array_diff(a_pairs, b_pairs):
    """Names whose arrays differ (bitwise; NaN equal to NaN at the same place) between two (name, array) lists."""
    A, B = dict(a_pairs), dict(b_pairs)
    out = sorted(set(A) ^ set(B))
    for k in sorted(set(A) & set(B)):
        x, y = np.asarray(A[k]), np.asarray(B[k])
        if x.shape != y.shape or x.dtype != y.dtype or x.tobytes() != y.tobytes():
            out.append(k)
    return out


# ------------------------------------------------------------------------------------------------------------------ inputs
SKIP_PREFIXES = ("/proc/", "/sys/", "/dev/")


class Tracer:
    """Records files opened for reading and directories listed while active (sys audit hook, installed once per process)."""
    _active = []
    _installed = False

    def __init__(self):
        self.files, self.dirs = set(), set()

    @classmethod
    def _hook(cls, event, args):
        if not cls._active:
            return
        try:
            if event == "open":
                path, mode = args[0], args[1]
                if isinstance(path, int) or path is None:
                    return
                if mode is not None and any(c in str(mode) for c in "wax+"):
                    return
                p = os.fsdecode(path)
                for t in cls._active:
                    t.files.add(p)
            elif event in ("os.listdir", "os.scandir"):
                p = args[0]
                if isinstance(p, int):
                    return
                p = os.fsdecode(p) if p is not None else "."
                for t in cls._active:
                    t.dirs.add(p)
        except Exception:
            pass

    def __enter__(self):
        if not Tracer._installed:
            sys.addaudithook(Tracer._hook)
            Tracer._installed = True
        Tracer._active.append(self)
        return self

    def __exit__(self, *exc):
        Tracer._active.remove(self)
        return False


_FILE_ATTR = re.compile(r'\bfile(?:right|left|up|down|front|back)?="([^"]+)"')


def xml_files(xml, base=None):
    """Files named in an MJCF text (mesh, texture, hfield, skin, include): absolute paths, or relative to `base`."""
    out = set()
    for f in _FILE_ATTR.findall(xml):
        out.add(f if os.path.isabs(f) or base is None else os.path.join(base, f))
    return out


class SpecFiles:
    """While active: the files named in every XML text MjSpec.from_string / from_file read (MuJoCo's own reads)."""
    def __init__(self):
        self.files = set()

    def __enter__(self):
        self._fs, self._ff = mujoco.MjSpec.from_string, mujoco.MjSpec.from_file
        outer = self

        def from_string(xml, *a, **k):
            outer.files |= xml_files(xml)
            return outer._fs(xml, *a, **k)

        def from_file(path, *a, **k):
            outer.files.add(os.path.abspath(path))
            try:
                with open(path, encoding="utf-8") as f:
                    outer.files |= xml_files(f.read(), os.path.dirname(os.path.abspath(path)))
            except OSError:
                pass
            return outer._ff(path, *a, **k)
        mujoco.MjSpec.from_string = staticmethod(from_string)
        mujoco.MjSpec.from_file = staticmethod(from_file)
        return self

    def __exit__(self, *exc):
        mujoco.MjSpec.from_string = staticmethod(self._fs)
        mujoco.MjSpec.from_file = staticmethod(self._ff)
        return False


RACY_S = 2.0                   # a file changed less than this before its digest was taken is read again next time
HASHED = 0                     # files whose content was read for a digest in this process (the stat cache needs saving)


def _stat_key(st):
    return [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]


def file_digest(path, statcache=None, verify=False):
    """sha256 of a file's content; None if it does not exist. statcache: {path: [stat key, digest]} reused while the stat key holds
    (verify=True always reads the content)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    if os.path.isdir(path):
        return "dir:" + listing_digest(path)
    key = _stat_key(st)
    if statcache is not None and not verify:
        hit = statcache.get(path)
        if hit and hit[0] == key:
            return hit[1]
    global HASHED
    HASHED += 1
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    dg = h.hexdigest()
    if statcache is not None:
        import time as _t
        if _t.time() - max(st.st_mtime, st.st_ctime) > RACY_S:
            statcache[path] = [key, dg]
        else:                                  # changed within the timestamp resolution of now: a later edit in the same tick would
            statcache.pop(path, None)          # keep the stat key, so this digest is not reused ("racy" files, as git does)
    return dg


def listing_digest(path):
    """sha256 of a directory's entry names and, for symbolic links, their targets (not the content)."""
    try:
        names = sorted(os.listdir(path))
    except OSError:
        return "missing"
    h = hashlib.sha256()
    for n in names:
        p = os.path.join(path, n)
        h.update(n.encode("utf-8", "surrogateescape") + b"\0")
        if os.path.islink(p):
            h.update(os.readlink(p).encode("utf-8", "surrogateescape") + b"\0")
    return h.hexdigest()


def digest_files(paths, statcache=None, verify=False, threads=8):
    """{path: digest} for many files, read in parallel threads (hashlib releases the GIL on large blocks)."""
    from concurrent.futures import ThreadPoolExecutor
    paths = sorted(set(paths))
    lock = threading.Lock()
    sc = {} if statcache is None else statcache
    local = [dict() for _ in range(threads)]

    def one(i_p):
        i, p = i_p
        d = local[i % threads]
        with lock:
            hit = sc.get(p)
        if hit is not None:
            d[p] = hit
        r = file_digest(p, d, verify)
        return p, r

    with ThreadPoolExecutor(max_workers=threads) as ex:
        out = dict(ex.map(one, enumerate(paths)))
    for d in local:
        sc.update(d)
    return out


def changed_inputs(inputs, statcache, verify=False):
    """The paths of {path: digest} whose content is no longer that digest. A file whose stat key and stored digest both still match
    the stat cache is not read; the others are read again (in threads). verify=True reads every file."""
    redo = []
    for p, dg in inputs.items():
        if verify:
            redo.append(p)
            continue
        try:
            st = os.stat(p)
        except OSError:
            return [p]
        hit = statcache.get(p)
        if hit is None or hit[1] != dg or hit[0] != [st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino]:
            redo.append(p)
    if not redo:
        return []
    got = digest_files(redo, statcache, verify)
    return [p for p in redo if got.get(p) != inputs[p]]


def packages():
    """Top-level names of the loaded modules that are not the standard library (torch, anny, scipy, ...)."""
    std = set(getattr(sys, "stdlib_module_names", ())) | {"__main__", "builtins"}
    return sorted({n.split(".")[0] for n, m in list(sys.modules.items()) if m is not None and not n.startswith("_")} - std)


def tree_files(root, skip_dirs=("__pycache__",), skip_suffixes=(".pyc", ".lock")):
    out = []
    for dp, dn, fn in os.walk(root, followlinks=False):
        dn[:] = sorted(x for x in dn if x not in skip_dirs and not x.startswith("."))
        for f in sorted(fn):
            if f.endswith(skip_suffixes):
                continue
            out.append(os.path.join(dp, f))
    return out


def package_versions():
    """{distribution: version} of every installed Python distribution, plus the interpreter and MuJoCo."""
    from importlib import metadata
    out = {d.metadata["Name"]: d.version for d in metadata.distributions() if d.metadata.get("Name")}
    out["python"] = sys.version
    out["mujoco.mj_versionString"] = mujoco.mj_versionString()
    return dict(sorted(out.items()))


CONFIG_EXCLUDE = ("roboaide.physics.model_cache", "benchmark.home.cache",   # the cache's own counters
                  "roboaide.physics.table_rules.COUNTS")                   # diagnostics: what apply_spec changed in this process


def module_config(prefixes=("roboaide", "benchmark")):
    """Process-wide switches: every UPPERCASE module global of the loaded modules under `prefixes` whose value is plain data (numbers,
    strings, tuples, lists, dicts, sets of those), as text. A caller that flips a switch (drag.ENABLED, speed.SPLIT_WORLD, ...) gets
    another key."""
    out = {}
    for name, mod in sorted(sys.modules.items()):
        if mod is None or name.split(".")[0] not in prefixes or name in CONFIG_EXCLUDE:
            continue
        g = getattr(mod, "__dict__", {})
        for k, v in g.items():
            if not k.isupper() or k.startswith("_") or f"{name}.{k}" in CONFIG_EXCLUDE:
                continue
            s = _plain(v)
            if s is not None:
                out[f"{name}.{k}"] = s
    return out


def _plain(v, depth=0):
    if depth > 6:
        return None
    if v is None or isinstance(v, (bool, int, float, str)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        parts = [_plain(x, depth + 1) for x in v]
        return None if any(p is None for p in parts) else ("[" if isinstance(v, list) else "(") + ",".join(parts) + ")"
    if isinstance(v, (set, frozenset)):
        parts = sorted(_plain(x, depth + 1) or "?" for x in v)
        return "{" + ",".join(parts) + "}"
    if isinstance(v, dict):
        parts = []
        for k, x in v.items():
            a, b = _plain(k, depth + 1), _plain(x, depth + 1)
            if a is None or b is None:
                return None
            parts.append(f"{a}:{b}")
        return "{" + ",".join(sorted(parts)) + "}"
    return None


def json_digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ graph digest
class _Digest:
    """A digest of an object graph that two processes can compare: values exactly (floats by their bits), structure in a fixed
    traversal order, sharing as back references (the n-th object first seen), arrays by content and by what they view (the model's /
    data's field and offset, another array, a tensor storage), functions by module, code location and closure contents. Strings and
    numbers are values, not identities (a loaded graph need not share the same string objects)."""
    ATOMIC = (type(None), bool, int, float, complex, str, bytes)

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.h = hashlib.sha256()
        self.seen = {}
        self.keep = []
        self.storages = {}
        self.mem = _MemMap([(t, o, st) for t, o, st in (("M", model, MODEL_STRUCTS), ("D", data, ())) if o is not None])
        self.ids = {id(o): tag for tag, o in (("M", model), ("D", data)) if o is not None}

    def tok(self, *parts):
        self.h.update(repr(parts).encode("utf-8", "surrogateescape"))
        self.h.update(b"\x1e")

    def visit(self, o):
        t = type(o)
        if t in self.ATOMIC:
            if t is int and o in self.ids:
                return self.tok("id", self.ids[o])
            self.tok("v", t.__name__, o.hex() if t is float else o)
            return
        if o is self.model and o is not None:
            return self.tok("M")
        if o is self.data and o is not None:
            return self.tok("D")
        k = id(o)
        if k in self.seen:
            return self.tok("ref", self.seen[k])
        self.seen[k] = len(self.seen)
        self.keep.append(o)
        if t is types.ModuleType:
            return self.tok("mod", o.__name__)
        if t in (weakref.WeakKeyDictionary, weakref.WeakValueDictionary):
            self.tok(t.__name__)
            return self.visit(list(o.items()))
        if t is weakref.ReferenceType:
            self.tok("weakref")
            return self.visit(o())
        if isinstance(o, type):
            return self.tok("type", o.__module__, o.__qualname__)
        if t is np.ndarray:
            return self.array(o)
        if mod_of(t) == "torch" and t.__name__ in ("Tensor", "Parameter"):
            return self.tok("tensor", t.__name__, self.storage(o.untyped_storage()), o.storage_offset(), tuple(o.shape), tuple(o.stride()),
                            str(o.dtype), bool(o.requires_grad))
        if t is mujoco.MjData:
            if self.model is not None and o.model is self.model:
                return self.tok("scratch", digest_arrays(_arrays(o)))
            return self.tok("otherdata", digest_arrays(_arrays(o)), digest_arrays(_arrays(o.model, MODEL_STRUCTS)))
        if t is mujoco.MjModel:
            return self.tok("othermodel", digest_arrays(_arrays(o, MODEL_STRUCTS)))
        if t is types.FunctionType:
            ref = _code_ref(o.__code__, o.__module__) if o.__module__ and o.__module__ != "__main__" else None
            self.tok("fn", o.__module__, o.__qualname__, ref if ref is not None else hashlib.sha256(marshal.dumps(o.__code__)).hexdigest())
            self.visit(o.__defaults__)
            self.visit(o.__kwdefaults__)
            for c in o.__closure__ or ():
                try:
                    self.visit(c.cell_contents)
                except ValueError:
                    self.tok("emptycell")
            return self.visit(dict(o.__dict__))
        if t is types.MethodType:
            self.tok("method", o.__func__.__qualname__)
            self.visit(o.__func__)
            return self.visit(o.__self__)
        if t is types.BuiltinFunctionType or t.__name__ in ("builtin_function_or_method", "method-wrapper"):
            self.tok("builtin", o.__name__)
            return self.visit(getattr(o, "__self__", None))
        if t in (list, tuple):
            self.tok(t.__name__, len(o))
            for x in o:
                self.visit(x)
            return
        if t is dict:
            self.tok("dict", len(o))
            for kk, v in o.items():
                self.visit(kk)
                self.visit(v)
            return
        if t in (set, frozenset):
            items = sorted(o, key=lambda x: (type(x).__name__, repr(x)))
            if any(type(x) not in self.ATOMIC and not isinstance(x, tuple) for x in items):
                self.tok("set-of-objects", t.__name__, len(o), sorted(type(x).__qualname__ for x in o))
                return
            self.tok(t.__name__, len(o))
            for x in items:
                self.visit(x)
            return
        mod = mod_of(t)
        if (getattr(t, "__module__", "") or "") == "mujoco._enums":
            return self.tok("mjenum", t.__name__, int(o))
        if isinstance(o, pathlib.PurePath):                               # its slots hold lazily filled caches of the same path
            return self.tok("path", t.__name__, str(o))
        if mod == "mujoco":
            return self.tok("mujoco-struct", t.__name__, repr(o)[:200])
        self.tok("obj", t.__module__, t.__qualname__)
        gs = getattr(t, "__getstate__", None)
        if gs is not None and gs is not getattr(object, "__getstate__", None) and hasattr(o, "__dict__"):
            return self.visit(o.__getstate__())                          # what the class itself keeps when pickled (e.g. Human drops a cache)
        if hasattr(o, "__dict__") and not isinstance(o, type):
            self.visit(dict(vars(o)))
        slots = [s for c in t.__mro__ for s in getattr(c, "__slots__", ()) if isinstance(s, str)]
        for s in slots:
            if s in ("__dict__", "__weakref__"):
                continue
            self.tok("slot", s)
            self.visit(getattr(o, s, "<unset>"))
        if not hasattr(o, "__dict__") and not slots:
            try:
                r = o.__reduce_ex__(PROTOCOL)
            except Exception as e:
                return self.tok("unreducible", type(e).__name__)
            if isinstance(r, str):
                return self.tok("global", r)
            self.visit(tuple(r[1:]) if len(r) > 1 else ())

    def storage(self, st):
        sk = (st.data_ptr(), st.nbytes())
        if sk not in self.storages:
            import torch
            self.storages[sk] = len(self.storages)
            raw = torch.empty(0, dtype=torch.uint8).set_(st).numpy()
            self.tok("storage", self.storages[sk], hashlib.sha256(raw.tobytes()).hexdigest())
        return self.storages[sk]

    def array(self, a):
        hit = self.mem.find(_ptr(a), a.nbytes if a.size else 0) if a.base is not None else None
        if hit is not None:
            return self.tok("mjview", hit, a.shape, a.strides, a.dtype.str)
        b = _root(a) if a.base is not None else a
        if b is a or not _owns(b):
            owner = b.base.obj if isinstance(b.base, memoryview) else b.base
            if owner is not None and mod_of(type(owner)) == "torch":
                st = owner.untyped_storage()
                return self.tok("tensorview", self.storage(st), _ptr(a) - st.data_ptr(), a.shape, a.strides, a.dtype.str)
            if a.dtype.hasobject:
                self.tok("objarray", a.shape)
                for x in a.ravel(order="K"):
                    self.visit(x)
                return
            return self.tok("arr", a.dtype.str, a.shape, bool(a.flags.writeable), hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest())
        self.tok("view", a.shape, a.strides, a.dtype.str, _ptr(a) - _ptr(b))
        return self.visit(b)


def graph_digest(obj, model=None, data=None):
    """sha256 of an object graph (see _Digest): equal for a cold build's objects and the same objects loaded from the cache."""
    g = _Digest(model, data)
    g.visit(obj)
    return g.h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------ module state
SKIP_GLOBAL_TYPES = (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)


def loaded_modules(prefixes=("roboaide", "benchmark")):
    """Names of the loaded modules under `prefixes`, in import order."""
    return [n for n, m in list(sys.modules.items()) if m is not None and n.split(".")[0] in prefixes]


def module_globals(names, exclude=()):
    """{"module:name": value} of the module-level state of these modules: every global but dunders, modules, functions and classes."""
    out = {}
    for n in names:
        mod = sys.modules.get(n)
        if mod is None:
            continue
        for k, v in list(vars(mod).items()):
            key = f"{n}:{k}"
            if k.startswith("__") or isinstance(v, SKIP_GLOBAL_TYPES) or key in exclude or n in exclude:
                continue
            out[key] = v
    return out


def wrap_id_keyed(values, model, data):
    """The module globals with every dict keyed by id(model) / id(data) wrapped (see _IdKeyed)."""
    ids = {id(model), id(data)}
    return {k: (_IdKeyed(v) if type(v) is dict and any(type(x) is int and x in ids for x in v) else v) for k, v in values.items()}


def global_digests(values, model=None, data=None):
    out = {}
    for k, v in values.items():
        try:
            out[k] = graph_digest(v, model, data)
        except Exception as e:
            out[k] = f"no digest: {type(e).__name__}"
    return out


def restore_global(key, value):
    """Put a stored module global back, in place for containers (other modules may hold the same dict or list)."""
    n, k = key.split(":", 1)
    mod = importlib.import_module(n)
    cur = getattr(mod, k, None)
    if type(cur) is type(value) and isinstance(cur, (dict, weakref.WeakKeyDictionary, weakref.WeakValueDictionary, set)):
        cur.clear()
        cur.update(value)
    elif type(cur) is list and type(value) is list:
        cur[:] = value
    else:
        setattr(mod, k, value)
