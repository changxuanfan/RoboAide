"""Anny human body -> MuJoCo kinematic figure.

Every kept bone is a body; at rest all body frames are aligned with the world and their origins sit at the bone heads.
Joints are single-axis joints (the definition table of src/robocare/resident/joints.py); a pose = {bone name: rotation relative to
the parent bone} (projected onto the axes).
The skin uses MuJoCo's own skin; the capsules are only for geometric distance queries, not for physics.
Coordinates: Z up, the person faces -Y, .L is at +X.
"""

import contextlib
import glob
import hashlib
import os
import tempfile
import warnings
import zipfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare import paths
from robocare.names import resolve

warnings.filterwarnings("ignore")

MAJOR = {  # capsules: body -> which bone's head is the far end (or 'tail:bone')
    "spine05": "spine03",
    "spine03": "spine01",
    "spine01": "neck01",
    "neck01": "head",
    "head": "tail:head",
    "upperarm01.L": "lowerarm01.L",
    "lowerarm01.L": "wrist.L",
    "wrist.L": "tail:finger3-1.L",
    "upperarm01.R": "lowerarm01.R",
    "lowerarm01.R": "wrist.R",
    "wrist.R": "tail:finger3-1.R",
    "upperleg01.L": "lowerleg01.L",
    "lowerleg01.L": "foot.L",
    "foot.L": "toe2-1.L",
    "upperleg01.R": "lowerleg01.R",
    "lowerleg01.R": "foot.R",
    "foot.R": "toe2-1.R",
}
COLLAPSE_PREFIX = (
    "toe",
    "breast",
    "pelvis",
    "upperleg02",
    "lowerleg02",
    "upperarm02",
    "lowerarm02",
    "spine04",
    "spine02",
    "neck02",
    "neck03",
)
PUBLISHED = os.path.join(paths.ASSETS, "resident")  # the pack's fitted garments and layerings (read only)
CACHE = os.path.join(paths.CACHE, "resident")  # derived files for this process


def _cached(name):
    """The published file of this name if the pack has it, otherwise its temporary path (which may not exist yet)."""
    published = os.path.join(PUBLISHED, name)
    return published if os.path.isfile(published) else os.path.join(CACHE, name)


# Body shape of the S01 resident (Anny phenotype parameters, gender 0 = male): male, 82 years, 1.71 m, 70 kg. Everything that
# builds this resident takes it from here. weight 0.6: the skinned mesh voxelized by generalized winding number (5 mm) has a volume
# of 69.0 L (69.6-71.0 kg at 1010-1030 kg/m^3) and a waist of 83.0 cm (weight 0.3 gives 56.0 L, 56.6-57.7 kg, waist 76.8 cm).
RESIDENT_SHAPE = dict(age=0.9, gender=0.0, muscle=0.2, weight=0.6, height=0.4)
RESIDENT_SHAPE_TARGETS = {
    "head/head-back-scale-depth-decr": 0.8,
    "cheek/l-cheek-bones-incr": 0.3,
    "cheek/r-cheek-bones-incr": 0.3,
    "cheek/l-cheek-volume-decr": 0.4,
    "cheek/r-cheek-volume-decr": 0.4,
    "cheek/l-cheek-trans-down": 0.35,
    "cheek/r-cheek-trans-down": 0.35,
    "eyes/l-eye-bag-incr": 0.45,
    "eyes/r-eye-bag-incr": 0.45,
    "eyes/l-eye-eyefold-down": 0.29,
    "eyes/r-eye-eyefold-down": 0.29,
    "mouth/mouth-laugh-lines-out": 0.35,
    "neck/neck-double-incr": 0.1,
    "nose/nose-scale-vert-incr": 0.3,
    "nose/nose-greek-decr": 0.4,
    "nose/nose-hump-decr": 0.3,
    "nose/nose-width1-incr": 0.2,
    "mouth/mouth-trans-backward": 0.35,
    "mouth/mouth-upperlip-volume-decr": 0.6,
    "mouth/mouth-lowerlip-volume-decr": 0.3,
    "chin/chin-height-incr": 0.15,
    "old_person_cranium.npz": 1.0,
    "hand_proportions_elder.npz": 1.0,
}
# Wear: each item is (asset folder name, look parameters). Look parameters: kind selects the material type; sat/tint/gain recolour.
# Clothes: a sweater and long trousers built for this body (in assets/resident/clothes/; items with built=True
# are loaded with mh.load_built). They have thickness, ribbed openings and folds from a cloth simulation; the textures are
# procedural knit and wool.
_OWN_CLOTHES = [
    # grey-blue crew-neck sweater (body and sleeves)
    (
        "sweater",
        dict(
            kind="cloth",
            built=True,
            layer=2,
            hide_margin=0.035,
            hide_margin_cloth=-1,
            rough=0.9,
            sheen=0.3,
            sheen_rough=0.5,
            normal_strength=0.9,
        ),
    ),
    # ribbing at neckline, cuffs and hem (double layer + rolled edge)
    (
        "sweater_rib",
        dict(
            kind="cloth",
            built=True,
            layer=2,
            hide_margin=0.07,
            hide_margin_cloth=-1,
            rough=0.9,
            sheen=0.3,
            sheen_rough=0.5,
            normal_strength=1.5,
        ),
    ),
    # dark grey elastic-waist trousers, tucked under the sweater hem
    ("pants", dict(kind="cloth", built=True, layer=1, rough=0.85, sheen=0.15, sheen_rough=0.6, normal_strength=0.6)),
]
RESIDENT_MALE = dict(
    skin="old_asian_male",
    eyes="brown",
    skin_diffuse=os.path.join(paths.ASSETS, "resident", "skin.png"),
    wear=[
        *_OWN_CLOTHES,
        ("shoes04", dict(kind="cloth", rough=0.6, layer=0.5, rigid=True)),
        # Grey-white hair: texture brightness mapped between dark grey and white, strand AO, anisotropic highlight, edge alpha pulled
        # in a little. short04 is short hair combed back with the forehead free.
        # The short04.mhclo header says "explicitly released as CC0", and the asset pack index makehuman_system_assets.json says CC0.
        (
            "short04",
            dict(
                kind="hair",
                sat=0.0,
                tint=(1.0, 1.0, 0.98),
                gain=3.6,
                grey=((0.20, 0.19, 0.18), (0.74, 0.74, 0.72)),
                lum=(0.005, 0.03),
                ao_floor=0.25,
                ao_dist=0.02,
            ),
        ),
        ("eyebrow001", dict(kind="hair", sat=0.0, tint=(0.9, 0.9, 0.9), gain=3.0)),
        ("eyelashes01", dict(kind="hair")),
        # Glasses: both the file header and the asset pack index say CC0 (MakeHuman community, author spamrakuen, from The Base Mesh).
        ("spamrakuen_tbm_glasses_frames_01", dict(kind="glasses", sat=0.0, tint=(0.25, 0.2, 0.15))),
    ],
)

# in bed (lying, semi-reclined, just sat up on the edge) no shoes: barefoot, slippers beside the bed
RESIDENT_MALE_BAREFOOT = dict(RESIDENT_MALE, wear=[w for w in RESIDENT_MALE["wear"] if not w[0].startswith("shoes")])
# out of bed: black cloth shoes (the leather shoes in the library look western; these strapped cloth shoes are close to traditional Beijing
# cloth shoes)
RESIDENT_MALE_CLOTH_SHOES = dict(
    RESIDENT_MALE,
    wear=[
        (
            (
                "toigo_mj_cloth_shoes",
                dict(kind="cloth", sat=0.0, tint=(0.10, 0.10, 0.11), gain=1.0, rough=0.9, layer=0.5, rigid=True),
            )
            if w[0].startswith("shoes")
            else w
        )
        for w in RESIDENT_MALE["wear"]
    ],
)
# no glasses when asleep lying down (the glasses are in their case on the bedside table)
RESIDENT_MALE_ASLEEP = dict(
    RESIDENT_MALE, wear=[w for w in RESIDENT_MALE["wear"] if not w[0].startswith("shoes") and "glasses" not in w[0]]
)

_model = None
_S01_V = None


def _s01_vertices():
    """Rest vertices of the S01 resident's body (RESIDENT_SHAPE): the body the built garments were made for."""
    global _S01_V
    if _S01_V is None:
        out = _anny()(phenotype_kwargs=dict(RESIDENT_SHAPE, proportions=0.5, asian=1.0, african=0.0, caucasian=0.0))
        _S01_V = out["rest_vertices"][0].numpy().astype(float)
    return _S01_V


# Setup evaluates the standard profiles once. A custom profile or missing installation uses the same child on demand.
# Within anny_session() a single child handles all misses and exits after the build. The simulator never imports torch.
# skinning "lbs" (torch): only the rest outputs are read here, and they are identical bit for bit; left unset, Anny picks its
# Warp kernel, whose CUDA start costs ~6 s and ~110 MB per process
_ANNY_CHILD = """import pickle, struct, sys
out, sys.stdout = sys.stdout.buffer, sys.stderr
import anny

# Only the fresh, private Anny child uses this shortcut. The pinned CPU builder
# creates and assigns a torch tensor for every vertex row in every .target.gz.
# Populate its zero tensor through a writable view instead. Keep Python's float
# conversion, last-write-wins ordering, validation and Anny's own transform.
# Compatible with load_blend_shape, anny/models/full_model.py.
# Anny: Copyright (C) 2025 NAVER Corp., Apache-2.0.
original = None
if getattr(anny, '__version__', None) == '0.6.2':
    import gzip, hashlib, pathlib, torch
    try:
        from anny.models import full_model
        source = pathlib.Path(full_model.__file__)
        source_hash = None
        if source.is_file() and callable(getattr(torch, 'get_default_device', None)):
            with source.open('rb') as stream:
                source_hash = hashlib.sha256(stream.read(37_728 + 1)).hexdigest()  # pinned length plus one
    except (AttributeError, ImportError, OSError, TypeError):
        source_hash = None
    if source_hash == '862a436dd310a54018281513da5db57d98f16973d24d35d0d0e2f617110f7201':
        original = full_model.load_blend_shape

        def load_shape(filename, vertices_count, world_transformation, dtype):
            if dtype != torch.float64 or torch.get_default_device().type != 'cpu':
                return original(filename, vertices_count, world_transformation, dtype)
            tensor = torch.zeros((vertices_count, 3), dtype=dtype)
            rows = tensor.numpy()
            with gzip.open(filename, 'rt') as stream:
                for line in stream:
                    index, x, y, z = line.split()
                    i = int(index)
                    if not 0 <= i < vertices_count:
                        raise ValueError('Vertex outside Anny mesh')
                    rows[i] = float(x), float(y), float(z)
            return world_transformation.apply(tensor)

        full_model.load_blend_shape = load_shape

try:
    m = anny.create_fullbody_model(remove_unattached_vertices=False, all_phenotypes=True, skinning_method="lbs")
finally:
    if original is not None:
        full_model.load_blend_shape = original
a = lambda v: v.numpy() if hasattr(v, "numpy") else list(v)
static = {k: a(getattr(m, k)) for k in sys.argv[1:]}
while h := sys.stdin.buffer.read(8):
    kw = pickle.loads(sys.stdin.buffer.read(struct.unpack("<Q", h)[0]))
    r = m(phenotype_kwargs=kw) if kw is not None else {}
    b = pickle.dumps((static, {k: r[k].numpy() for k in ("rest_vertices", "rest_bone_heads", "rest_bone_tails") if k in r}), 5)
    out.write(struct.pack("<Q", len(b)) + b)
    out.flush()
"""
_ANNY_TIMEOUT_S = 600
_STATIC = (
    "bone_labels",
    "bone_parents",
    "vertex_bone_indices",
    "vertex_bone_weights",
    "faces",
    "face_texture_coordinate_indices",
    "texture_coordinates",
)
_child = None
_session = 0


# Derived locally at installation. Only the model inputs are shared. Clothing,
# shape targets, poses and contact geometry remain specific to each resident.
_REST = ("rest_vertices", "rest_bone_heads", "rest_bone_tails")
_REST_FILE = Path(paths.ROOT, ".cache", "resident-rest.npz")


def _rest_key(kw):
    return hashlib.sha256(repr(sorted(kw.items())).encode()).hexdigest()


def _rest_digest(arrays):
    from importlib.metadata import distribution, version

    model = distribution("anny")
    source = (_ANNY_CHILD, _STATIC, _REST, model.version, version("torch"), version("roma"), np.__version__)
    h = hashlib.sha256(repr(source).encode())
    for name in ("full_model", "model_data", "model_transforms", "phenotype"):
        h.update(model.locate_file(f"anny/models/{name}.py").read_bytes())
    for k, v in sorted(arrays.items()):
        h.update(repr((k, v.shape, v.dtype.str)).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def _read_rest(path):
    """Return fresh, independently mutable arrays. Do not repair a cache during a run."""
    if "ANNY_ROOT_DIR" in os.environ:
        return None
    try:
        with np.load(path, allow_pickle=False) as saved:
            arrays = {k: saved[k] for k in saved.files if k != "digest"}
            if saved["digest"].item() == _rest_digest(arrays):
                return arrays
    except (OSError, ValueError, TypeError, KeyError, EOFError, ImportError, zipfile.BadZipFile):
        pass
    return None


def _prepared(kw):
    if kw is not None and (not isinstance(kw, dict) or any(type(x) not in (int, float) for x in kw.values())):
        return None
    arrays = _read_rest(_REST_FILE)
    if arrays is None:
        return None
    try:
        key = _rest_key(kw) if kw is not None else None
        out = {} if key is None else {k: arrays[f"{key}_{k}"] for k in _REST}
        static = {k: arrays[k].tolist() if k in ("bone_labels", "bone_parents") else arrays[k] for k in _STATIC}
        return static, out
    except KeyError:
        return None


def _write_rest(profiles):
    # Anny's large working files are private to this installation attempt.
    with tempfile.TemporaryDirectory(dir=_REST_FILE.parent) as work:
        child = _AnnyChild(cache_dir=work)
        arrays = {}
        try:
            for kw in profiles:
                static, values = child.ask(kw)
                key = _rest_key(kw)
                arrays.update({f"{key}_{k}": values[k] for k in _REST})
            arrays.update({k: np.asarray(static[k]) for k in _STATIC})
        finally:
            child.close()
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as tmp:
            np.savez(tmp, allow_pickle=False, digest=_rest_digest(arrays), **arrays)
        if _read_rest(tmp.name) is None:
            raise RuntimeError("Could not verify the prepared resident arrays")
        os.replace(tmp.name, _REST_FILE)


def prepare_anny(*, check_only=False):
    """Prepare the exact household profiles once. Running without this optional file is supported."""
    if "ANNY_ROOT_DIR" in os.environ or (check_only and not _REST_FILE.exists()):
        return
    import fcntl

    from .household import ROLES

    shapes = [RESIDENT_SHAPE, *(r["shape"] for r in ROLES.values())]
    profiles = [dict(s, proportions=0.5, asian=1.0, african=0.0, caucasian=0.0) for s in shapes]
    _REST_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(_REST_FILE.parent, os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH if check_only else fcntl.LOCK_EX)
        stored = _read_rest(_REST_FILE)
        if (
            stored
            and stored.keys() >= set(_STATIC)
            and all(f"{_rest_key(kw)}_{k}" in stored for kw in profiles for k in _REST)
        ):
            return
        if check_only:
            raise RuntimeError("Resident arrays changed. Run ./robocare setup again.")
        print("Preparing resident geometry for this checkout...", flush=True)
        _write_rest(profiles)
    finally:
        os.close(fd)


class _AnnyChild:
    """The child process. A failure (exit, timeout, closed pipe) kills it and raises with its stderr; nothing falls back."""

    def __init__(self, *, prewarm=False, cache_dir=None):
        import subprocess
        import sys
        import threading

        self.p = subprocess.Popen(
            [sys.executable, "-c", _ANNY_CHILD, *_STATIC],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=dict(os.environ, ANNY_CACHE_DIR=cache_dir) if cache_dir else None,
        )
        self._prewarming = prewarm
        self.err = bytearray()
        try:
            self.t = threading.Thread(target=self._drain, daemon=True)
            self.t.start()
        except BaseException:
            with self.p:
                self.p.kill()
            raise

    def _drain(self):
        for line in self.p.stderr:
            self.err += line
            del self.err[:-8000]

    def ask(self, kw):
        import pickle
        import struct

        b = pickle.dumps(kw)
        try:
            self.p.stdin.write(struct.pack("<Q", len(b)) + b)
            self.p.stdin.flush()
        except BrokenPipeError:
            self._fail("closed its pipe before the first reply" if self._prewarming else f"exited with {self.p.wait()}")
        result = pickle.loads(self._read(struct.unpack("<Q", self._read(8))[0]))
        self._prewarming = False
        return result

    def _read(self, n):
        import select
        import time

        buf, end = b"", time.monotonic() + _ANNY_TIMEOUT_S
        while len(buf) < n:
            if not select.select([self.p.stdout], [], [], max(0.0, end - time.monotonic()))[0]:
                self._fail(f"timed out after {_ANNY_TIMEOUT_S} s")
            c = os.read(self.p.stdout.fileno(), n - len(buf))
            if not c:
                self._fail(
                    "closed its pipe before the first reply" if self._prewarming else f"exited with {self.p.wait()}"
                )
            buf += c
        return buf

    def _fail(self, what):
        self.p.kill()
        self.p.wait()
        self.t.join(5)
        raise RuntimeError(f"Anny child process {what}: {bytes(self.err).decode(errors='replace')[-4000:]}")

    def cancel_prewarm(self):
        # Only on a failed build before the first reply. Offer EOF and a short grace
        # period to the unused helper. Normal session cleanup still reaps the child.
        import subprocess

        with contextlib.suppress(BrokenPipeError):
            self.p.stdin.close()
        try:
            self.p.wait(timeout=min(5.0, _ANNY_TIMEOUT_S))
        except subprocess.TimeoutExpired:
            self.p.kill()

    def close(self):
        self.p.stdin.close()
        self.p.wait()
        self.t.join(5)
        self.p.stdout.close()
        self.p.stderr.close()


def prewarm_anny():
    """Defer the HOME cast, prewarming a child only when local arrays are unavailable."""
    global _child
    if _session != 1 or _child is not None:
        return False
    if _prepared(None) is not None:
        return True  # Keep HOME's deferred cast ordering without starting a process.
    _child = _AnnyChild(prewarm=True)
    return True


@contextlib.contextmanager
def anny_session():
    """Share a single optional Anny child across all residents of this scene."""
    global _child, _session
    _session += 1
    try:
        yield
    except BaseException:
        if _session == 1 and _child is not None and _child._prewarming:
            _child.cancel_prewarm()
        raise
    finally:
        _session -= 1
        if not _session and _child is not None:
            _child, c = None, _child
            c.close()


class _Arr(np.ndarray):
    def numpy(self):
        return np.asarray(self)


class _AnnyArrays:
    """Expose the same Anny arrays for installed and on-demand profiles."""

    def __getattr__(self, k):  # a static array before any phenotype was evaluated
        if k not in _STATIC:
            raise AttributeError(k)
        self._eval(None)
        return self.__dict__[k]

    def __call__(self, phenotype_kwargs):
        return self._eval(phenotype_kwargs)

    def _eval(self, kw):
        static, out = _prepared(kw) or self._compute(kw)
        for k, v in static.items():
            setattr(self, k, v.view(_Arr) if isinstance(v, np.ndarray) else v)
        return {k: v.view(_Arr) for k, v in out.items()}

    @staticmethod
    def _compute(kw):
        global _child
        c = _child or _AnnyChild()
        if _session:
            _child = c
        try:
            return c.ask(kw)
        finally:
            if not _session:
                c.close()


def _anny():
    global _model
    if _model is None:
        _model = _AnnyArrays()
    return _model


SHAPE_TARGET_DIR = os.path.join(os.path.dirname(__file__), "data", "shape_targets")


def shape_target(name, nv):
    """One shape target as a displacement of the nv rest vertices (metres, Z up): "<category>/<name>" is one of Anny's MakeHuman
    modelling targets (mpfb2 set, CC0; gzip text "index dx dy dz", decimetres, Y up), e.g. "cheek/l-cheek-volume-incr";
    "<name>.npz" is our own corrective in data/shape_targets/ with "index" (int) and "delta" (metres, Z up) arrays."""
    D = np.zeros((nv, 3))
    if name.endswith(".npz"):
        z = np.load(os.path.join(SHAPE_TARGET_DIR, name))
        D[np.asarray(z["index"], int)] = z["delta"]
        return D
    import gzip
    import importlib.util

    path = os.path.join(
        os.path.dirname(importlib.util.find_spec("anny").origin), "data/mpfb2/targets", name + ".target.gz"
    )
    with gzip.open(path, "rt") as f:
        for line in f:
            s = line.split()
            if len(s) == 4 and not s[0].startswith("#") and int(s[0]) < nv:
                D[int(s[0])] = [float(x) for x in s[1:]]
    return 0.1 * np.stack([D[:, 0], -D[:, 2], D[:, 1]], 1)


def joint_regressor(labels):
    """Anny's joint definition: every bone's head and tail is the mean of a set of base-mesh vertices (rig.default.json, the rig
    Anny is built with; reproduces Anny's rest heads and tails to 1e-15 m). Returns (head index lists, tail index lists)."""
    import importlib.util
    import json

    root = os.path.dirname(importlib.util.find_spec("anny").origin)
    with open(os.path.join(root, "data/mpfb2/rigs/standard/rig.default.json")) as f:
        rig = json.load(f)
    rig = rig.get("bones", rig)
    cubes = {}
    with open(os.path.join(root, "data/mpfb2/3dobjs/base.obj")) as f:
        g = None
        for line in f:
            if line.startswith("g "):
                g = line.split()[1]
            elif line.startswith("f ") and g is not None:
                cubes.setdefault(g, set()).update(int(t.split("/")[0]) - 1 for t in line.split()[1:])

    def idx(d):
        if d["strategy"] == "VERTEX":
            return [d["vertex_index"]]
        if d["strategy"] == "CUBE":
            return sorted(cubes[d["cube_name"]])
        return list(d["vertex_indices"])

    return [idx(rig[n]["head"]) for n in labels], [idx(rig[n]["tail"]) for n in labels]


def apply_shape_targets(Vf, heads, tails, labels, targets):
    """Body-level shape change: the weighted sum of shape targets ({name: weight}, see shape_target) added to the rest vertices
    (body, eyes, helpers: everything fitted to the mesh follows), and the bone heads and tails moved with them by Anny's own joint
    definition (joint_regressor). Applied before skinning, collision fitting and garment tailoring. Returns new arrays."""
    D = sum(w * shape_target(n, len(Vf)) for n, w in sorted(targets.items()) if w)
    if not isinstance(D, np.ndarray):
        return Vf, heads, tails
    hi, ti = joint_regressor(labels)
    return (Vf + D, heads + np.array([D[i].mean(0) for i in hi]), tails + np.array([D[i].mean(0) for i in ti]))


class Human:
    def __getstate__(self):
        # bone_defs caches anatomical definitions by id(spec), which changes between processes.
        state = self.__dict__.copy()
        state.pop("_jdefs", None)
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        # Legacy checkpoints can contain this cache, including views belonging to the old engine.
        self.__dict__.pop("_jdefs", None)

    def __init__(
        self,
        prefix,
        age=0.9,
        gender=0.0,
        muscle=0.3,
        weight=0.4,
        height=0.4,
        outfit=None,
        asian=1.0,
        caucasian=0.0,
        morph=None,
        shape_targets=None,
    ):
        from . import makehuman

        # joint structure: single-axis joints for the whole body from src/robocare/resident/data/joints.yaml (src/robocare/resident/joints.py)
        m = _anny()
        out = m(
            phenotype_kwargs=dict(
                gender=gender,
                age=age,
                muscle=muscle,
                weight=weight,
                height=height,
                proportions=0.5,
                asian=asian,
                african=0.0,
                caucasian=caucasian,
            )
        )
        self.prefix = prefix
        self.labels = list(m.bone_labels)
        Vf = out["rest_vertices"][0].numpy().astype(float)
        self.heads = out["rest_bone_heads"][0].numpy()
        self.tails = out["rest_bone_tails"][0].numpy()
        if shape_targets:  # body-level shape targets {name: weight} (faces, hands), see apply_shape_targets
            Vf, self.heads, self.tails = apply_shape_targets(Vf, self.heads, self.tails, self.labels, shape_targets)
        parents = [int(p) for p in m.bone_parents]
        head_idx = self.labels.index("head")
        keep = [i <= head_idx and not n.startswith(COLLAPSE_PREFIX) for i, n in enumerate(self.labels)]
        # map every bone to its nearest kept ancestor
        self.to_kept = []
        for i in range(len(parents)):
            j = i
            while not keep[j]:
                j = parents[j]
            self.to_kept.append(j)
        self.kept = [i for i, k in enumerate(keep) if k]
        self.parent = {i: (self.to_kept[parents[i]] if parents[i] >= 0 else -1) for i in self.kept}
        # merge skin weights into the kept bones
        bi, bw = m.vertex_bone_indices.numpy(), m.vertex_bone_weights.numpy()
        W = np.zeros((len(Vf), len(self.labels)))
        for k in range(bi.shape[1]):
            np.add.at(W, (np.arange(len(Vf)), np.asarray(self.to_kept)[bi[:, k]]), bw[:, k])
        Wf = W / np.clip(W.sum(1, keepdims=True), 1e-9, None)
        # morph: a new body's own shape change on top of the phenotype (household members, src/robocare/resident/household.py), applied
        # before anything is derived from the mesh; returns (vertices, bone heads, bone tails). None (the S01 resident) changes nothing.
        if morph is not None:
            Vf, self.heads, self.tails = morph(self, Vf, Wf)
        self.Vf = Vf
        self.V, self.W = Vf[:13380], Wf[:13380]  # the body's own vertices, used to fit the capsules
        self.dom = self.W.argmax(1)
        self.floor_z = self.V[:, 2].min()
        self.capsules = self._fit_capsules()

        # ---- look parts: skin, eyeballs, clothes, hair ----
        outfit = outfit or RESIDENT_MALE
        Q, QT = m.faces.numpy(), m.face_texture_coordinate_indices.numpy()
        F = np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]])
        FT = np.concatenate([QT[:, [0, 1, 2]], QT[:, [0, 2, 3]]])
        UV = m.texture_coordinates.numpy()[FT]
        worn = [(makehuman.load_built(n) if lk.get("built") else makehuman.load(n), lk) for n, lk in outfit["wear"]]
        hidden = np.zeros(len(Vf), bool)
        for c, lk in worn:
            hidden |= c["delete"]
        lo = F.min(1)
        skin = (lo < 13380) & ~hidden[F].any(1)
        skin_tex = makehuman._mhmat(glob.glob(os.path.join(makehuman.find(outfit["skin"]), "*.mhmat"))[0])
        # a separately saved skin texture (age spots, wrinkles, grey scalp added); the original asset is unchanged
        if outfit.get("skin_diffuse") and os.path.exists(outfit["skin_diffuse"]):
            skin_tex = dict(skin_tex, diffuse=outfit["skin_diffuse"])
        eye_tex = os.path.join(makehuman.ROOT, "system_assets/eyes/materials", outfit["eyes"] + "_eye.png")
        # skin_look: further look parameters of the skin (household members: their own skin tone)
        self.parts = [
            dict(
                name="skin",
                V=Vf,
                F=F[skin],
                UV=UV[skin],
                W=Wf,
                look=dict(kind="skin", **skin_tex, **outfit.get("skin_look", {})),
            ),
        ]
        worn.insert(
            0,
            (
                makehuman.load(os.path.join(makehuman.ROOT, "system_assets/eyes/high-poly")),
                dict(kind="eye", diffuse=eye_tex),
            ),
        )
        for c, lk in worn:
            lk = dict(lk)
            # hair a little closer to the scalp: offsets scaled down (only the drawn shape changes)
            if "offset_scale" in lk:
                c = dict(c, off=c["off"] * lk.pop("offset_scale"))
            nf = lk.pop("normal_file", None)  # a normal map present in the asset folder but not named in the .mhmat
            if nf and os.path.exists(os.path.join(os.path.dirname(c["obj"]), nf)):
                lk["normal"] = os.path.join(os.path.dirname(c["obj"]), nf)
            # built garments: fitted by bound triangle, weights matched by bone name; they carry real openings (for layering)
            if c.get("built"):
                lk.pop("built")
                Vg = makehuman.fit_built(c, Vf)
                tl = lk.pop("tailor", None)
                src = None
                if tl:
                    # a household member: the garment re-derived for this body from its shape on the S01 resident (garments.cached_tailor); a part sewn
                    # onto another (tl["follow"]: the ribbing onto the top) follows that garment
                    from . import garments

                    Fs = F[(F < 13380).all(1)]
                    src = makehuman.fit_built(c, _s01_vertices())
                    host = next(
                        (
                            (q["_src"], q["V"])
                            for q in self.parts
                            if q["name"] == tl.get("follow") and q.get("_src") is not None
                        ),
                        None,
                    )
                    inner = [
                        (q["V"], q["F"])
                        for q in self.parts
                        if q["name"] in tl.get("over", ()) and q.get("_src") is not None
                    ]
                    Vg = garments.cached_tailor(
                        c["name"],
                        src,
                        c["faces"],
                        _s01_vertices()[:13380],
                        Vf[:13380],
                        Fs,
                        tl,
                        (PUBLISHED, CACHE),
                        host=host,
                        inner=inner,
                    )
                self.parts.append(
                    dict(
                        name=c["name"],
                        V=Vg,
                        F=c["faces"],
                        UV=c["uv"],
                        W=makehuman.weights_built(c, self.labels),
                        look=dict(c["mat"], **lk),
                        open=c["open"],
                        _src=src,
                    )
                )
                continue
            Vg = makehuman.fit(c, Vf)
            if c["name"] == "spamrakuen_tbm_glasses_frames_01":
                # Lift the upper rim clear of the pupils without changing the shape of the frame.
                top = Vg.max(0)
                theta = np.deg2rad(2.5)
                cs, sn = np.cos(theta), np.sin(theta)
                tilt = np.array([[1, 0, 0], [0, cs, sn], [0, -sn, cs]])
                Vg = (Vg - top) @ tilt.T + top + [0, -0.00125, 0.0008]
            self.parts.append(
                dict(
                    name=c["name"],
                    V=Vg,
                    F=c["faces"],
                    UV=c["uv"],
                    W=makehuman.weights(c, Wf),
                    look=dict(c["mat"], **lk),
                )
            )
        self.parts[1]["name"] = "eyes"
        self.floor_z = min(p["V"][np.unique(p["F"]), 2].min() for p in self.parts)
        self._layer_clothes()  # changes only the drawn skin (garment layering); after floor_z so no simulation number is affected
        # surface relief of the drawn hands (knuckles, intermetacarpal hollows, flatter finger backs: src/robocare/resident/hands.py);
        # a new array for the drawn skin only, so the body (Vf, V), its hash, contact shapes and openings are unchanged
        from . import hands

        self.parts[0]["V"] = hands.sculpt(self, self.parts[0]["V"], self.parts[0]["F"], age)

    def _layer_clothes(self):
        """Garment layering (robocare.resident.makehuman.layer_fix): garments whose look parameters have a layer take part; the body
        is layer 0. The result is stored by mesh content: published in assets/resident/, or derived into temporary storage."""
        from . import garments, makehuman

        lay = [k for k, p in enumerate(self.parts) if k == 0 or "layer" in p["look"]]
        if len(lay) < 2:
            return
        h = hashlib.sha256(makehuman.LAYER_VERSION.encode())
        for k in lay:
            p = self.parts[k]
            h.update(p["name"].encode())
            h.update(np.float32(p["look"].get("layer", 0)).tobytes())
            h.update(garments.garment_vertex_key(p["V"]))
            h.update(np.ascontiguousarray(p["F"], np.int32).tobytes())
            if p.get("open") is not None:
                h.update(np.ascontiguousarray(p["open"], bool).tobytes())
            for key in ("hide_margin", "hide_margin_cloth", "hide_margin_exposed", "rigid"):
                if p["look"].get(key):
                    h.update(key.encode() + np.float32(p["look"][key]).tobytes())
        path = _cached(f"layers_{h.hexdigest()[:32]}.npz")
        if os.path.isfile(path):
            z = np.load(path)
            res = [
                dict(keep=z[f"keep{j}"], dV=z[f"dV{j}"], Wset=z[f"W{j}"] if f"W{j}" in z else None)
                for j in range(len(lay))
            ]
        else:
            res = makehuman.layer_fix(
                [
                    dict(
                        V=self.parts[k]["V"],
                        F=self.parts[k]["F"],
                        W=self.parts[k]["W"],
                        layer=self.parts[k]["look"].get("layer", 0),
                        open=self.parts[k].get("open"),
                        margin=self.parts[k]["look"].get("hide_margin"),
                        margin_cloth=self.parts[k]["look"].get("hide_margin_cloth"),
                        margin_exposed=self.parts[k]["look"].get("hide_margin_exposed"),
                        rigid=self.parts[k]["look"].get("rigid"),
                    )
                    for k in lay
                ]
            )
            arrs = {}
            for j, r in enumerate(res):
                arrs[f"keep{j}"], arrs[f"dV{j}"] = r["keep"], r["dV"].astype(np.float32)
                if r["Wset"] is not None:
                    arrs[f"W{j}"] = r["Wset"].astype(np.float32)
            res = [
                dict(
                    keep=arrs[f"keep{j}"], dV=arrs[f"dV{j}"], Wset=arrs.get(f"W{j}")
                )  # rounded as stored: a cold build and a
                for j in range(len(res))
            ]  # cached one are the same mesh
            os.makedirs(CACHE, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=CACHE, suffix=".npz")
            try:
                with os.fdopen(fd, "wb") as fh:
                    np.savez_compressed(fh, **arrs)
                os.chmod(tmp, 0o644)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        for j, k in enumerate(lay):
            p, r = self.parts[k], res[j]
            p["F"], p["UV"] = p["F"][r["keep"]], p["UV"][r["keep"]]
            p["V"] = p["V"] + r["dV"]
            if r["Wset"] is not None:
                p["W"] = np.asarray(r["Wset"], float)
        for p in self.parts:  # smooth the trouser crotch skin weights (look parameter crotch_smooth)
            if p["look"].get("crotch_smooth"):
                p["W"] = makehuman.smooth_crotch(
                    p["V"], p["F"], p["W"], self.idx("upperleg01.L"), self.idx("upperleg01.R")
                )

    def idx(self, name):
        return self.labels.index(name)

    def _end(self, spec):
        return self.tails[self.idx(spec[5:])] if spec.startswith("tail:") else self.heads[self.idx(spec)]

    def _fit_capsules(self):
        caps = {}
        torso = {"spine05", "spine03", "spine01"}
        for name, end in MAJOR.items():
            a, b = self.heads[self.idx(name)], self._end(end)
            if name in torso:  # trunk capsules lie crosswise to fit the flat, wide cross-section
                mid = (a + b) / 2
                vs = self.V[np.abs(self.V[:, 2] - mid[2]) < 0.04]
                vs = vs[np.abs(vs[:, 0]) < 0.22]
                rad = (vs[:, 1].max() - vs[:, 1].min()) / 2
                half = max(vs[:, 0].max() - rad, 0.01)
                cy = (vs[:, 1].max() + vs[:, 1].min()) / 2
                a, b = np.array([-half, cy, mid[2]]), np.array([half, cy, mid[2]])
            else:
                vs = self.V[self.dom == self.idx(name)]
                ab = b - a
                t = np.clip((vs - a) @ ab / (ab @ ab), 0, 1)
                rad = float(np.median(np.linalg.norm(vs - (a + t[:, None] * ab), axis=1)))
                rad = float(np.clip(rad, 0.025, 0.11))
            caps[name] = (a, b, rad)
        return caps

    def forehead_local(self):
        """From the skull origin to the forehead temperature measuring point (rest frame, metres)."""
        eye = (self.heads[self.idx("eye.L")] + self.heads[self.idx("eye.R")]) / 2
        return eye - self.heads[self.idx("head")] + [0, -0.004, 0.045]

    # ---------- MJCF ----------
    def body_xml(self, angle=None):
        """angle: the angle unit for range / ref of the single-axis joints (must match the compiler angle of the MJCF it goes into;
        the whole room uses "degree")."""
        P = self.prefix
        angle = angle or getattr(self, "joint_angle_unit", "degree")
        from . import joints

        children = {i: [] for i in self.kept}
        for i in self.kept:
            if self.parent[i] >= 0:
                children[self.parent[i]].append(i)

        def rec(i):
            n = self.labels[i]
            pos = self.heads[i] - (self.heads[self.parent[i]] if self.parent[i] >= 0 else 0)
            s = f'<body name="{P}{n}" pos="{pos[0]:.5f} {pos[1]:.5f} {pos[2]:.5f}">'
            # "" = axes: [] in the definition table, welded to the parent bone
            s += f'<freejoint name="{P}root"/>' if self.parent[i] < 0 else joints.joint_xml(self, n, angle=angle)
            s += '<inertial pos="0 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>'
            if n == "head":
                # forehead centre turns with the head; local z is the skin's outward normal, for the forehead thermometer's range and
                # incidence angle.
                p = self.forehead_local()
                s += (
                    f'<site name="{P}forehead" pos="{p[0]:.8f} {p[1]:.8f} {p[2]:.8f}" '
                    'zaxis="0 -1 0" size="0.001" rgba="0 0 0 0"/>'
                )
            if n in self.capsules:
                a, b, r = self.capsules[n]
                a, b = a - self.heads[i], b - self.heads[i]
                s += (
                    f'<geom name="{P}cap_{n}" class="humancap" type="capsule" size="{r:.4f}" '
                    f'fromto="{a[0]:.4f} {a[1]:.4f} {a[2]:.4f} {b[0]:.4f} {b[1]:.4f} {b[2]:.4f}"/>'
                )
            return s + "".join(rec(c) for c in children[i]) + "</body>"

        return rec(self.kept[0])

    def extra_xml(self):
        """MJCF elements outside the body tree {'tendon': ..., 'equality': ...} (without the outer tag): couplings, tendon limits,
        passive resistance (joints.extra_xml). Code that assembles a model itself (not via world.build) must put them into <tendon> /
        <equality>."""
        from . import joints

        return joints.extra_xml(self)

    def skin_xml(self):
        P, out = self.prefix, ""
        for part in self.parts:
            F = part["F"]
            used = np.unique(F)
            remap = -np.ones(len(part["V"]), int)
            remap[used] = np.arange(len(used))
            verts = " ".join(f"{x:.5f}" for x in part["V"][used].ravel())
            faces = " ".join(map(str, remap[F].ravel()))
            rgba = {
                "skin": "0.80 0.62 0.52 1",
                "hair": "0.8 0.8 0.8 1",
                "eye": "0.9 0.9 0.9 1",
                "glasses": "0.2 0.2 0.2 1",
            }.get(part["look"].get("kind"), "0.5 0.5 0.55 1")
            out += f'<skin name="{P}{part["name"]}" rgba="{rgba}" vertex="{verts}" face="{faces}">'
            Wu = part["W"][used]
            for i in self.kept:
                vid = np.nonzero(Wu[:, i] > 1e-4)[0]
                if len(vid):
                    h = self.heads[i]
                    out += (
                        f'<bone body="{P}{self.labels[i]}" bindpos="{h[0]:.5f} {h[1]:.5f} {h[2]:.5f}" bindquat="1 0 0 0" '
                        f'vertid="{" ".join(map(str, vid))}" vertweight="{" ".join(f"{w:.4f}" for w in Wu[vid, i])}"/>'
                    )
            out += "</skin>"
        return out

    def look(self, cache_dir=None):
        """Resident surface inputs for the renderer: texture coordinates and material parameters of each skin. Merged into 'skins' of the
        scene look."""
        cache_dir = os.path.abspath(CACHE if cache_dir is None else cache_dir)
        os.makedirs(cache_dir, exist_ok=True)
        out = {}
        for part in self.parts:
            name = self.prefix + part["name"]
            uv = part["UV"].astype(np.float32)
            # a part of the same name may have a different topology depending on what is worn; episodes in the render pool must each
            # keep their UVs.
            signature = hashlib.sha256(uv.tobytes()).hexdigest()
            path = os.path.join(cache_dir, f"{name}_{signature}_uv.npy")
            if not os.path.isfile(path):
                with tempfile.NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
                    tmp_path = tmp.name
                    try:
                        np.save(tmp, uv)
                        tmp.flush()
                        os.chmod(
                            tmp_path, 0o644
                        )  # NamedTemporaryFile defaults to 600; use 644 like the other cache files
                        os.replace(tmp_path, path)
                    finally:
                        if os.path.exists(tmp_path):
                            os.unlink(tmp_path)
            out[name] = dict(part["look"], uv=path)
        # Deform the prepared skin and eyes. The corresponding layout already
        # owns all generated face textures and head registration data.
        prefix = self.prefix
        if prefix + "skin" in out and prefix + "eyes" in out:
            from robocare.render.resident_detail import head_signature

            out[prefix + "skin"]["head_signature"] = head_signature(self)
            out[prefix + "eyes"]["cornea"] = True
            for part in self.parts:
                if part["name"].startswith(("short0", "eyebrow", "eyelashes")):
                    out[prefix + part["name"]]["hide_render"] = True
        return out

    # ---------- runtime ----------
    def bind(self, model, data):
        import mujoco

        from . import posed_garments

        self.model, self.data, self.mj = model, data, mujoco
        posed_garments.bind(self, model)
        self.root_adr = model.jnt_qposadr[resolve(model, "joint", "root", prefix=self.prefix)]
        self.cap_ids = [resolve(model, "geom", f"cap_{n}", prefix=self.prefix) for n in self.capsules]
        return self

    @property
    def jio(self):
        """Unified joint read/write interface (src/robocare/resident/joints.JointIO): get_quat / set_quat / get_angles / set_angles."""
        if getattr(self, "_jio", None) is None or self._jio.model is not self.model or self._jio.data is not self.data:
            from . import joints

            self._jio = joints.JointIO(self, self.model, self.data)
            Human._layouts[self._jio.qslice.stop - self._jio.qslice.start] = self._jio
        return self._jio

    def freeze(self):
        """Remember the current pose; calling hold() after every physics step keeps the figure unaffected by physics."""
        self._q, self._v = self.jio.qslice, self.jio.vslice
        self._q0 = self.data.qpos[self._q].copy()

    def hold(self):
        self.data.qpos[self._q] = self._q0
        self.data.qvel[self._v] = 0

    _layouts = {}  # length of the whole-body qpos -> JointIO (blend uses it to tell root quaternion from single-axis joints)

    @staticmethod
    def blend(qa, qb, t):
        """Transition between two keyframes: positions and single-axis joints interpolated linearly, quaternions (root orientation)
        spherically; t is eased in and out."""
        io = Human._layouts.get(len(qa))
        if io is not None and io.hinge_bones():
            return io.blend(qa, qb, t)
        t = t * t * (3 - 2 * t)
        out = np.array(qa, float)
        out[:3] = (1 - t) * qa[:3] + t * qb[:3]
        for i in range(3, len(qa), 4):
            a, b = qa[i : i + 4], qb[i : i + 4]
            d = float(a @ b)
            if d < 0:
                b, d = -b, -d
            if d > 0.9995:
                q = (1 - t) * a + t * b
            else:
                th = np.arccos(d)
                q = (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / np.sin(th)
            out[i : i + 4] = q / np.linalg.norm(q)
        return out

    def bid(self, name):
        return resolve(self.model, "body", name, prefix=self.prefix)

    def set_joint(self, name, rot):
        # projected onto the allowed degrees of freedom; returns the error (degrees)
        return self.jio.set_quat(name, rot.as_quat(scalar_first=True))

    def set_root(self, pos=None, rot=None):
        if pos is not None:
            self.data.qpos[self.root_adr : self.root_adr + 3] = pos
        if rot is not None:
            self.data.qpos[self.root_adr + 3 : self.root_adr + 7] = rot.as_quat(scalar_first=True)
        self.mj.mj_kinematics(self.model, self.data)

    def reset_pose(self):
        """Return all joints to the rest pose (call before setting a new pose, so legs and arms of the previous pose do not linger)."""
        self.jio.reset()
        self._pose_hooks()

    def set_pose(self, pose):
        """pose: {bone name: (angles about x, y, z in degrees)}; a symmetric bone can be written 'upperleg01' for both sides."""
        for name, e in pose.items():
            names = [name] if name in self.labels else [name + ".L", name + ".R"]
            for n in names:
                ee = list(e)
                if n.endswith(".R") and name not in self.labels:
                    ee[1], ee[2] = -ee[1], -ee[2]  # mirror
                self.set_joint(n, R.from_euler("xyz", ee, degrees=True))
        self.mj.mj_kinematics(self.model, self.data)
        self._pose_hooks()

    def _pose_hooks(self):
        """What other parts must follow once a pose is set (joints.register_pose_hook, e.g. clavicle and scapula follow the upper
        arm), then kinematics."""
        from . import joints

        joints.run_pose_hooks(self.jio)
        self.mj.mj_kinematics(self.model, self.data)

    def world_rot(self, name):
        return R.from_quat(self.data.xquat[self.bid(name)], scalar_first=True)

    def world_pos(self, name):
        return self.data.xpos[self.bid(name)].copy()

    def lowest_point(self, names=None):
        z = []
        for n, gid in zip(self.capsules, self.cap_ids):
            if names is None or n.startswith(tuple(names)):
                a, b, r = self.capsules[n]
                Rm, p = self.data.xmat[self.bid(n)].reshape(3, 3), self.world_pos(n)
                h = self.heads[self.idx(n)]
                z += [(Rm @ (a - h) + p)[2] - r, (Rm @ (b - h) + p)[2] - r]
        return min(z)

    def rest_on(self, height, names=None):
        """Raise or lower the whole person so that the lowest point of the given parts sits at the given height."""
        p = self.data.qpos[self.root_adr : self.root_adr + 3].copy()
        p[2] += height - self.lowest_point(names)
        self.set_root(pos=p)

    def parent_rot(self, name):
        return self.world_rot(self.labels[self.parent[self.idx(name)]])

    def aim(self, bone, child, direction):
        """Rotate bone so that the segment bone->child points along the world direction direction."""
        v0 = self.heads[self.idx(child)] - self.heads[self.idx(bone)]
        Wp = self.parent_rot(bone)
        # single-axis joints: solve the direction only (axes that do not change it, such as forearm rotation, stay), clamped to the range
        if self.jio.kind(bone) == "hinge":
            err = self.jio.aim(bone, v0, Wp.inv().apply(np.asarray(direction, float)))
            self.mj.mj_kinematics(self.model, self.data)
            return err
        self.set_joint(bone, Wp.inv() * _arc(Wp.apply(v0), np.asarray(direction, float)) * Wp)
        self.mj.mj_kinematics(self.model, self.data)

    def arms(self, upper=(0.12, -0.05, -1), fore=(0.03, -0.3, -1), sides="LR", frame=None):
        """Put the arms in the given directions (relative to the body's orientation; x is outward). Default: hanging naturally."""
        Wb = self.world_rot("spine01") if frame is None else frame
        # clavicle and scapula follow the upper arm (pose hook); align again once the shoulder has moved
        for _ in range(4):
            for s in sides:
                sx = 1 if s == "L" else -1
                self.aim(f"upperarm01.{s}", f"lowerarm01.{s}", Wb.apply([sx * upper[0], upper[1], upper[2]]))
                self.aim(f"lowerarm01.{s}", f"wrist.{s}", Wb.apply([sx * fore[0], fore[1], fore[2]]))
            self._pose_hooks()

    def arm_length(self, side):
        s, e, w = (self.heads[self.idx(f"{b}.{side}")] for b in ("upperarm01", "lowerarm01", "wrist"))
        return np.linalg.norm(e - s), np.linalg.norm(w - e)

    def reach(self, side, target, pole=(0, 0.3, -1)):
        """Two-segment arm inverse kinematics (single-axis elbow, two_bone_hinge) bringing the wrist to target. If out of reach the
        arm points straight at the target and False is returned."""
        wr = f"wrist.{side}"
        # alternate a few times with the clavicle and scapula coupling (pose hook): when the shoulder moves the wrist drifts
        for _ in range(6):
            res = self._reach_hinge(side, target, pole)
            self._pose_hooks()
            if np.linalg.norm(self.world_pos(wr) - np.asarray(target, float)) < 2e-4 or not res[0]:
                break
        return res

    def _reach_hinge(self, side, target, pole):
        """Single-axis elbow version of reach() (see two_bone_hinge)."""
        return self.two_bone_hinge(f"upperarm01.{side}", f"lowerarm01.{side}", f"wrist.{side}", target, pole)

    def two_bone_hinge(self, up, lo, wr, target, pole, stretch=1.0):
        """Two-segment inverse solution where the middle joint (lo, elbow or knee) is a single-axis joint: lo's first axis
        (flexion-extension) is solved in one dimension for the distance from the head of up to the head of wr (its other axes, such
        as forearm rotation, stay); then up is rotated as a whole so that wr reaches target with lo toward the pole side.
        Returns (reachable, distance - farthest reach)."""
        from . import joints

        io = self.jio
        e = io.bones[lo]
        U = self.heads[self.idx(lo)] - self.heads[self.idx(up)]  # upper arm body frame (aligned with the world at rest)
        F0 = self.heads[self.idx(wr)] - self.heads[self.idx(lo)]
        x = self.data.qpos[e["qidx"]].copy()
        lo_f, hi_f = e["ranges"][0]

        def wrist_local(f):
            xx = x.copy()
            xx[0] = f
            return U + joints.qrot(joints.quat_of(e["axes"], e["refs"], xx), F0)

        grid = np.linspace(lo_f, hi_f, 181)
        dist_of = np.array([np.linalg.norm(wrist_local(f)) for f in grid])
        s = self.world_pos(up)
        d_vec = np.asarray(target, float) - s
        dist = float(np.linalg.norm(d_vec))
        k0 = int(np.argmax(dist_of))
        ok = dist <= dist_of[k0] * stretch
        if not ok:
            f = grid[k0]
        else:
            # from the farthest end the distance shrinks monotonically in the flexion direction
            g, dd = grid[k0:], dist_of[k0:]
            dd_c = np.clip(dist, dd.min(), dd.max())
            f = float(np.interp(-dd_c, -dd, g))
            for _ in range(30):  # secant refinement
                r = np.linalg.norm(wrist_local(f)) - dist
                h_ = 1e-6
                dr = (np.linalg.norm(wrist_local(f + h_)) - np.linalg.norm(wrist_local(f - h_))) / (2 * h_)
                if abs(dr) < 1e-12:
                    break
                f = float(np.clip(f - r / dr, lo_f, hi_f))
                if abs(r) < 1e-9:
                    break
        x[0] = f
        self.data.qpos[e["qidx"]] = x
        v = wrist_local(f)
        ax = d_vec / max(dist, 1e-12)
        Wp = self.parent_rot(up)
        Wc = self.world_rot(up)
        # upper arm (local -> world): from the current orientation, the smallest rotation that aims shoulder-to-wrist at the target
        Wu0 = _arc(Wc.apply(v), ax) * Wc
        # Then rotate by phi about the shoulder-wrist line: with the elbow clearly flexed, put the elbow toward the pole side; near
        # full extension the pole is meaningless (the elbow's side is barely visible), so take the smallest rotation.
        # The range of motion of up itself must hold: degrees beyond it are penalized heavily.
        p = np.asarray(pole, float)
        p = p - (p @ ax) * ax
        # The pole weight follows the flexion angle (first axis, anatomical angle): ignored below 15 deg, fully applied above 30 deg.
        # It cannot be judged by how far the elbow is from the shoulder-wrist line: with the carrying angle a straight elbow already
        # sits about 2 cm inside that line, a direction set by upper arm rotation, and forcing it to the pole twists the upper arm by
        # more than 60 deg (measured on the lying opening).
        flex_deg = float(np.degrees(f))  # qpos is the anatomical angle
        w_pole = float(np.clip((flex_deg - 15.0) / 15.0, 0.0, 1.0)) if np.linalg.norm(p) > 1e-9 else 0.0
        best = None
        xprev = None
        # once around starting at 0 (continuous, so each solve can start from the previous one along phi)
        for phi in np.radians(np.r_[np.arange(0.0, 180.0, 5.0), np.arange(-180.0, 0.0, 5.0)]):
            Wu = R.from_rotvec(ax * phi) * Wu0
            cost = 0.02 * abs(np.degrees(phi))
            if w_pole > 0:
                el = Wu.apply(U)
                e1 = el - (el @ ax) * ax
                cost += w_pole * float(
                    np.degrees(np.arccos(np.clip(e1 @ p / max(np.linalg.norm(e1) * np.linalg.norm(p), 1e-12), -1, 1)))
                )
            # glenohumeral (three axes): its own range (swept continuously along phi, the previous solution as initial value)
            if io.kind(up) == "hinge":
                eu = io.bones[up]
                xu, _ = io.angles_from_quat(
                    up,
                    (Wp.inv() * Wu).as_quat(scalar_first=True),
                    init=xprev if xprev is not None else self.data.qpos[eu["qidx"]],
                    fast=xprev is not None,
                )
                xprev = xu
                cost += 10.0 * float(
                    np.degrees(np.sum(np.maximum(0, eu["ranges"][:, 0] - xu) + np.maximum(0, xu - eu["ranges"][:, 1])))
                )
            if best is None or cost < best[0]:
                best = (cost, phi)
        phi = best[1]
        # refine the pole alignment near the grid point (when within range)
        if w_pole > 0:
            el = (R.from_rotvec(ax * phi) * Wu0).apply(U)
            e1 = el - (el @ ax) * ax
            dphi = np.arctan2(np.cross(e1, p) @ ax, e1 @ p)
            if abs(dphi) < np.radians(5.0):
                phi = phi + dphi
        Wu = R.from_rotvec(ax * phi) * Wu0
        self.set_joint(up, Wp.inv() * Wu)
        self.mj.mj_kinematics(self.model, self.data)
        return bool(ok), float(dist - dist_of[k0])

    def min_distance(self, geom_ids, cutoff=5.0):
        """Minimum distance from the body capsules to a set of geoms (pure geometry). Returns (distance, body part, other geom name)."""
        best = (cutoff, None, None)
        fromto = np.zeros(6)
        for n, cid in zip(self.capsules, self.cap_ids):
            for g in geom_ids:
                dd = self.mj.mj_geomDistance(self.model, self.data, cid, g, best[0], fromto)
                if dd < best[0]:
                    best = (dd, n, self.mj.mj_id2name(self.model, self.mj.mjtObj.mjOBJ_GEOM, g) or f"geom{g}")
        return best


def _arc(v0, v1):
    v0, v1 = v0 / np.linalg.norm(v0), v1 / np.linalg.norm(v1)
    c = np.cross(v0, v1)
    n = np.linalg.norm(c)
    if n < 1e-9:
        return R.identity()
    return R.from_rotvec(c / n * np.arctan2(n, v0 @ v1))


# Preset poses (degrees). About x: parts above the joint (spine, neck) flex forward for positive values; parts below the joint (legs)
# lift forward for negative values.
STOOP = {
    "spine05": (8, 0, 0),
    "spine03": (12, 0, 0),
    "spine01": (12, 0, 0),
    "neck01": (-16, 0, 0),
    "upperleg01": (-10, 0, 0),
    "lowerleg01": (16, 0, 0),
    "foot": (-6, 0, 0),
}
SIT = {
    "spine05": (4, 0, 0),
    "spine03": (8, 0, 0),
    "spine01": (8, 0, 0),
    "neck01": (-10, 0, 0),
    "upperleg01": (-86, 0, 0),
    "lowerleg01": (88, 0, 0),
}
LIE = {"neck01": (8, 0, 0)}
FALLEN = {
    "spine03": (15, 0, 12),
    "upperleg01.L": (-70, 0, 0),
    "lowerleg01.L": (95, 0, 0),
    "upperleg01.R": (-20, 0, 0),
    "lowerleg01.R": (30, 0, 0),
    "neck01": (0, 0, 20),
}
REACH_UP = {
    "spine05": (2, 0, 0),
    "spine03": (3, 0, 0),
    "spine01": (3, 0, 0),
    "neck01": (-28, 0, 0),
    "upperleg01": (-4, 0, 0),
    "lowerleg01": (6, 0, 0),
    "foot": (-2, 0, 0),
}
