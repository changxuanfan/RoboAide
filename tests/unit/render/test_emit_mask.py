"""Emission masks of lamp glows (roboaide/render/blender_worker.py _mask_ramps, used by _emit_mask): a bound the mask does not give is
open. A missing "max" must not become 1e9: 1e9 - 0.01 and 1e9 + 0.01 are the same float32, Cycles' Map Range then returns
0 and a mask written without "max" never glows. Pure Python (the function is read out of the worker, which imports bpy).
Run: PYTHONPATH=. .venv/bin/python tests/unit/render/test_emit_mask.py"""
import ast
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from tests.helpers import Check

src = open(os.path.join(ROOT, "roboaide", "render", "blender_worker.py")).read()
ns = {}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name == "_mask_ramps":
        exec(compile(ast.Module([node], []), "blender_worker", "exec"), ns)
C = Check("emission mask ramps")
C.ok("the worker defines _mask_ramps", "_mask_ramps" in ns)
ramps = ns["_mask_ramps"]


def map_range(v, f0, f1, t0, t1):
    """Cycles' linear Map Range with clamp, in float32; equal From Min and From Max give 0 (as Cycles does)."""
    f0, f1, v = np.float32(f0), np.float32(f1), np.float32(v)
    if f0 == f1:
        return 0.0
    x = float(np.clip((v - f0) / (f1 - f0), 0.0, 1.0))
    return t0 + x * (t1 - t0)


def mask_at(mask, v):
    out = 1.0
    for r in ramps(mask):
        out *= map_range(v, *r)
    return out


C.ok("the old open bound collapses in float32 (why a bound must not be 1e9)", np.float32(1e9 - 0.01) == np.float32(1e9 + 0.01))
lo_only = dict(axis="z", min=1.52)
C.ok("min only: one rising ramp, no ramp for the missing max", [r[2:] for r in ramps(lo_only)] == [(0.0, 1.0)], ramps(lo_only))
C.ok("min only: glows above min (1.60 -> 1), dark below (1.40 -> 0)", mask_at(lo_only, 1.60) == 1.0 and mask_at(lo_only, 1.40) == 0.0,
     (mask_at(lo_only, 1.60), mask_at(lo_only, 1.40)))
hi_only = dict(axis="z", max=0.30)
C.ok("max only: one falling ramp; glows below max, dark above", len(ramps(hi_only)) == 1 and mask_at(hi_only, 0.1) == 1.0 and mask_at(hi_only, 0.5) == 0.0)
both = dict(axis="z", min=1.52, max=1.80, soft=0.02)
C.ok("min and max: a band (1.65 -> 1, 1.40 and 1.90 -> 0)", mask_at(both, 1.65) == 1.0 and mask_at(both, 1.40) == 0.0 and mask_at(both, 1.90) == 0.0)
C.ok("no bound: no ramp (the emission is not masked)", ramps(dict(axis="z")) == [] and mask_at(dict(axis="z"), 5.0) == 1.0)
C.ok("every ramp is well defined in float32 (From Min != From Max)",
     all(np.float32(f0) != np.float32(f1) for m in (lo_only, hi_only, both) for f0, f1, _, _ in ramps(m)))
sys.exit(1 if C.fail else 0)
