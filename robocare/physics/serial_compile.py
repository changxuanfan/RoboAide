"""Compile local specs without spawning a mesh pool in single-thread workers."""

import os


def wanted(env=None):
    n = (os.environ if env is None else env).get("OMP_NUM_THREADS")
    return n is not None and n.strip() == "1"


def compile_spec(spec):
    """Respect the worker budget without modifying MuJoCo or other callers' specs."""
    if not wanted() or not spec.compiler.usethread:
        return spec.compile()
    spec.compiler.usethread = False
    try:
        return spec.compile()
    finally:
        spec.compiler.usethread = True
