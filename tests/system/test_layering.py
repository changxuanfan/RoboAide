"""Rule 1 of the repository layout: who may import whom.

    roboaide/   (the engine)       imports nothing from benchmark/, workshop/, tests/
    benchmark/    (scenes and tasks) imports roboaide only
    tests/        (public tests)     imports roboaide, benchmark and tests only
    roboaide/harness/agent/        (the only engine code the model-side process may read) imports nothing of the engine outside itself,
                                     except the package marker roboaide.harness
    roboaide/harness/run_code/{worker, landlock, egress_proxy}.py   (they run inside the code sandbox) import nothing of the engine at all

Rule 2: the engine and the benchmark take no option from the environment. What a user or a machine sets is in the batch file (and in
the scene options made from it) and is written into every episode's record, so that two runs with the same record ran the same way.
An environment variable may be read by name only when it is a standard of something else (MUJOCO_GL, CUDA_VISIBLE_DEVICES, XDG_CACHE_HOME,
PYTHONPATH) or a value our own processes hand to each other (INTERNAL below). API keys are read through the name the batch file
gives, never by a name written in the code.

    PYTHONPATH=. .venv/bin/python tests/system/test_layering.py            exits 1 and lists what breaks a rule
Known exceptions are listed in ALLOWED with the reason; the list should only shrink.
"""
import ast
import os
import re
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOPS = ("roboaide", "benchmark", "workshop", "tests")
ALLOWED = {}          # (file, imported module): reason. No exceptions.
STANDARD = ("MUJOCO_GL", "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "XDG_CACHE_HOME")      # other software's variables (XDG: the user cache folder)
INTERNAL = ("RA_SOCKET", "RA_PIXELS", "RA_TEST",  # private, per-process frame exchange directory passed to RaFrame
            "ROBOAIDE_CANARY_SECRET",             # a value planted in the harness's own environment: the sandbox check proves the model's side cannot read it
            "ROBOAIDE_TEST_DIE_AFTER_CALL",       # a test tells the simulation process it starts to die after some calls (kill and resume)
            "ROBOAIDE_CORES")                     # run --cores N hands the count to the batch's worker processes (roboaide/cores.py ENV)
ENV_NAME = re.compile(r"""(?:os\.environ(?:\.get|\.setdefault|\.pop)?\s*[\[(]|os\.getenv\(|\b(?:CANARY_)?ENV\s*=)\s*["']([A-Za-z0-9_]+)["']""")


def modname(p):
    m = p[:-3].replace("/", ".")
    return m[:-9] if m.endswith(".__init__") else m


def imports(path):
    """(line, absolute dotted name) of every import of project code in a file."""
    tree = ast.parse(Path(ROOT, path).read_text(encoding="utf-8"))
    me = modname(path)
    pkg = me if path.endswith("__init__.py") else me.rsplit(".", 1)[0]
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[0] in TOPS:
                    yield n.lineno, a.name
        elif isinstance(n, ast.ImportFrom):
            base = n.module or ""
            if n.level:
                parts = pkg.split(".")
                parts = parts[:len(parts) - (n.level - 1)]
                base = ".".join(parts + ([n.module] if n.module else []))
            if base.split(".")[0] in TOPS:
                for a in n.names:
                    yield n.lineno, base + "." + a.name


def rule(path):
    """The top-level names this file may import from, and a narrower predicate for the two jailed folders."""
    if path.startswith("roboaide/harness/agent/"):
        return lambda m: m.startswith("roboaide.harness.agent.") or m in ("roboaide.harness.RPC_VERSION", "roboaide.harness.VERSION")
    if path in ("roboaide/harness/run_code/worker.py", "roboaide/harness/run_code/landlock.py", "roboaide/harness/run_code/egress_proxy.py"):
        return lambda m: False
    if path.startswith("roboaide/"):
        return lambda m: m.startswith("roboaide.")
    if path.startswith("benchmark/"):
        return lambda m: m.startswith(("roboaide.", "benchmark."))
    if path.startswith("tests/"):
        return lambda m: m.startswith(("roboaide.", "benchmark.", "tests."))
    return None


def source_files():
    """Check the actual Python sources, including an unpacked archive without Git metadata."""
    def fail(error):
        raise error

    files = []
    for top in ("roboaide", "benchmark", "tests"):
        start = len(files)
        for folder, dirs, names in os.walk(os.path.join(ROOT, top), onerror=fail):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in names:
                if name.endswith(".py"):
                    files.append(os.path.relpath(os.path.join(folder, name), ROOT).replace(os.sep, "/"))
        if len(files) == start:
            raise RuntimeError(f"No Python sources found under {top}/")
    return sorted(files)


def main():
    files = source_files()
    bad = []
    for f in files:
        ok = rule(f)
        for line, mod in imports(f):
            if not ok(mod) and not any(f == af and (mod == am or mod.startswith(am + ".")) for af, am in ALLOWED):
                bad.append(f"{f}:{line}: imports {mod}")
    for b in bad:
        print("FAIL  " + b)
    print(("FAIL" if bad else "PASS") + f"  layering: {len(files)} Python files, {len(bad)} imports break the rule, {len(ALLOWED)} listed exceptions")
    env_bad, names = [], set()
    for f in files:
        if f.startswith(("roboaide/", "benchmark/")):
            for k, line in enumerate(Path(ROOT, f).read_text(encoding="utf-8").splitlines(), 1):
                for name in ENV_NAME.findall(line):
                    names.add(name)
                    if name not in STANDARD + INTERNAL:
                        env_bad.append(f"{f}:{k}: reads the environment variable {name}")
    for b in env_bad:
        print("FAIL  " + b)
    print(("FAIL" if env_bad else "PASS") + f"  no option comes from the environment: the engine and the benchmark name {len(names)} environment variables, "
          f"{len(env_bad)} of them neither another software's standard nor a value passed between our own processes  [{sorted(names)}]")
    return 1 if bad or env_bad else 0


def test_layering():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
