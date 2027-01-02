"""Enforce import boundaries and the list of static environment settings.

The engine cannot import benchmark scenes. The agent and offline Python worker
have narrower dependencies. Dynamic names such as provider key variables are
checked separately at runtime.
"""

import ast
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOPS = ("robocare", "benchmark", "tests", "tools", "accelerators")
ALLOWED = {}  # (file, imported module): reason. No exceptions.
STANDARD = ("MUJOCO_GL", "CUDA_VISIBLE_DEVICES", "PYTHONPATH", "XDG_CACHE_HOME", "ANNY_ROOT_DIR", "OMP_NUM_THREADS")
INTERNAL = (
    "ROBOCARE_SOCKET",
    "ROBOCARE_PIXELS",
    "ROBOCARE_FRAME_DIR",  # private, per-process frame exchange directory passed to RoboCareRenderer
    "ROBOCARE_SHADER_READY",  # parent-issued completion signal for the first editor on this host
    "ROBOCARE_CANARY_SECRET",  # a value planted in the harness's own environment: the sandbox check proves the model's side cannot read it
    "ROBOCARE_TEST_DIE_AFTER_CALL",  # a test tells the simulation process it starts to die after some calls (kill and resume)
    "ROBOCARE_BATCH_LIBRARIES",  # batch-owned temporary directory for development render libraries
    "ROBOCARE_CORES",
    "ROBOT_DIR",  # Worker receives only the assigned standalone mechanism.
)  # run --cores N hands the count to the batch's worker processes (robocare/cores.py ENV)


def environment_names(tree):
    """Static keys used in environment lookups, including module constants."""
    constants = {
        n.targets[0].id: n.value
        for n in tree.body
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)
    }

    def environ(node):
        if isinstance(node, ast.IfExp):
            return environ(node.body) or environ(node.orelse)
        if isinstance(node, ast.Name):
            return node.id == "environ"
        return (
            isinstance(node, ast.Attribute)
            and node.attr == "environ"
            and isinstance(node.value, ast.Name)
            and node.value.id == "os"
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and environ(node.value):
            key = node.slice
        elif isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute):
            obj, method = node.func.value, node.func.attr
            if not (
                (method == "getenv" and isinstance(obj, ast.Name) and obj.id == "os")
                or (method in ("get", "setdefault", "pop") and environ(obj))
            ):
                continue
            key = node.args[0]
        elif (
            isinstance(node, ast.Compare)
            and isinstance(node.ops[0], (ast.In, ast.NotIn))
            and environ(node.comparators[0])
        ):
            key = node.left
        else:
            continue
        if isinstance(key, ast.Name):
            key = constants.get(key.id)
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            yield node.lineno, key.value


def modname(p):
    m = p[:-3].replace("/", ".")
    return m[:-9] if m.endswith(".__init__") else m


def imports(path, tree):
    """(line, absolute dotted name) of every import of project code in a file."""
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
                parts = parts[: len(parts) - (n.level - 1)]
                base = ".".join(parts + ([n.module] if n.module else []))
            if base.split(".")[0] in TOPS:
                for a in n.names:
                    yield n.lineno, base + "." + a.name


def rule(path):
    """The top-level names this file may import from, and a narrower predicate for the two jailed folders."""
    if path.startswith("robocare/harness/agent/"):
        return lambda m: (
            m.startswith("robocare.harness.agent.")
            or m
            in (
                "robocare.harness.RPC_VERSION",
                "robocare.harness.VERSION",
            )
        )
    if path in ("robocare/harness/run_code/worker.py", "robocare/harness/run_code/landlock.py"):
        return lambda m: False
    if path.startswith("robocare/"):
        return lambda m: m.startswith("robocare.")
    if path.startswith("benchmark/"):
        return lambda m: m.startswith(("robocare.", "benchmark."))
    if path.startswith("tests/"):
        return lambda m: m.split(".")[0] in ("robocare", "benchmark", "tests", "tools")
    return None


def source_files():
    """Check the actual Python sources, including an unpacked archive without Git metadata."""

    def fail(error):
        raise error

    files = []
    for top in ("robocare", "benchmark", "tests"):
        base = os.path.join(ROOT, "src") if top == "robocare" else ROOT
        start = len(files)
        for folder, dirs, names in os.walk(os.path.join(base, top), onerror=fail):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for name in names:
                if name.endswith(".py"):
                    files.append(os.path.relpath(os.path.join(folder, name), base).replace(os.sep, "/"))
        if len(files) == start:
            raise RuntimeError(f"No Python sources found under {top}/")
    return sorted(files)


def main():
    files = source_files()
    bad = []
    env_bad, names = [], set()
    for f in files:
        ok = rule(f)
        tree = ast.parse(
            Path(ROOT, "src" if f.startswith("robocare/") else "", f).read_text(encoding="utf-8"), filename=f
        )
        for line, mod in imports(f, tree):
            if not ok(mod) and not any(f == af and (mod == am or mod.startswith(am + ".")) for af, am in ALLOWED):
                bad.append(f"{f}:{line}: imports {mod}")
        if f.startswith(("robocare/", "benchmark/")):
            for line, name in environment_names(tree):
                names.add(name)
                if name not in STANDARD + INTERNAL:
                    env_bad.append(f"{f}:{line}: reads the environment variable {name}")
    for b in bad:
        print("FAIL  " + b)
    print(
        ("FAIL" if bad else "PASS")
        + f"  layering: {len(files)} Python files, {len(bad)} imports break the rule, {len(ALLOWED)} listed exceptions"
    )
    for b in env_bad:
        print("FAIL  " + b)
    print(
        ("FAIL" if env_bad else "PASS") + f"  the engine and the benchmark name {len(names)} environment variables, "
        f"{len(env_bad)} of them neither another software's standard nor a value passed between our own processes  [{sorted(names)}]"
    )
    return 1 if bad or env_bad else 0


def test_static_environment_reads():
    source = """
KEY = "BATCH_DIR"
os.environ.get(KEY)
"CUSTOM_ROOT" in os.environ
(os.environ if env is None else env).get("THREADS")
os.getenv("GPU")
os.environ[dynamic_name]
"""
    assert dict(environment_names(ast.parse(source))) == {3: "BATCH_DIR", 4: "CUSTOM_ROOT", 5: "THREADS", 6: "GPU"}


def test_tool_imports():
    assert rule("tests/test_preview.py")("tools.motion_preview")
    assert not rule("robocare/render/export.py")("tools.motion_preview")
    assert not rule("benchmark/common.py")("accelerators.install")


def test_layering():
    assert main() == 0


if __name__ == "__main__":
    sys.exit(main())
