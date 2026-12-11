"""pytest configuration: the single test runner of the repository.

    pip install -e ".[dev]"
    pytest                         # everything except the render tests (need Blender's bpy and a GPU) and the stress tests
    pytest -n 16                   # in 16 processes (pytest-xdist; tests that share a folder or a port stay in one process)
    pytest -m "unit or system"     # the fast part: no scene tests
    pytest tests/unit/harness      # one folder
    pytest -m render               # the render tests
    pytest -m stress               # the drop / stress tests (long)

Most test files are scripts: each runs as its own process (python <file> [args]) and prints PASS / FAIL lines; it passes when it
exits 0 and prints no FAIL line. Files with test_* functions are ordinary pytest modules. A script that is run once per argument
(a task, a robot, a part) is listed in VARIANTS below. Markers come from the folder: unit, scene, system, stress; render for
tests/unit/render (bpy and a GPU).
Every test writes only under the system's temporary folder (tempfile.gettempdir()).
"""
import ast
import os
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TESTS = os.path.join(ROOT, "tests")
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
SCRIPT_TIMEOUT_S = 3600
# what the run time derives for itself (roboaide.paths.USER_CACHE) goes to a temporary folder shared by the tests, not ~/.cache
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "roboaide-test-cache"))


def _s01_tasks():
    return sorted(os.listdir(os.path.join(ROOT, "benchmark", "s01", "tasks")))


ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
# script (relative to tests/) -> the argument lists it runs with, one test each
VARIANTS = {
    # the room at rest, one opening for each of the resident's postures
    "unit/physics/test_rest.py": [[t] for t in ("asleep-tv-ac-ceiling", "fetch-cup-right-hand", "walk-to-window-folded-walker",
                                                "find-glasses-empty-case", "wheelchair-out-the-door")],
    "unit/resident/test_household.py": [["members"], ["three", "backend"]] + [[f"openings:{k}/8"] for k in range(8)],
    "unit/resident/test_opening_overlap.py": [[t] for t in _s01_tasks()],      # nothing sunk in or moving at a task's opening
    "unit/robots/test_tool_layer.py": [[r] for r in ROBOTS],                    # every tool of each robot, in the whole room
    "unit/robots/test_resume_in_room.py": [[r] for r in ROBOTS],                # kill the simulation, resume, compare
}
FOLDER_MARKS = {"unit": "unit", "scenes": "scene", "system": "system", "stress": "stress"}
# Known failures, each with its reason; they run and are reported as xfail (an unexpected pass is reported too).
KNOWN_FAILURES = {}
# Scripts that need an argument no default can supply: skipped, with how to run them.
NEEDS_ARGS = {}


def _group(rel, args):
    """Tests that share a folder or a port run in one process under pytest-xdist (--dist loadgroup)."""
    parts = rel.split("/")
    if parts[0] == "system" or parts[:2] == ["unit", "harness"]:
        return "/".join(parts[:2])
    if parts[:2] == ["unit", "robots"]:
        name = parts[2][5:-3] if parts[2].startswith("test_") else parts[2]
        if args:
            return None
        robot = next((r for r in ROBOTS if name.startswith(r)), "shared")
        return "robots/" + robot
    return None


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    if getattr(config.option, "dist", None) == "load":          # -n N: keep the groups below together
        config.option.dist = "loadgroup"
    for name, doc in (("unit", "engine and harness tests"), ("scene", "tests of one scene of the benchmark"),
                      ("system", "repository-wide checks (layering, public tree, clean checkout, visibility)"),
                      ("stress", "drop and stress tests (long)"), ("render", "needs Blender's bpy module and a GPU"),
                      ("slow", "takes more than a few minutes")):
        config.addinivalue_line("markers", f"{name}: {doc}")


def _is_script(path):
    """A test file without test_* functions: it runs as a script."""
    try:
        tree = ast.parse(open(path, encoding="utf-8").read())
    except SyntaxError:
        return True
    return not any(isinstance(n, ast.FunctionDef) and n.name.startswith("test_") for n in tree.body)


def _marks(rel):
    parts = rel.split("/")
    if parts[:2] == ["unit", "render"]:
        return ["render"]                                      # not "unit": -m "unit or system" stays the fast part
    return [FOLDER_MARKS[parts[0]]] if parts[0] in FOLDER_MARKS else []


@pytest.hookimpl(tryfirst=True)
def pytest_pycollect_makemodule(module_path, parent):
    """A script is collected as one test per argument list instead of being imported."""
    if _is_script(str(module_path)):
        return ScriptFile.from_parent(parent, path=module_path)
    return None


def pytest_collection_modifyitems(config, items):
    for item in items:
        rel = os.path.relpath(str(item.path), TESTS).replace(os.sep, "/")
        for m in _marks(rel):
            item.add_marker(getattr(pytest.mark, m))
        group = _group(rel, getattr(item, "args", None))
        if group:
            item.add_marker(pytest.mark.xdist_group(group))
        if rel in NEEDS_ARGS:
            item.add_marker(pytest.mark.skip(reason=NEEDS_ARGS[rel]))
        if rel in KNOWN_FAILURES:
            item.add_marker(pytest.mark.xfail(reason=KNOWN_FAILURES[rel], strict=False))


class ScriptFile(pytest.File):
    def collect(self):
        rel = os.path.relpath(str(self.path), TESTS).replace(os.sep, "/")
        for args in VARIANTS.get(rel, [[]]):
            yield ScriptItem.from_parent(self, name="script" + ("[" + " ".join(args) + "]" if args else ""), args=args)


class ScriptFailed(Exception):
    pass


class ScriptItem(pytest.Item):
    def __init__(self, *, args, **kw):
        super().__init__(**kw)
        self.args = args

    def runtest(self):
        env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"),
                   PYTHONPATH=ROOT + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else ""))
        env.update({k: "1" for k in THREAD_ENV})        # one numeric thread per script: parallelism comes from running scripts side by side
        r = subprocess.run([sys.executable, str(self.path), *self.args], cwd=ROOT, env=env, capture_output=True, text=True,
                           timeout=SCRIPT_TIMEOUT_S)
        lines = (r.stdout + r.stderr).splitlines()
        failed = [line for line in lines if line.startswith(("FAIL ", "FAIL\t", "[FAIL]"))]
        if r.returncode != 0 or failed:
            raise ScriptFailed("\n".join(failed[:40] + [f"exit code {r.returncode}"] + lines[-30:]))

    def repr_failure(self, excinfo):
        if isinstance(excinfo.value, ScriptFailed):
            return str(excinfo.value)
        return super().repr_failure(excinfo)

    def reportinfo(self):
        return self.path, 0, f"{os.path.relpath(str(self.path), ROOT)} {' '.join(self.args)}".strip()
