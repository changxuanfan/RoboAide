"""What the public tree may contain. Reads every file of the public folders; builds nothing.

    PYTHONPATH=. .venv/bin/python tests/test_public_tree.py

1. English only. Chinese appears where it is the room's own text (labels, screens, printed lines, the resident's name) and
   nowhere else: the files that hold such text are listed in ROOM_TEXT.
2. No path of a particular machine and no name of the folders that are not published.
3. No name left from before the project was called RoboAide.
4. The files a checkout needs to be usable are there.
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests.helpers import Check                  # noqa: E402

PUBLIC = ("roboaide", "benchmark", "tests", "docs", "pyproject.toml", "README.md", "batch.yaml", "LICENSE", "NOTICE", "CITATION.cff", ".gitignore")
TEXT = (".py", ".md", ".yaml", ".yml", ".json", ".toml", ".cff", ".txt", ".lock", "")
CJK = re.compile(r"[\u3400-\u9fff\u3000-\u303f\uff00-\uffef]|\\u[3-9][0-9a-f]{3}")
ROOM_TEXT = ("roboaide/render/device_screens.py",)          # the one file that holds text shown in the room (units and words on device screens)
PATTERN_FILES = ("tests/test_public_tree.py", "tests/test_visibility.py", "tests/test_assets.py")          # they spell such patterns out to look for them
MACHINE = re.compile(r"(?<![A-Za-z0-9.])/home/[a-z]|/datadisk|/var/tmp/pyenv-[0-9a-f]{6}")
PRIVATE = re.compile(r"\bworkshop/|\bworkshop\.(tools|tests|scripts)\b")
OLD_NAME = re.compile(r"grandrobot|GrandRobot|\bGR_[A-Z]|\bgr_(?!spur\b)[a-z]")
REQUIRED = ("README.md", "LICENSE", "NOTICE", "CITATION.cff", "pyproject.toml", "batch.yaml", "docs/assets.md", "docs/running.md", "docs/tasks.md", "docs/testing.md",
            "roboaide/robots/sources.json", "benchmark/public.md")


def tracked():
    """The files of the public tree, found by walking it: a checkout unpacked from an archive has no Git to ask."""
    out = []
    for top in PUBLIC:
        full = os.path.join(ROOT, top)
        if os.path.isfile(full):
            out.append(top)
        for dp, dn, fn in os.walk(full):
            dn[:] = sorted(d for d in dn if d != "__pycache__" and not d.endswith(".egg-info"))
            out += [os.path.relpath(os.path.join(dp, f), ROOT) for f in sorted(fn) if not f.endswith((".pyc", ".pyo"))]
    return out


def main():
    c = Check("public tree")
    files = tracked()
    chinese, machine, private, old = [], [], [], []
    for f in files:
        if os.path.splitext(f)[1] not in TEXT or os.path.getsize(os.path.join(ROOT, f)) > 30e6:
            continue
        try:
            text = open(os.path.join(ROOT, f), encoding="utf-8").read()
        except UnicodeDecodeError:
            continue
        if f in PATTERN_FILES:
            continue
        if CJK.search(text) and not f.startswith(ROOM_TEXT):
            chinese.append(f)
        for found, pattern in ((machine, MACHINE), (private, PRIVATE), (old, OLD_NAME)):
            m = pattern.search(text)
            if m and not (pattern is PRIVATE and f in ("tests/test_layering.py", "tests/test_clean_checkout.py", "tests/run.py", ".gitignore")):
                found.append((f, text[max(0, m.start() - 30):m.end() + 30].replace("\n", " ")))
    c.ok(f"English only outside the room's own text ({len(files)} files)", not chinese, chinese[:8])
    c.ok("no path of a particular machine", not machine, machine[:5])
    c.ok("no reference to a folder that is not published", not private, private[:5])
    c.ok("no name from before the project was called RoboAide", not old, old[:5])
    missing = [f for f in REQUIRED if not os.path.isfile(os.path.join(ROOT, f))]
    c.ok("the files a checkout needs are there", not missing, missing)
    c.done()


if __name__ == "__main__":
    main()
