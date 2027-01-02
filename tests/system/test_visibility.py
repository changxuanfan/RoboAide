"""Check which instructions, files and package markers the agent can read.

Only public task fields and the named public manual enter the task payload.
Scene setup, task IDs and review guidance stay on the simulator side.
"""

import json
import os
import re
import sys
from pathlib import Path

from robocare import catalog
from robocare.harness.agent import jail
from robocare.harness.task import Task, find_tasks
from tests.helpers import Check

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))


def cjk(text):
    return len(re.findall(r"[\u3400-\u9fff\uff00-\uffef\u3000-\u303f]", text))


def visibility_checks():
    check = Check("what the model may see")
    ok = check.ok

    # 1. What the agent process may read inside the repository
    roots, files, _system = jail.read_roots()
    # Only exempt the active interpreter and its packages. A lookalike directory
    # such as ".venv-backup" must still fail this check.
    runtimes = [Path(p).resolve() for p in (sys.prefix, sys.base_prefix)]
    local = [
        p
        for p in runtimes
        if p.is_relative_to(ROOT)
        and (
            p.relative_to(ROOT).parts[:2] in ((".runtime", "python"), (".runtime", "venv"))
            or p.name in (".venv-tests", ".venv", "venv")
        )
    ]
    inside = [
        os.path.realpath(p) for p in roots + files if not any(Path(p).resolve().is_relative_to(env) for env in local)
    ]
    inside = [p for p in inside if p.startswith(ROOT + os.sep)]
    agent_dir = os.path.join(ROOT, "robocare", "harness", "agent") + os.sep
    markers = {
        os.path.join(ROOT, "robocare", "__init__.py"),
        os.path.join(ROOT, "robocare", "harness", "__init__.py"),
    }
    odd = [
        os.path.relpath(p, ROOT)
        for p in inside
        if not (p.startswith(agent_dir) or p in markers or os.path.basename(p).startswith("public"))
    ]
    ok(
        "the agent process may read, inside the repository, only its own folder, two package markers and files named public*",
        not odd,
        str(odd),
    )
    ok(
        "the shared public text is on the agent's read list",
        os.path.join(ROOT, "benchmark", "public.md") in [os.path.realpath(p) for p in roots],
    )
    for marker in sorted(markers):
        body = [
            l
            for l in Path(marker).read_text(encoding="utf-8").split("\n")
            if l.strip() and not l.lstrip().startswith(("#", '"""', "'''"))
        ]
        code = [l for l in body if re.match(r"\s*(import|from)\s", l)]
        ok(
            f"the package marker {os.path.relpath(marker, ROOT)} imports nothing (the agent process executes it)",
            not code,
            str(code),
        )

    # 2. Task folders: file names, and what is sent to the model
    task_dirs = find_tasks(os.path.join(ROOT, "benchmark")) + find_tasks(
        os.path.join(ROOT, "tests", "scenes", "toy", "tasks")
    )
    ok("there are tasks to check", len(task_dirs) >= 12, str(len(task_dirs)))
    bad_names, leaks, manuals = [], [], []
    for td in task_dirs:
        for f in sorted(os.listdir(td)):
            if not f.startswith("public") and f not in ("private.yaml", "synthetic.yaml"):
                bad_names.append(os.path.relpath(os.path.join(td, f), ROOT))
        t = Task(td)
        payload = json.dumps(t.public_payload(), ensure_ascii=False)
        name = os.path.basename(td)
        for secret, what in (
            (name, "the task folder name"),
            (str(t.id), "the task id"),
            (f'"{t.meta.get("class")}"', "the task class"),
        ):
            if secret and secret in payload:
                leaks.append(f"{name}: {what}")
        if "task_id" in payload or "task_class" in payload:
            leaks.append(f"{name}: a task_id / task_class field")
        m = t.public.get("manual")
        if m and not os.path.basename(m).startswith("public"):
            manuals.append(f"{name}: {m}")
    ok("a task folder holds only public* files, private.yaml and synthetic.yaml", not bad_names, str(bad_names))
    ok("what is sent to the model about a task names neither the task nor its class", not leaks, str(leaks))
    ok("a manual a task shows to the model is a public* file", not manuals, str(manuals))

    # 3. The texts a model reads are English
    n_shared = cjk(Path(ROOT, "benchmark", "public.md").read_text(encoding="utf-8"))
    n_tasks = sum(
        cjk(Path(td, f).read_text(encoding="utf-8"))
        for td in task_dirs
        if "/benchmark/" in td
        for f in os.listdir(td)
        if f.startswith("public")
    )
    ok(
        "the shared texts and the tasks' public files hold no Chinese, Japanese or full-width characters",
        n_shared == 0 and n_tasks == 0,
        dict(shared=n_shared, tasks=n_tasks),
    )
    return check


def test_review_guides_cover_every_request_in_english():
    for number in range(1, 7):
        guide = catalog.ROOT / f"s{number:02}" / "review.md"
        text = guide.read_text(encoding="utf-8")
        assert cjk(text) == 0, guide
        expected = [key for key, _ in catalog.services() if int(key[1:3]) == number]
        sections = re.split(r"^## +([SH]\d{2}-\d{2})[ \t]*$", text, flags=re.MULTILINE)
        assert sorted(sections[1::2]) == sorted(expected), guide
        for key, content in zip(sections[1::2], sections[2::2], strict=True):
            assert content.strip(), key


def test_visibility():
    check = visibility_checks()
    assert check.fail == 0


if __name__ == "__main__":
    visibility_checks().done()
