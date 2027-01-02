"""Verify request assignments and the published index without writing any files."""

import hashlib
import json
import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare import catalog
from robocare.harness.task import CANARY_PREFIX, Task

# Pin the original (ID, robot) pairs independently of edits to request wording.
ASSIGNMENTS_SHA256 = "eef055b6b0ec685d274ee5d4e1cbf8cefb3d2a8f35df963cd455ebe8281aacfa"


def build_rows():
    rows = []
    canaries = set()
    for key, scene in catalog.services():
        path = catalog.ROOT / scene / "tasks" / key.lower() / "public.yaml"
        body = path.read_bytes()
        task = Task(path.parent, metadata_only=True)
        if task.scene != scene or task.init.get("service") != key:
            raise ValueError(f"{key} has inconsistent scene or service metadata")
        seed = (50000 if scene != "home" else 60000) + 100 * int(key[1:3]) + int(key[-2:])
        if task.rand["base_seed"] != seed:
            raise ValueError(f"{key} should use base seed {seed}")
        markers = {section["canary"] for section in (task.role, task.init, task.rand)}
        if markers & canaries:
            raise ValueError(f"{key} shares a private canary with another request")
        canaries.update(markers)
        # The standalone wheel carries only public.yaml files, including their raw comments.
        if task.public.get("manual") or CANARY_PREFIX.encode() in body or CANARY_PREFIX in json.dumps(task.public):
            raise ValueError(f"{key} must be a self-contained public request without private markers")
        # Only the assignment and opening count come from the private setup.
        rows.append(
            dict(
                id=key,
                robot=task.meta["scene_options"]["robot"],
                scene=scene,
                file=path.relative_to(catalog.ROOT).as_posix(),
                sha256=hashlib.sha256(body).hexdigest(),
                **task.public,
                starts=task.rand["episodes"],
                ordinal=0,
            )
        )
    catalog.validate(rows)
    assignments = "".join(f"{r['id']} {r['robot']}\n" for r in sorted(rows, key=lambda r: r["id"]))
    if hashlib.sha256(assignments.encode()).hexdigest() != ASSIGNMENTS_SHA256:
        raise ValueError("The assigned robots differ from the original request plan")
    return rows


def check():
    rows = build_rows()
    payload = (json.dumps(rows, indent=2, ensure_ascii=False) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    if (catalog.ROOT / "requests.json").read_bytes() != payload or catalog.INDEX_SHA256 != digest:
        raise ValueError("Request index or digest differs from the published catalog")
    print(f"{len(rows)} requests, SHA-256 {digest}")


if __name__ == "__main__":
    check()
