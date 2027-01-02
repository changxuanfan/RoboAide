"""assets/objects_index.json: the generated index of the asset pack's objects. Never edited by hand.

Every object is one self-contained folder, assets/objects/<id>/ (object.json, collision.npz, the look files); its object.json is
the source of truth, including its catalogue entry under "about" (kind, feature, licence as an SPDX id, attribution, source).
The index is made from those folders:

    {"format": "robocare-objects-index/1", "objects": {<id>: {"path": "objects/<id>", "category": <about.kind>,
                                                             "licence": <about.licence>, "sha256": <folder digest>}}}

The folder digest is the sha256 of the lines "<file name>\\t<sha256 of the file>\\n" of every file in the folder, sorted by name.

    python -m robocare.physics.asset_index write [assets dir]     regenerate the index
    python -m robocare.physics.asset_index check [assets dir]     differences between the index and the folders (exit 1 if any)
"""

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from robocare import paths

FORMAT = "robocare-objects-index/1"
INDEX = "objects_index.json"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def folder_digest(obj_dir):
    lines = "".join(
        f"{f}\t{_sha(os.path.join(obj_dir, f))}\n"
        for f in sorted(os.listdir(obj_dir))
        if os.path.isfile(os.path.join(obj_dir, f))
    )
    return hashlib.sha256(lines.encode()).hexdigest()


def entry(assets_dir, oid):
    d = os.path.join(assets_dir, "objects", oid)
    with open(os.path.join(d, "object.json"), encoding="utf-8") as f:
        about = json.load(f).get("about") or {}
    return {
        "path": f"objects/{oid}",
        "category": about.get("kind"),
        "licence": about.get("licence"),
        "sha256": folder_digest(d),
    }


def build(assets_dir, threads=16):
    ids = sorted(
        e
        for e in os.listdir(os.path.join(assets_dir, "objects"))
        if os.path.isdir(os.path.join(assets_dir, "objects", e))
    )
    with ThreadPoolExecutor(threads) as ex:
        rows = list(ex.map(lambda i: entry(assets_dir, i), ids))
    return {"format": FORMAT, "objects": dict(zip(ids, rows))}


def write(assets_dir):
    idx = build(assets_dir)
    tmp = os.path.join(assets_dir, INDEX + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(idx, f, indent=1, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, os.path.join(assets_dir, INDEX))
    return idx


def check(assets_dir):
    """[(object id, problem)]: the index file differs from what build() makes of the folders (missing, extra or changed rows),
    or an object has no licence or category."""
    p = os.path.join(assets_dir, INDEX)
    if not os.path.isfile(p):
        return [(INDEX, "missing")]
    with open(p, encoding="utf-8") as f:
        have = json.load(f)
    want = build(assets_dir)
    out = []
    if have.get("format") != FORMAT:
        out.append((INDEX, f"format {have.get('format')!r}, expected {FORMAT}"))
    H, W = have.get("objects", {}), want["objects"]
    out += [(i, "in the index, no folder") for i in sorted(set(H) - set(W))]
    out += [(i, "folder not in the index") for i in sorted(set(W) - set(H))]
    out += [(i, f"index row differs: {H[i]} != {W[i]}") for i in sorted(set(H) & set(W)) if H[i] != W[i]]
    out += [
        (i, "no licence or category in object.json about")
        for i, r in W.items()
        if not r["licence"] or not r["category"]
    ]
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    root = sys.argv[2] if len(sys.argv) > 2 else paths.ASSETS
    if cmd == "write":
        print(len(write(root)["objects"]), "objects indexed")
    elif cmd == "check":
        bad = check(root)
        for i, why in bad[:50]:
            print(i, why)
        print("index matches the object folders" if not bad else f"{len(bad)} problems")
        sys.exit(1 if bad else 0)
    else:
        sys.exit(__doc__)
