"""Fetch only TIAGo's 20 pinned model files from MuJoCo Menagerie. No checkout or controllers."""

import argparse
import hashlib
import json
import os
import re
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "pal_tiago_dual/"
COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"
MODEL = ROOT / "third_party/mujoco_menagerie"


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Direct(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Expected a direct response from the pinned source")


def fetch(check=False):
    source = json.loads((ROOT / "robocare/robots/sources.json").read_bytes())["mujoco_menagerie"]
    require(
        source["url"] == "https://github.com/google-deepmind/mujoco_menagerie" and source["commit"] == COMMIT,
        "Unexpected model source",
    )
    files = {k: v for k, v in source["files"].items() if k.startswith(PREFIX)}
    require(
        len(files) == 20
        and all(
            re.fullmatch(r"pal_tiago_dual/(LICENSE|tiago_dual(_position)?\.xml|assets/[\w-]+/[\w-]+\.stl)", k)
            for k in files
        ),
        "Unexpected inventory",
    )
    require(
        hashlib.sha256((ROOT / "docs/licenses/pal_tiago_dual.txt").read_bytes()).hexdigest()
        == files[PREFIX + "LICENSE"],
        "License differs from the model source",
    )
    opener = urllib.request.build_opener(Direct())
    total = 0
    limit = 32 << 20
    for key, digest in sorted(files.items()):
        path = MODEL / key
        require(path.resolve() == path, f"Refusing linked path for {key}")
        if check or path.exists():
            require(path.is_file() and path.stat().st_size <= limit, f"Missing or invalid: {key}")
            raw = path.read_bytes()
        else:
            url = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}/{key}"
            with opener.open(url, timeout=30) as remote:
                require(remote.status == 200 and remote.geturl() == url, "Unexpected model source response")
                raw = remote.read(limit + 1)
        require(len(raw) <= limit and hashlib.sha256(raw).hexdigest() == digest, f"Checksum mismatch: {key}")
        if not check and not path.exists():
            path.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=path.parent) as work:
                tmp = Path(work) / "data"
                tmp.write_bytes(raw)
                os.link(tmp, path)
        total += len(raw)
    return dict(source_commit=COMMIT, files=len(files), bytes=total, license="Apache-2.0")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the local files without fetching")
    print(json.dumps(fetch(parser.parse_args().check)))
