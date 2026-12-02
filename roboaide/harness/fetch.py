"""Get what the repository does not carry: the robots' upstream model files and the asset pack.

    python -m roboaide.harness fetch                  robot files (roboaide/robots/sources.json), then checks the asset pack
    python -m roboaide.harness fetch --check          only checks what is there

Robot models and controller weights are downloaded unchanged from their own repositories at fixed commits, into third_party/, with
git (a partial, sparse clone: only the listed folders are transferred). Every file named in sources.json is then compared with
its SHA-256; a mismatch is an error. The asset pack (assets/) is checked against its manifest when one is present.
"""
import hashlib
import json
import os
import shutil
import subprocess

from roboaide.paths import ASSETS, ROOT, THIRD_PARTY

SOURCES = os.path.join(ROOT, "roboaide", "robots", "sources.json")
MANIFEST = os.path.join(ASSETS, "manifest.json")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files(root, files):
    """[(relative path, problem)] for the files of {relative path: sha256} under root that are missing or differ."""
    bad = []
    for rel, want in sorted(files.items()):
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            bad.append((rel, "missing"))
        elif sha256(p) != want:
            bad.append((rel, "differs from the listed checksum"))
    return bad


def _git(args, cwd):
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed in {cwd}: {r.stderr.strip()[-400:]}")


def _lfs(dest, src):
    """Listed files that git left as Git LFS pointers (large binary files such as policy weights) are downloaded from the
    repository's LFS address for the same commit."""
    import urllib.request
    for rel in src["files"]:
        p = os.path.join(dest, rel)
        if os.path.isfile(p) and os.path.getsize(p) < 1024 and open(p, "rb").read(40).startswith(b"version https://git-lfs"):
            url = src["url"].replace("https://github.com/", "https://media.githubusercontent.com/media/") + f"/{src['commit']}/{rel}"
            with urllib.request.urlopen(url, timeout=300) as r, open(p + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(p + ".part", p)


def fetch_source(name, src, into=None, say=print):
    """Download one entry of sources.json into third_party/<name> (or `into`) and check it. Returns the list of problems."""
    dest = into or os.path.join(THIRD_PARTY, name)
    if os.path.isdir(dest) and not check_files(dest, src["files"]):
        say(f"{name}: already there, {len(src['files'])} files match")
        return []
    if shutil.which("git") is None:
        return [(name, "git is needed to download it")]
    if os.path.isdir(dest) and os.listdir(dest) and not os.path.isdir(os.path.join(dest, ".git")):
        return [(name, f"{dest} exists, is not a git checkout and does not match; move it away and run fetch again")]
    os.makedirs(dest, exist_ok=True)
    say(f"{name}: downloading {', '.join(src['folders'])} at {src['commit'][:12]} from {src['url']}")
    try:
        if not os.path.isdir(os.path.join(dest, ".git")):
            _git(["init", "-q"], dest)
            _git(["remote", "add", "origin", src["url"]], dest)
        _git(["sparse-checkout", "set", "--no-cone"] + ["/" + f + "/" for f in src["folders"]] + ["/LICENSE*"], dest)
        _git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", src["commit"]], dest)
        _git(["checkout", "-q", "FETCH_HEAD"], dest)
        _lfs(dest, src)
    except (RuntimeError, OSError) as e:
        return [(name, str(e))]
    bad = check_files(dest, src["files"])
    say(f"{name}: {len(src['files']) - len(bad)} of {len(src['files'])} files match" + (f"; licence: {src['licence']}" if not bad else ""))
    return [(f"{name}/{rel}", why) for rel, why in bad]


def check_assets(say=print):
    """Problems of the asset pack: no manifest, or files that are missing or differ."""
    if not os.path.isfile(MANIFEST):
        return [("assets/manifest.json", "no asset pack here; download it as described in docs/assets.md and unpack it into assets/")]
    files = {rel: e["sha256"] for rel, e in json.load(open(MANIFEST))["files"].items()}
    bad = check_files(ASSETS, files)
    say(f"asset pack: {len(files) - len(bad)} of {len(files)} files match")
    return [("assets/" + rel, why) for rel, why in bad]


def run(check_only=False, say=print):
    """Fetch (unless check_only) and check everything; returns the list of problems (empty: ready to run)."""
    sources = {k: v for k, v in json.load(open(SOURCES)).items() if isinstance(v, dict)}
    problems = []
    for name, src in sources.items():
        if check_only:
            dest = os.path.join(THIRD_PARTY, name)
            bad = check_files(dest, src["files"])
            say(f"{name}: {len(src['files']) - len(bad)} of {len(src['files'])} files match")
            problems += [(f"{name}/{rel}", why) for rel, why in bad]
        else:
            problems += fetch_source(name, src, say=say)
    problems += check_assets(say)
    from .run_code import CODE_ENV_NET, NOT_BUILT
    built = os.path.isfile(os.path.join(CODE_ENV_NET, "MANIFEST.json"))
    say(f"run_code environment: {'present' if built else 'not built'} ({CODE_ENV_NET})")
    if not built:
        problems.append(("run_code environment", NOT_BUILT))
    return problems
