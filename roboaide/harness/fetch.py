"""Get what the repository does not carry: the robots' upstream model files and the asset pack.

    python -m roboaide.harness fetch                          robot files (roboaide/robots/sources.json) and the asset pack
    python -m roboaide.harness fetch --assets-from <URL|dir>  the asset pack's shards from another place (a mirror, a local copy)
    python -m roboaide.harness fetch --assets-only [--assets-dir <dir>]   only the asset pack (into <dir> instead of assets/)
    python -m roboaide.harness fetch --check                  only checks what is there

Robot models and controller weights are downloaded unchanged from their own repositories at fixed commits, into third_party/, with
git (a partial, sparse clone: only the listed folders are transferred). Every file named in sources.json is then compared with
its SHA-256; a mismatch is an error.

The asset pack is released as a few shards (roboaide/data/asset_release.json: file names, sizes, SHA-256, and the dataset URL they
are published at). Each shard is downloaded (or copied from a local folder), its SHA-256 checked, and unpacked into assets/
(file times kept to the nanosecond); then every file of the pack is checked against assets/manifest.json. An assets/ folder that
already holds files is left alone: move it away first, or fetch into another folder with --assets-dir.
"""
import json
import os
import shutil
import subprocess
import tarfile
import urllib.parse
import urllib.request

from roboaide.paths import ASSETS, ROOT, THIRD_PARTY

from .agent.util import sha_file as sha256

SOURCES = os.path.join(ROOT, "roboaide", "robots", "sources.json")
RELEASE = os.path.join(ROOT, "roboaide", "data", "asset_release.json")
DOWNLOADS = os.path.join(ROOT, ".cache", "assets")             # downloaded shards (kept: a second fetch does not download again)
MANIFEST = os.path.join(ASSETS, "manifest.json")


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


# ------------------------------------------------------------------------------------------------------------------ asset pack
def release():
    with open(RELEASE, encoding="utf-8") as f:
        return json.load(f)


def _shard_file(source, shard, say):
    """The shard as a local file: `source` a folder (used in place) or a URL base (downloaded once into .cache/assets/<version>/)."""
    if urllib.parse.urlparse(source).scheme not in ("http", "https", "file"):
        return os.path.join(source, shard["file"])
    rel = release()
    local = os.path.join(DOWNLOADS, rel["version"], shard["file"])
    if os.path.isfile(local) and os.path.getsize(local) == shard["bytes"] and sha256(local) == shard["sha256"]:
        return local
    os.makedirs(os.path.dirname(local), exist_ok=True)
    url = source.rstrip("/") + "/" + shard["file"]
    say(f"assets: downloading {shard['file']} ({shard['bytes'] / 1e9:.2f} GB) from {url}")
    with urllib.request.urlopen(url, timeout=600) as r, open(local + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 8 << 20)
    os.replace(local + ".part", local)
    return local


def _unpack(path, dest):
    """Unpack one shard (a zstd-compressed POSIX tar whose members all lie under assets/) into dest: regular files only, no path
    outside dest, the file time from the archive's pax header to the nanosecond. Returns the number of files."""
    import zstandard
    n = 0
    with open(path, "rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh) as zr, tarfile.open(fileobj=zr, mode="r|") as tf:
        for ti in tf:
            parts = ti.name.split("/")
            if not ti.isfile() or parts[0] != "assets" or len(parts) < 2 or any(p in ("", ".", "..") for p in parts[1:]):
                raise ValueError(f"{os.path.basename(path)}: unexpected member {ti.name!r}")
            out = os.path.join(dest, *parts[1:])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            src = tf.extractfile(ti)
            with open(out + ".part", "wb") as f:
                shutil.copyfileobj(src, f, 8 << 20)
            mt = ti.pax_headers.get("mtime")
            if mt and "." in mt:
                s, frac = mt.split(".")
                ns = int(s) * 10**9 + int((frac + "000000000")[:9])
            else:
                ns = int(ti.mtime) * 10**9
            os.chmod(out + ".part", 0o644)
            os.utime(out + ".part", ns=(ns, ns))
            os.replace(out + ".part", out)
            n += 1
    return n


def fetch_assets(source=None, dest=None, say=print):
    """Download (or copy) the release's shards, check their SHA-256 and unpack them into dest (assets/ by default), then check
    every file against the pack's manifest. Returns the list of problems."""
    rel = release()
    dest = dest or ASSETS
    source = source or rel["hf_dataset_url"]
    if "<" in source:
        return [("assets", f"the dataset URL is not published yet ({source}); give the shards' place with --assets-from <URL or folder>")]
    if os.path.isdir(dest) and os.listdir(dest):
        if os.path.isfile(os.path.join(dest, "manifest.json")) and not check_manifest(dest, say):
            return []
        return [("assets", f"{dest} already holds files that are not this release; move it away, or fetch into another folder with --assets-dir")]
    os.makedirs(dest, exist_ok=True)
    problems = []
    for shard in rel["shards"]:
        try:
            path = _shard_file(source, shard, say)
        except OSError as e:
            problems.append((shard["file"], f"could not get it: {e}"))
            continue
        if not os.path.isfile(path):
            problems.append((shard["file"], f"not found at {path}"))
            continue
        if os.path.getsize(path) != shard["bytes"] or sha256(path) != shard["sha256"]:
            problems.append((shard["file"], "differs from the release's size or SHA-256"))
            continue
        n = _unpack(path, dest)
        say(f"assets: {shard['file']} checked and unpacked, {n} files")
        if n != shard["files"]:
            problems.append((shard["file"], f"{n} files unpacked, the release lists {shard['files']}"))
    return problems + check_manifest(dest, say)


def check_manifest(dest=None, say=print):
    """Problems of the asset pack: no manifest, or files that are missing, differ, or are not in the manifest."""
    dest = dest or ASSETS
    man = os.path.join(dest, "manifest.json")
    if not os.path.isfile(man):
        return [("assets/manifest.json", "no asset pack here; run python -m roboaide.harness fetch (docs/assets.md)")]
    files = {rel: e["sha256"] for rel, e in json.load(open(man, encoding="utf-8"))["files"].items()}
    bad = check_files(dest, files)
    extra = sorted(os.path.relpath(os.path.join(r, f), dest) for r, _, fs in os.walk(dest) for f in fs)
    extra = [p for p in extra if p not in files and p != "manifest.json"]
    say(f"asset pack: {len(files) - len(bad)} of {len(files)} files match" + (f"; {len(extra)} files not in the manifest" if extra else ""))
    return [("assets/" + rel, why) for rel, why in bad] + [("assets/" + p, "not in the manifest") for p in extra]


def run(check_only=False, assets_from=None, assets_only=False, assets_dir=None, say=print):
    """Fetch (unless check_only) and check everything; returns the list of problems (empty: ready to run)."""
    problems = []
    if not assets_only:
        sources = {k: v for k, v in json.load(open(SOURCES)).items() if isinstance(v, dict)}
        for name, src in sources.items():
            if check_only:
                dest = os.path.join(THIRD_PARTY, name)
                bad = check_files(dest, src["files"])
                say(f"{name}: {len(src['files']) - len(bad)} of {len(src['files'])} files match")
                problems += [(f"{name}/{rel}", why) for rel, why in bad]
            else:
                problems += fetch_source(name, src, say=say)
    problems += check_manifest(assets_dir, say) if check_only else fetch_assets(assets_from, assets_dir, say)
    if not assets_only:
        from .run_code import CODE_ENV_NET, NOT_BUILT
        built = os.path.isfile(os.path.join(CODE_ENV_NET, "MANIFEST.json"))
        say(f"run_code environment: {'present' if built else 'not built'} ({CODE_ENV_NET})")
        if not built:
            problems.append(("run_code environment", NOT_BUILT))
    return problems
