"""Get what the repository does not carry: the robots' upstream model files and the asset pack.

    python -m robocare.harness fetch                          robot files (src/robocare/robots/sources.json) and the asset pack
    python -m robocare.harness fetch --assets-from <URL|dir>  the asset pack's shards from another place (a mirror, a local copy)
    python -m robocare.harness fetch --assets-only [--assets-dir <dir>]   only the asset pack (use <dir> instead of assets/)
    python -m robocare.harness fetch --check                  only checks what is there

Robot models and controller weights are downloaded unchanged from their own repositories at fixed commits, into third_party/, with
git. A temporary sparse checkout includes the listed inputs and their licence notices. Only a verified tree is installed.

--assets-dir selects the check or extraction directory, not the simulator's asset directory. File checks do not qualify a scene.

Each listed shard is downloaded (or copied from a local folder), checked by SHA-256, and unpacked
(file times kept to the nanosecond); then every file of the pack is checked against assets/manifest.json. An assets/ folder that
already holds files is left alone: move it away first, or fetch into another folder with --assets-dir.
"""

import fcntl
import http.client
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

from robocare.paths import ASSETS, PACKAGE, ROOT, THIRD_PARTY, read_pack_manifest
from robocare.paths import pack_release as release

from .agent.serialization import sha_file

SOURCES = os.path.join(PACKAGE, "robots", "sources.json")
DOWNLOADS = os.path.join(ROOT, ".cache", "assets")  # downloaded shards (kept: a second fetch does not download again)
MANIFEST = os.path.join(ASSETS, "manifest.json")


def check_files(root, files):
    """[(relative path, problem)] for the files of {relative path: sha256} under root that are missing or differ."""
    bad = []
    for rel, want in sorted(files.items()):
        p = os.path.join(root, rel)
        if not os.path.isfile(p):
            bad.append((rel, "missing"))
            continue
        try:
            if sha_file(p) != want:
                bad.append((rel, "differs from the listed checksum"))
        except OSError:
            bad.append((rel, "could not read file"))
    return bad


# Entry XMLs loaded by the native drivers. A complete upstream checkout can hide omissions in a minimal install.
_MODELS = {
    "stretch3": "hello_robot_stretch_3/stretch.xml",
    "tiago_dual": "pal_tiago_dual/tiago_dual.xml",
    "rby1a": "rainbow_robotics_rby1/rby1a_1.2.xml",
    "g1": "unitree_g1/g1_with_hands.xml",
}


def _model_dependencies(root, xml):
    """Inspect the four pinned, self-contained XMLs, not arbitrary MJCF or a scene supplied by a caller."""
    model = ElementTree.parse(os.path.join(root, xml)).getroot()
    compiler = model.find("compiler")
    options = {} if compiler is None else compiler.attrib
    for node in model.iter():
        if "file" not in node.attrib:
            continue
        if node.tag not in ("mesh", "texture"):
            raise ValueError("unreviewed model file reference")
        folder = options.get(node.tag + "dir", options.get("assetdir", ""))
        yield os.path.normpath(os.path.join(os.path.dirname(xml), folder, node.attrib["file"]))


def _check_source(name, src, robots=None):
    root = os.path.join(THIRD_PARTY, name)
    files = src["files"]
    models = [xml for key, xml in _MODELS.items() if robots is None or key in robots]
    if robots is not None and name == "mujoco_menagerie":
        prefixes = tuple(os.path.dirname(xml) + "/" for xml in models)
        files = {rel: h for rel, h in files.items() if rel.startswith(prefixes)}
    bad = check_files(root, files)
    if name == "mujoco_menagerie":
        invalid = {rel for rel, _ in bad}
        for xml in models:
            if xml not in files:
                bad.append((xml, "model not listed in sources.json"))
            elif xml not in invalid:
                try:
                    missing = set(_model_dependencies(root, xml)).difference(files)
                except (OSError, ValueError, ElementTree.ParseError):
                    bad.append((xml, "cannot verify model dependencies"))
                else:
                    bad.extend((rel, f"needed by {xml} but not listed in sources.json") for rel in sorted(missing))
    return bad


def require_robot_sources(robots):
    """Verify just the selected native drivers before preparing or constructing an episode. Never fetch."""
    selected = set(robots).intersection(_MODELS)
    if not selected:
        return
    with open(SOURCES) as stream:
        sources = json.load(stream)
    names = ["mujoco_menagerie"]
    if "g1" in selected:
        names.append("GR00T-WholeBodyControl")
    for name in names:
        problems = _check_source(name, sources[name], selected)
        if problems:
            rel, reason = problems[0]
            raise RuntimeError(f"robot files: {name}/{rel}: {reason}; check the installation with fetch --check")


def _git(args, cwd):
    # Public, pinned commits. Fetch only the LFS objects named in sources.json below.
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True, env=env)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:3])} failed in {cwd}: {r.stderr.strip()[-400:]}")


def _download(url, dest, expected, say, size=None):
    """Resume verified-size downloads, replacing the target only after a full digest check."""
    dest = Path(dest)
    part = dest.with_name(f".{dest.name}.{expected}.part")
    if dest.is_file() and (size is None or dest.stat().st_size == size) and sha_file(dest) == expected:
        return
    for attempt in range(3):
        if part.is_symlink():
            raise ValueError("Unexpected symlink in the download cache")
        offset = part.stat().st_size if size and part.is_file() else 0
        if offset >= (size or 0):
            offset = 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-"}) if offset else url
        try:
            with urllib.request.urlopen(request, timeout=300) as response:
                if getattr(response, "status", None) == 206:
                    if not offset or response.headers.get("Content-Range") != f"bytes {offset}-{size - 1}/{size}":
                        part.unlink(missing_ok=True)
                        raise ValueError(f"{dest.name} has an unexpected response range")
                else:
                    offset = 0
                count = offset
                with part.open("ab" if offset else "wb") as output:
                    while chunk := response.read(8 << 20):
                        count += len(chunk)
                        if size is not None and count > size:
                            part.unlink(missing_ok=True)
                            raise ValueError(f"{dest.name} exceeds the release size")
                        output.write(chunk)
            if size is not None and count < size:
                raise http.client.IncompleteRead(b"", size - count)
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 416 and offset:
                part.unlink(missing_ok=True)
            elif isinstance(exc, urllib.error.HTTPError) and exc.code not in (408, 429, 500, 502, 503, 504):
                raise
            if attempt == 2:
                raise
            say(f"{dest.name}: download interrupted, retrying ({attempt + 2}/3)")
            time.sleep(2**attempt)
            continue
        if sha_file(part) != expected:
            part.unlink(missing_ok=True)
            if offset and attempt < 2:
                continue
            raise ValueError(f"{dest.name} differs from the listed SHA-256")
        os.replace(part, dest)
        return


def _lfs(dest, src, say):
    """Listed files that git left as Git LFS pointers (large binary files such as policy weights) are downloaded from the
    repository's LFS address for the same commit."""
    for rel, expected in src["files"].items():
        p = os.path.join(dest, rel)
        if not os.path.isfile(p) or os.path.getsize(p) >= 1024:
            continue
        with open(p, "rb") as stream:
            if not stream.read(40).startswith(b"version https://git-lfs"):
                continue
        base = src["url"].replace("https://github.com/", "https://media.githubusercontent.com/media/")
        _download(f"{base}/{src['commit']}/{rel}", p, expected, say)


def fetch_source(name, src, into=None, say=print):
    """Download one entry of sources.json into third_party/<name> (or `into`) and check it. Returns the list of problems."""
    dest = into or os.path.join(THIRD_PARTY, name)
    if os.path.isdir(dest) and not check_files(dest, src["files"]):
        say(f"{name}: already there, {len(src['files'])} files match")
        return []
    if shutil.which("git") is None:
        return [(name, "git is needed to download it")]
    if os.path.exists(dest) and (not os.path.isdir(dest) or os.listdir(dest)):
        return [(name, f"{dest} does not match; move it aside and run fetch again")]
    parent = os.path.dirname(os.path.abspath(dest))
    say(f"{name}: downloading {', '.join(src['folders'])} at {src['commit'][:12]} from {src['url']}")
    paths = ["/" + rel for rel in src["files"]] + ["/LICENSE*", "/NOTICE*"]
    for folder in src["folders"]:
        paths.extend(f"/{folder}/**/{notice}" for notice in ("*LICENSE*", "*License*", "NOTICE*", "README*"))
    try:
        os.makedirs(parent, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".robocare-robot-") as tmp:
            stage = os.path.join(tmp, "input")
            _git(["init", "-q", "input"], tmp)
            _git(["remote", "add", "origin", src["url"]], stage)
            _git(["sparse-checkout", "set", "--no-cone", *paths], stage)
            _git(["fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", src["commit"]], stage)
            _git(["checkout", "-q", "FETCH_HEAD"], stage)
            _lfs(stage, src, say)
            bad = check_files(stage, src["files"])
            if bad:
                return [(f"{name}/{rel}", why) for rel, why in bad]
            shutil.rmtree(os.path.join(stage, ".git"))
            os.rename(stage, dest)
    except (RuntimeError, OSError, ValueError, http.client.HTTPException) as e:
        return [(name, str(e))]
    say(f"{name}: {len(src['files'])} files match; licence: {src['licence']}")
    return []


# Asset pack
def _shard_file(source, shard, say):
    """Return a verified local shard. Use files in place and cache verified URL downloads."""
    if urllib.parse.urlparse(source).scheme not in ("http", "https", "file"):
        path = os.path.join(source, shard["file"])
        if os.path.getsize(path) != shard["bytes"] or sha_file(path) != shard["sha256"]:
            raise ValueError("differs from the release's size or SHA-256")
        return path
    rel = release()
    local = os.path.join(DOWNLOADS, rel["version"], shard["file"])
    if os.path.isfile(local) and os.path.getsize(local) == shard["bytes"] and sha_file(local) == shard["sha256"]:
        return local
    os.makedirs(os.path.dirname(local), exist_ok=True)
    url = source.rstrip("/") + "/" + shard["file"]
    say(f"assets: downloading {shard['file']} ({shard['bytes'] / 1e9:.2f} GB)")
    # All writers use the same fragment. Lock an inode that survives publication.
    with open(local + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _download(url, local, shard["sha256"], say, size=shard["bytes"])
    return local


def _unpack(path, dest):
    """Unpack one shard (a zstd-compressed POSIX tar whose members all lie under assets/) into dest: regular files only, no path
    outside dest, the file time from the archive's pax header to the nanosecond. Returns the number of files."""
    import zstandard

    n = 0
    with (
        open(path, "rb") as fh,
        zstandard.ZstdDecompressor().stream_reader(fh) as zr,
        tarfile.open(fileobj=zr, mode="r|") as tf,
    ):
        for ti in tf:
            parts = ti.name.split("/")
            if (
                not ti.isfile()
                or parts[0] != "assets"
                or len(parts) < 2
                or any(p in ("", ".", "..") for p in parts[1:])
            ):
                raise ValueError(f"{os.path.basename(path)}: unexpected member {ti.name!r}")
            out = os.path.join(dest, *parts[1:])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            src = tf.extractfile(ti)
            with open(out, "xb") as f:
                shutil.copyfileobj(src, f, 8 << 20)
            mt = ti.pax_headers.get("mtime")
            if mt and "." in mt:
                s, frac = mt.split(".")
                ns = int(s) * 10**9 + int((frac + "000000000")[:9])
            else:
                ns = int(ti.mtime) * 10**9
            os.chmod(out, 0o644)
            os.utime(out, ns=(ns, ns))
            n += 1
    return n


def _fetch_shards(source, shards, stage, say):
    """Verify downloads in parallel and overlap extraction into the unpublished staging tree."""
    from robocare.cores import build_jobs

    def extract(shard, pending):
        path = pending.result()
        n = _unpack(path, stage)
        if n != shard["files"]:
            raise ValueError(f"{shard['file']}: {n} files unpacked, expected {shard['files']}")
        say(f"assets: {shard['file']} checked and unpacked, {n} files")

    jobs = build_jobs()
    with ThreadPoolExecutor(min(4, jobs)) as fetchers, ThreadPoolExecutor(min(2, jobs)) as readers:
        pending = [(part, fetchers.submit(_shard_file, source, part, say)) for part in shards]
        completed = [readers.submit(extract, part, result) for part, result in pending]
        for task in completed:
            task.result()


def fetch_assets(source=None, dest=None, say=print):
    """Stage the pack on the destination filesystem. Only a fully verified pack becomes visible at dest."""
    import zstandard

    rel = release()
    dest = os.path.realpath(dest or ASSETS)
    item = "assets"
    try:
        if os.path.exists(dest):
            if not os.path.isdir(dest):
                return [(item, f"{dest} is not a directory")]
            if os.listdir(dest):
                problems = check_manifest(dest, say)
                if not problems:
                    return []
                return [
                    (
                        item,
                        f"{dest} already holds files ({problems[0][0]}: {problems[0][1]}); move it aside or use --assets-dir",
                    )
                ]
        if not rel["shards"]:
            return [(item, "no archives listed for this build; see docs/install.md before preparing an offline pack")]
        source = os.fspath(source or rel["hf_dataset_url"])
        if "<" in source:
            return [
                (
                    item,
                    f"the dataset URL is not published yet ({source}); give the shards' place with --assets-from <URL or folder>",
                )
            ]
        parent = os.path.dirname(dest)
        os.makedirs(parent, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".robocare-fetch-") as tmp:
            stage = os.path.join(tmp, "assets")
            os.mkdir(stage)
            _fetch_shards(source, rel["shards"], stage, say)
            problems = check_manifest(stage, say)
            if problems:
                return problems
            # POSIX rename atomically refuses a nonempty directory, even if another fetch won the race.
            if os.path.isdir(dest):
                shutil.copymode(dest, stage)
            os.rename(stage, dest)
        return []
    except (
        OSError,
        ValueError,
        http.client.HTTPException,
        tarfile.TarError,
        zipfile.BadZipFile,
        zstandard.ZstdError,
    ) as e:
        return [(item, f"could not install the asset pack: {e}")]


def check_manifest(dest=None, say=print):
    """Problems of the asset pack: no manifest, or files that are missing, differ, or are not in the manifest."""
    dest = dest or ASSETS
    man = os.path.join(dest, "manifest.json")
    if not os.path.isfile(man):
        return [
            (
                "assets/manifest.json",
                "no asset pack here; check the matching installation instructions in docs/install.md",
            )
        ]
    try:
        manifest = read_pack_manifest(dest, release(), strict=True)
    except RuntimeError as e:
        return [("assets/manifest.json", str(e))]
    files = {rel: e["sha256"] for rel, e in manifest["files"].items()}
    bad = check_files(dest, files)
    extra = sorted(os.path.relpath(os.path.join(r, f), dest) for r, _, fs in os.walk(dest) for f in fs)
    extra = [p for p in extra if p not in files and p != "manifest.json"]
    say(
        f"asset pack: {len(files) - len(bad)} of {len(files)} files match"
        + (f"; {len(extra)} files not in the manifest" if extra else "")
    )
    return [("assets/" + rel, why) for rel, why in bad] + [("assets/" + p, "not in the manifest") for p in extra]


def run(check_only=False, assets_from=None, assets_only=False, assets_dir=None, say=print):
    """Fetch (unless check_only) and check everything; returns file and environment problems, not scene compatibility."""
    problems = []
    if not assets_only:
        sources = {k: v for k, v in json.load(open(SOURCES)).items() if isinstance(v, dict)}
        for name, src in sources.items():
            if check_only:
                bad = _check_source(name, src)
                say(f"{name}: {len(bad)} problem(s)" if bad else f"{name}: {len(src['files'])} files match")
                problems += [(f"{name}/{rel}", why) for rel, why in bad]
            else:
                problems += fetch_source(name, src, say=say)
    if check_only:
        problems += check_manifest(assets_dir, say)
    else:
        problems += fetch_assets(assets_from, assets_dir, say)
    if not assets_only:
        from .run_code import CODE_ENV, NOT_BUILT

        built = os.path.isfile(os.path.join(CODE_ENV, "MANIFEST.json"))
        say(f"run_code environment: {'present' if built else 'not built'} ({CODE_ENV})")
        if not built:
            problems.append(("run_code environment", NOT_BUILT))
    return problems
