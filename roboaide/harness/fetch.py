"""Get what the repository does not carry: the robots' upstream model files and the asset pack.

    python -m roboaide.harness fetch                          robot files (roboaide/robots/sources.json) and the asset pack
    python -m roboaide.harness fetch --assets-from <URL|dir>  the asset pack's shards from another place (a mirror, a local copy)
    python -m roboaide.harness fetch --assets-only [--assets-dir <dir>]   only the asset pack (use <dir> instead of assets/)
    python -m roboaide.harness fetch --check                  only checks what is there

Robot models and controller weights are downloaded unchanged from their own repositories at fixed commits, into third_party/, with
git (a partial, sparse clone: only the listed folders are transferred). Every file named in sources.json is then compared with
its SHA-256; a mismatch is an error.

The composite installer checks the five original archives and the matching delta. Use a new destination.
--assets-dir selects the check or extraction directory, not the simulator's asset directory. File checks do not qualify a scene.

For legacy releases with direct archive lists, each listed shard is downloaded (or copied from a local folder), checked by SHA-256, and unpacked
(file times kept to the nanosecond); then every file of the pack is checked against assets/manifest.json. An assets/ folder that
already holds files is left alone: move it away first, or fetch into another folder with --assets-dir.
"""
import http.client
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from xml.etree import ElementTree

from roboaide.paths import ASSETS, PACKAGE, ROOT, THIRD_PARTY, read_pack_manifest
from roboaide.paths import pack_release as release

from .agent.util import sha_file

SOURCES = os.path.join(PACKAGE, "robots", "sources.json")
DOWNLOADS = os.path.join(ROOT, ".cache", "assets")             # downloaded shards (kept: a second fetch does not download again)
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
def _shard_file(source, shard, say):
    """The shard as a local file: `source` a folder (used in place) or a URL base (downloaded once into .cache/assets/<version>/)."""
    if urllib.parse.urlparse(source).scheme not in ("http", "https", "file"):
        return os.path.join(source, shard["file"])
    rel = release()
    local = os.path.join(DOWNLOADS, rel["version"], shard["file"])
    if os.path.isfile(local) and os.path.getsize(local) == shard["bytes"] and sha_file(local) == shard["sha256"]:
        return local
    os.makedirs(os.path.dirname(local), exist_ok=True)
    url = source.rstrip("/") + "/" + shard["file"]
    say(f"assets: downloading {shard['file']} ({shard['bytes'] / 1e9:.2f} GB) from {url}")
    with tempfile.TemporaryDirectory(dir=os.path.dirname(local)) as tmp:
        part = os.path.join(tmp, "download")
        with urllib.request.urlopen(url, timeout=600) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 8 << 20)
        os.replace(part, local)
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


def fetch_assets(source=None, dest=None, say=print, *, lumen_only=False):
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
                problems = check_manifest(dest, say, lumen_only=lumen_only)
                if not problems:
                    return []
                return [(item, f"{dest} already holds files ({problems[0][0]}: {problems[0][1]}); move it aside or use --assets-dir")]
        if rel.get("composite"):
            from .asset_delta import install
            install(rel, dest, source, say, lumen_only=lumen_only)
            return []
        if not rel["shards"]:
            return [(item, "no archives listed for this build; see docs/install.md before preparing an offline pack")]
        source = os.fspath(source or rel["hf_dataset_url"])
        if "<" in source:
            return [(item, f"the dataset URL is not published yet ({source}); give the shards' place with --assets-from <URL or folder>")]
        parent = os.path.dirname(dest)
        os.makedirs(parent, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent, prefix=".roboaide-fetch-") as tmp:
            stage = os.path.join(tmp, "assets")
            os.mkdir(stage)
            for shard in rel["shards"]:
                item = shard["file"]
                path = _shard_file(source, shard, say)
                if os.path.getsize(path) != shard["bytes"] or sha_file(path) != shard["sha256"]:
                    return [(item, "differs from the release's size or SHA-256")]
                n = _unpack(path, stage)
                say(f"assets: {item} checked and unpacked, {n} files")
                if n != shard["files"]:
                    return [(item, f"{n} files unpacked, the release lists {shard['files']}")]
            item = "assets"
            problems = check_manifest(stage, say)
            if problems:
                return problems
            # POSIX rename atomically refuses a nonempty directory, even if another fetch won the race.
            if os.path.isdir(dest):
                shutil.copymode(dest, stage)
            os.rename(stage, dest)
        return []
    except (OSError, ValueError, http.client.HTTPException, tarfile.TarError, zipfile.BadZipFile, zstandard.ZstdError) as e:
        return [(item, f"could not install the asset pack: {e}")]


def check_manifest(dest=None, say=print, *, lumen_only=False):
    """Problems of the asset pack: no manifest, or files that are missing, differ, or are not in the manifest."""
    dest = dest or ASSETS
    man = os.path.join(dest, "manifest.json")
    if not os.path.isfile(man):
        return [("assets/manifest.json", "no asset pack here; check the matching installation instructions in docs/install.md")]
    try:
        manifest = read_pack_manifest(dest, release(), strict=True)
    except RuntimeError as e:
        return [("assets/manifest.json", str(e))]
    files = {rel: e["sha256"] for rel, e in manifest["files"].items()}
    if lumen_only:
        # The signed-off inventory still covers every runtime input. A full
        # installation must also pass verification for its present sources.
        files = {k: v for k, v in files.items() if not k.endswith(".blend") or os.path.lexists(os.path.join(dest, k))}
    bad = check_files(dest, files)
    extra = sorted(os.path.relpath(os.path.join(r, f), dest) for r, _, fs in os.walk(dest) for f in fs)
    extra = [p for p in extra if p not in files and p != "manifest.json"]
    say(f"asset pack: {len(files) - len(bad)} of {len(files)} files match" + (f"; {len(extra)} files not in the manifest" if extra else ""))
    return [("assets/" + rel, why) for rel, why in bad] + [("assets/" + p, "not in the manifest") for p in extra]


def run(check_only=False, assets_from=None, assets_only=False, assets_dir=None, say=print, *, lumen_only=False):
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
        problems += check_manifest(assets_dir, say, lumen_only=lumen_only)
    else:
        problems += fetch_assets(assets_from, assets_dir, say, lumen_only=lumen_only)
    if not assets_only:
        from .run_code import CODE_ENV_NET, NOT_BUILT
        built = os.path.isfile(os.path.join(CODE_ENV_NET, "MANIFEST.json"))
        say(f"run_code environment: {'present' if built else 'not built'} ({CODE_ENV_NET})")
        if not built:
            problems.append(("run_code environment", NOT_BUILT))
    return problems
