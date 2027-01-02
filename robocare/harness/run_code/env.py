"""Build and validate the isolated, read-only CPU environment for Agent Python."""

import argparse
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
LOCK = os.path.join(HERE, "requirements.lock")
UV = shutil.which("uv") or os.path.expanduser("~/.local/bin/uv")
PYTHON = "3.13"  # the version requirements.lock was compiled for (uv pip compile --python-version)


def env_dir(root="/var/tmp"):
    key = hashlib.sha256(Path(LOCK).read_bytes()).hexdigest()
    # Reuse an earlier installation only for its owner. Fresh accounts
    # must not compete for the same directory on a shared machine.
    legacy = Path(root) / ("pyenv-" + key[:12])
    private = Path(root) / ("pyenv-" + hashlib.sha256(f"{os.getuid()}:{key}".encode()).hexdigest()[:20])
    if not os.path.lexists(private) and owned_folder(legacy) and (legacy / "MANIFEST.json").is_file():
        return str(legacy)
    return str(private)


def manifest(env):
    from importlib.metadata import distributions

    sp = [os.path.join(env, "lib", "python" + PYTHON, "site-packages")]
    rows = []
    for dist in distributions(path=sp):
        md = dist.metadata
        files = [
            str(f)
            for f in (dist.files or [])
            if any(k in str(f).upper() for k in ("LICENSE", "LICENCE", "COPYING", "NOTICE"))
        ]
        classifiers = [c for c in md.get_all("Classifier") or [] if c.startswith("License")]
        rows.append(
            dict(
                name=md["Name"],
                version=md["Version"],
                license=md.get("License"),
                license_expression=md.get("License-Expression"),
                classifiers=classifiers,
                license_files=[os.path.join(sp[0], f) for f in files],
            )
        )
    return sorted(rows, key=lambda r: r["name"].lower())


def owned_folder(folder):
    """Do not reuse a different user's Python under the shared temporary root."""
    return (
        folder.is_dir()
        and not folder.is_symlink()
        and folder.stat().st_uid == os.getuid()
        and not folder.stat().st_mode & 0o022
    )


def build(root):
    env = env_dir(root)
    folder = Path(env)
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    if not owned_folder(folder):
        raise SystemExit(f"Expected a private environment owned by this user at {env}")
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        # A readiness probe can share the interpreter with running agents.
        # Recheck after upgrading because another installer may have repaired it.
        for lock in (fcntl.LOCK_SH, fcntl.LOCK_EX):
            fcntl.flock(fd, lock)
            if (folder / "MANIFEST.json").is_file() and check(root, quiet=True):
                print("already built:", env)
                return env
        # uv embeds absolute paths. Keep the locked directory stable, and
        # preserve damaged files away from the interpreter being installed.
        folder.chmod(0o700)
        if any(folder.iterdir()):
            backup = Path(tempfile.mkdtemp(prefix=folder.name + ".incomplete-", dir=folder.parent))
            for entry in list(folder.iterdir()):
                entry.rename(backup / entry.name)
            print("Preserved incomplete installation at", backup)
        old_mask = os.umask(0o077)
        try:
            return _install(folder, env)
        finally:
            os.umask(old_mask)
    finally:
        os.close(fd)


def _install(folder, env):
    subprocess.run(
        [UV, "python", "install", "3.13.18", "--install-dir", os.path.join(env, "python"), "--no-bin"], check=True
    )
    base = sorted(glob.glob(os.path.join(env, "python", "cpython-" + PYTHON + "*", "bin", "python" + PYTHON)))[-1]
    subprocess.run([UV, "venv", "--allow-existing", "--python", base, env], check=True)
    subprocess.run(
        [
            UV,
            "pip",
            "sync",
            "--link-mode",
            "copy",
            "--python",
            os.path.join(env, "bin", "python"),
            "--require-hashes",
            "--index-url",
            "https://pypi.org/simple",
            LOCK,
        ],
        check=True,
    )
    m = manifest(env)
    pending = folder / ".manifest.tmp"
    with pending.open("x") as stream:
        json.dump(
            dict(lock_sha256=hashlib.sha256(Path(LOCK).read_bytes()).hexdigest(), packages=m),
            stream,
            ensure_ascii=False,
            indent=1,
        )
        stream.flush()
        os.fsync(stream.fileno())
    subprocess.run(["chmod", "-R", "a-w", env], check=True)
    folder.chmod(0o700)
    try:
        os.replace(pending, folder / "MANIFEST.json")
    finally:
        folder.chmod(0o500)
    print("built:", env, len(m), "packages")
    return env


def _inventory_matches(packages, lock):
    if not isinstance(packages, list) or not packages:
        return False
    normalize = lambda name: re.sub(r"[-_.]+", "-", name.lower())
    expected = sorted((normalize(name), version) for name, version in re.findall(r"^([\w.-]+)==(\S+)", lock, re.M))
    try:
        actual = sorted((normalize(pkg["name"]), pkg["version"]) for pkg in packages)
    except (KeyError, TypeError, AttributeError):
        return False
    return actual == expected


def check(root="/var/tmp", *, quiet=False):
    """Folder present, hash in its name matches the lock file, MANIFEST present, read-only, every pre-installed package can be found
    including the independent MuJoCo library. Returns True when all hold."""
    env = env_dir(root)
    ok = True

    def say(k, v):
        nonlocal ok
        ok &= bool(v)
        if not quiet or not v:
            print(("ok " if v else "BAD"), k)

    folder = Path(env)
    say("environment owned by this user " + env, owned_folder(folder))
    if not ok:
        return False
    try:
        recorded = json.loads((folder / "MANIFEST.json").read_bytes())
        lock = Path(LOCK).read_bytes()
        say(
            "agent lock matches manifest",
            isinstance(recorded, dict)
            and recorded.get("lock_sha256") == hashlib.sha256(lock).hexdigest()
            and _inventory_matches(recorded.get("packages"), lock.decode()),
        )
        say(
            "read-only environment",
            all(not p.stat().st_mode & 0o222 for p in (folder, folder / "lib", folder / "MANIFEST.json")),
        )
        interpreter = (folder / "bin/python").resolve(strict=True)
        say(
            "self-contained interpreter",
            interpreter.is_relative_to(folder.resolve() / "python")
            and interpreter.is_file()
            and os.access(interpreter, os.X_OK),
        )
    except (OSError, ValueError, RuntimeError) as exc:
        say(str(exc), False)
    if not ok:
        return False
    try:
        _probe(env, say)
        return ok
    except OSError as exc:
        say(str(exc), False)
        return False


def _probe(env, say):
    mods = "matplotlib numpy cv2 PIL scipy cvxpy imageio joblib networkx numba pandas rtree skimage sklearn shapely sympy transforms3d trimesh mujoco lxml".split()
    r = subprocess.run(
        [
            os.path.join(env, "bin", "python"),
            "-I",
            "-c",
            "import importlib.util,sys\nbad=[m for m in sys.argv[1:] if not importlib.util.find_spec(m)]\nprint(bad)",
        ]
        + mods,
        capture_output=True,
        text=True,
    )
    say("every pre-installed package found " + r.stdout.strip(), r.returncode == 0 and r.stdout.strip() == "[]")
    for bad in ("robocare", "torch", "pip"):
        r = subprocess.run(
            [
                os.path.join(env, "bin", "python"),
                "-I",
                "-c",
                f"import importlib.util;print(importlib.util.find_spec('{bad}') is None)",
            ],
            capture_output=True,
            text=True,
        )
        say(f"not installed: {bad}", r.stdout.strip() == "True")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build or check the agent Python environment")
    parser.add_argument("action", choices=("build", "check"), default="build", nargs="?")
    parser.add_argument("--root", default="/var/tmp")
    args = parser.parse_args()
    if args.action == "build":
        build(os.path.abspath(args.root))
    sys.exit(0 if check(os.path.abspath(args.root)) else 1)
