"""Provision a Linux editor locally. No changes to external Unreal installations."""

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

VERSION = "5.9.0"
REVISION = "3eff67728f3af055923319b71972e86b39cc77bd"
REMOTE = "https://github.com/UnrealEngine/UnrealEngine.git"
EDITOR = Path("Engine/Binaries/Linux/UnrealEditor")
ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / ".runtime/unreal" / VERSION


def build_source(root, jobs):
    """Use Epic's Linux setup steps directly to avoid sudo and global editor registration."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    if head != REVISION:
        raise ValueError(f"Expected Unreal {REVISION}, found {head} in {root}")
    scripts = root / "Engine/Build/BatchFiles/Linux"
    for script in ("GitDependencies.sh", "SetupToolchain.sh", "BuildThirdParty.sh"):
        subprocess.run([scripts / script], cwd=root, check=True)
    (root / "Engine/Build/OneTimeSetupPerformed").touch()
    subprocess.run([root / "GenerateProjectFiles.sh", "-makefile"], cwd=root, check=True)
    for target in ("ShaderCompileWorker", "UnrealEditor"):
        subprocess.run(
            [scripts / "Build.sh", target, "Linux", "Development", "-NoUBA", f"-MaxParallelActions={jobs}"],
            cwd=root,
            check=True,
        )


def validate(editor):
    """Check the editor, SDK and module metadata before building the camera project."""
    editor = editor.expanduser().resolve(strict=True)
    if editor.parts[-4:] != EDITOR.parts or not editor.is_file() or not os.access(editor, os.X_OK):
        raise ValueError(f"Expected an executable {EDITOR} at {editor}")
    engine = editor.parents[2]
    version = json.loads((engine / "Build/Build.version").read_bytes())
    if (version["MajorVersion"], version["MinorVersion"]) != (5, 9):
        raise ValueError("RoboCareRenderer requires Unreal Engine 5.9")
    build = engine / "Build/BatchFiles/Linux/Build.sh"
    if not build.is_file() or not os.access(build, os.X_OK):
        raise ValueError(f"Missing editor build tools at {build}")
    if not json.loads(editor.with_suffix(".modules").read_bytes()).get("BuildId"):
        raise ValueError("Missing Unreal Editor build ID")
    return editor


def unpack(archive, stage):
    """Extract files before relative links so a link can never redirect a write."""
    links = []
    with zipfile.ZipFile(archive) as z:
        entries = z.infolist()
        if sum(m.file_size for m in entries) > shutil.disk_usage(stage).free:
            raise ValueError("Not enough free space to extract the editor")
        for member in entries:
            name = member.filename
            path = Path(name)
            if path.is_absolute() or ".." in path.parts or "\\" in name or not path.parts:
                raise ValueError(f"Invalid ZIP path {name!r}")
            target = stage / path
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            mode = member.external_attr >> 16
            if stat.S_ISLNK(mode):
                if member.file_size > 4096:
                    raise ValueError(f"Invalid ZIP link {name}")
                link = Path(z.read(member).decode())
                if link.is_absolute():
                    raise ValueError(f"Absolute ZIP link {name}")
                links.append((target, link))
            else:
                with z.open(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                if mode & 0o111:
                    target.chmod(0o755)
    candidates = [folder for folder in (stage, *stage.iterdir()) if (folder / EDITOR).is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Expected one Linux editor containing {EDITOR}")
    root = candidates[0]
    for path, link in links:
        if not path.is_relative_to(root) or not (path.parent / link).resolve().is_relative_to(root):
            raise ValueError(f"ZIP link escapes the editor directory: {path}")
        path.symlink_to(link)
    for path, _ in links:
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"ZIP link escapes the editor directory: {path}")
    validate(root / EDITOR)
    return root


def install_zip(archive, destination):
    digest = hashlib.sha256()
    with archive.expanduser().open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
        marker = ".robocare-zip-sha256"
        if destination.exists():
            saved = destination / marker
            if not saved.is_file() or saved.read_text().strip() != digest.hexdigest():
                raise ValueError(f"Another installation exists at {destination}. Use --ue-dir or a fresh checkout.")
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
                root = unpack(stream, Path(tmp))
                with (root / marker).open("x") as f:
                    f.write(digest.hexdigest() + "\n")
                root.rename(destination)
    return validate(destination / EDITOR)


def source_editor(jobs):
    LOCAL.parent.mkdir(parents=True, exist_ok=True)
    if not LOCAL.exists():
        with tempfile.TemporaryDirectory(dir=LOCAL.parent) as tmp:
            repo = Path(tmp) / "source"
            subprocess.run(["git", "clone", "--depth", "1", "--branch", f"{VERSION}-release", REMOTE, repo], check=True)
            (repo / ".robocare-source").write_text(REVISION)
            repo.rename(LOCAL)
    marker = LOCAL / ".robocare-source"
    if not marker.is_file() or marker.read_text() != REVISION:
        raise ValueError(f"Unrecognized Unreal source checkout at {LOCAL}. Use --ue-dir or a fresh checkout.")
    build_source(LOCAL, jobs)
    editor = validate(LOCAL / EDITOR)
    (LOCAL / ".robocare-ready").write_text(REVISION)
    return editor


def select(directory, archive, *, offline, accepted):
    """Return the editor path, or the source build request after license acceptance."""
    if LOCAL.is_symlink():
        raise ValueError(f"Unexpected symlink at {LOCAL}. Use --ue-dir for an external editor.")
    if directory:
        return validate(directory / EDITOR)
    if archive:
        return install_zip(archive, LOCAL)
    if configured := os.environ.get("UE_EDITOR"):
        return validate(Path(configured))
    linked = ROOT / ".cache/unreal/UnrealEditor"
    if linked.is_file():
        return validate(linked)
    if LOCAL.exists():
        if not (LOCAL / ".robocare-source").is_file() or (LOCAL / ".robocare-ready").is_file():
            return validate(LOCAL / EDITOR)
    elif found := shutil.which("UnrealEditor"):
        return validate(Path(found))
    if offline:
        raise ValueError("Offline setup needs a local --ue-dir or --ue-zip")
    if not accepted:
        message = f"Download and build Unreal {VERSION} under .runtime/unreal. Review https://www.unrealengine.com/eula"
        print(message, file=sys.stderr)
        if sys.stdin.isatty():
            print("Accept Epic's EULA and continue? [y/N] ", file=sys.stderr, end="", flush=True)
            accepted = sys.stdin.readline().strip().lower() in ("y", "yes")
        if not accepted:
            raise ValueError("Use --accept-ue-eula if you accept, provide --ue-dir or --ue-zip, or use --minimal.")
    return "source"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--ue-dir", type=Path)
    sources.add_argument("--ue-zip", type=Path)
    parser.add_argument("--accept-ue-eula", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    try:
        print(select(args.ue_dir, args.ue_zip, offline=args.offline, accepted=args.accept_ue_eula))
    except (OSError, KeyError, RuntimeError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
