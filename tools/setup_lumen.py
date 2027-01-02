"""Build the RoboCareRenderer camera bridge against a local Unreal Engine 5.9 Linux editor."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "accelerators/lumen/RoboCareRenderer"


def executable(path):
    path = path.expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Not an executable file {path}")
    return path


def directory(path):
    path = path.expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f"Expected a directory at {path}")
    return path


def check_runtime(editor, libraries):
    # MainFrame is loaded dynamically even offscreen. Checking the editor
    # executable alone misses desktop libraries that can abort startup.
    module = editor.with_name("libUnrealEditor-MainFrame.so")
    if not module.is_file():
        return
    env = dict(os.environ, LC_ALL="C", LD_LIBRARY_PATH=os.pathsep.join(map(str, libraries)))
    result = subprocess.run(["ldd", module], env=env, text=True, capture_output=True, check=True)
    missing = sorted(line.split()[0] for line in result.stdout.splitlines() if "=> not found" in line)
    if missing:
        raise ValueError(f"Missing Unreal libraries {', '.join(missing)}. See docs/install.md or use --lib.")


def build_project(engine, project):
    from robocare.cores import build_jobs

    build = executable(engine / "Build/BatchFiles/Linux/Build.sh")
    args = [
        build,
        "RoboCareRendererEditor",
        "Linux",
        "Development",
        f"-Project={project}",
        "-NoEngineChanges",
        "-NoUBA",
        f"-MaxParallelActions={build_jobs()}",
    ]
    source_build = not (engine / "Build/InstalledBuild.txt").is_file()
    if source_build:
        # Rebuilding a project against a moved source-built editor would also
        # rebuild the engine. Reuse its binaries and build only our module.
        args.extend(["-UsePrecompiled", "-Module=RoboCareRenderer", "-NoUBTMakefiles"])
    subprocess.run(args, cwd=engine.parent, check=True)
    if source_build:
        # A module-only build skips the final metadata action. Let UE 5.9
        # generate the project manifest and build ID from its own target data.
        metadata = (
            project.parent / "Intermediate/Build/Linux/x64/RoboCareRendererEditor/Development/TargetMetadata.json"
        )
        target = json.loads(metadata.read_bytes())
        if target["ProjectFile"] != str(project) or target["Version"] is not None:
            raise ValueError("Expected RoboCareRenderer project metadata from Unreal Engine 5.9")
        subprocess.run(
            [build, "-Mode=WriteMetadata", f"-Input={metadata}", "-Version=4"], cwd=engine.parent, check=True
        )


def validate_project(project, host):
    if project.name != "RoboCareRenderer.uproject":
        raise ValueError("Choose RoboCareRenderer.uproject")
    binary = project.parent / "Binaries/Linux"
    for src in SOURCE.rglob("*"):
        if src.is_file() and src.read_bytes() != (project.parent / src.relative_to(SOURCE)).read_bytes():
            raise ValueError(f"Rebuild the current RoboCareRenderer source. Mismatch in {src.name}")
    built = json.loads((binary / "UnrealEditor.modules").read_bytes())
    if host["BuildId"] != built.get("BuildId"):
        raise ValueError("The RoboCareRenderer module and Unreal Editor build IDs differ")
    module = built["Modules"]["RoboCareRenderer"]
    if not isinstance(module, str) or Path(module).name != module or not (binary / module).is_file():
        raise ValueError("Missing RoboCareRenderer binary")


def install(editor, prebuilt=None, libs=(), share=None):
    editor = executable(editor)
    if editor.parts[-4:] != ("Engine", "Binaries", "Linux", "UnrealEditor"):
        raise ValueError("Choose Engine/Binaries/Linux/UnrealEditor")
    engine = editor.parents[2]
    version = json.loads((engine / "Build/Build.version").read_bytes())
    if (version["MajorVersion"], version["MinorVersion"]) != (5, 9):
        raise ValueError("RoboCareRenderer requires Unreal Engine 5.9")
    host = json.loads((editor.parent / "UnrealEditor.modules").read_bytes())
    if not host.get("BuildId"):
        raise ValueError("Missing Unreal Editor build ID")
    links = {"UnrealEditor": editor}
    libraries = [directory(path) for path in libs]
    check_runtime(editor, libraries)
    for i, path in enumerate(libraries):
        links[f"lib{i + 1}"] = path
    if share:
        links["share"] = directory(share)
    store = ROOT / ".cache/unreal"
    store.mkdir(mode=0o700, exist_ok=True, parents=True)
    if prebuilt:
        project = prebuilt.expanduser().resolve(strict=True)
        validate_project(project, host)
    else:
        # UnrealBuildTool can resolve a sibling differing only in case as the
        # checkout on Linux. Give it a unique project outside the checkout.
        with tempfile.TemporaryDirectory(prefix="robocare-ue-") as stage:
            candidate = Path(stage).resolve() / "RoboCareRenderer/RoboCareRenderer.uproject"
            shutil.copytree(SOURCE, candidate.parent)
            build_project(engine, candidate)
            validate_project(candidate, host)
            project = store / "RoboCareRenderer/RoboCareRenderer.uproject"
            shutil.copytree(SOURCE, project.parent, dirs_exist_ok=True)
            shutil.copytree(candidate.parent / "Binaries", project.parent / "Binaries", dirs_exist_ok=True)
    links["RoboCareRenderer.uproject"] = project
    for name in links:
        link = store / name
        if link.exists() and not link.is_symlink():
            raise ValueError(f"Refusing to replace existing file or directory {link}")
    for name, target in links.items():
        link = store / name
        if link.is_symlink():
            if link.resolve() == target:
                continue
            link.unlink()
        link.symlink_to(target)
    for old in [store / "share", *store.glob("lib[0-9]*")]:
        if old.is_symlink() and old.name not in links:
            old.unlink()
    print("Local RoboCareRenderer installation verified. Run ./robocare.sh check --renderer lumen --tasks pilot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor", type=Path, help="Engine/Binaries/Linux/UnrealEditor")
    parser.add_argument("--prebuilt", type=Path, help="Use an existing build of the bundled RoboCareRenderer.uproject")
    parser.add_argument("--lib", type=Path, action="append", default=[], help="Additional UE runtime library directory")
    parser.add_argument("--share", type=Path, help="Additional XDG data directory for Vulkan")
    args = parser.parse_args()
    try:
        install(args.editor, args.prebuilt, args.lib, args.share)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
