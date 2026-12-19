"""Build the optional RaFrame project against a local Unreal Editor installation."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "accelerators/lumen/RaFrame"


def executable(path):
    path = path.expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError(f"Not an executable file {path}")
    return path


def install(editor, prebuilt=None, libs=(), share=None):
    editor = executable(editor)
    engine = editor.parents[2]
    store = ROOT / ".cache/unreal"
    store.mkdir(mode=0o700, exist_ok=True, parents=True)
    if prebuilt:
        project = prebuilt.expanduser().resolve(strict=True)
    else:
        project = store / "RaFrame/RaFrame.uproject"
        shutil.copytree(SOURCE, project.parent, dirs_exist_ok=True)
        build = executable(engine / "Build/BatchFiles/Linux/Build.sh")
        subprocess.run(
            [
                build,
                "RaFrameEditor",
                "Linux",
                "Development",
                f"-Project={project}",
                "-NoEngineChanges",
                "-NoUBA",
                "-MaxParallelActions=6",
            ],
            cwd=engine.parent,
            check=True,
        )
    if project.name != "RaFrame.uproject":
        raise ValueError("Choose RaFrame.uproject")
    binary = project.parent / "Binaries/Linux"
    for src in SOURCE.rglob("*"):
        if src.is_file() and src.read_bytes() != (project.parent / src.relative_to(SOURCE)).read_bytes():
            raise ValueError(f"Rebuild the current RaFrame source. Mismatch in {src.name}")
    built = json.loads((binary / "UnrealEditor.modules").read_bytes())
    host = json.loads((editor.parent / "UnrealEditor.modules").read_bytes())
    if not host.get("BuildId") or host["BuildId"] != built.get("BuildId"):
        raise ValueError("The RaFrame module and Unreal Editor build IDs differ")
    if not (binary / built["Modules"]["RaFrame"]).is_file():
        raise ValueError("Missing RaFrame binary")
    links = {"UnrealEditor": editor, "RaFrame.uproject": project}
    for i, path in enumerate(libs):
        links[f"lib{i + 1}"] = path.expanduser().resolve(strict=True)
    if share:
        links["share"] = share.expanduser().resolve(strict=True)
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
    print("Local RaFrame installation verified. Run ./ra check --renderer lumen --tasks pilot")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor", type=Path, help="Engine/Binaries/Linux/UnrealEditor")
    parser.add_argument("--prebuilt", type=Path, help="Use an existing build of the bundled RaFrame.uproject")
    parser.add_argument("--lib", type=Path, action="append", default=[], help="Additional UE runtime library directory")
    parser.add_argument("--share", type=Path, help="Additional XDG data directory for Vulkan")
    args = parser.parse_args()
    try:
        install(args.editor, args.prebuilt, args.lib, args.share)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
