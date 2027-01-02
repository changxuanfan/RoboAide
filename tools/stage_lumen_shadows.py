"""Prepare a private Linux UE 5.9 shadow shader variant. Never write to the source engine."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path


def stage(editor, dest):
    engine = editor.resolve(strict=True).parents[2]
    if editor.resolve() != engine / "Binaries/Linux/UnrealEditor":
        raise ValueError("expected the Linux UnrealEditor executable")
    version = json.loads((engine / "Build/Build.version").read_bytes())
    if (version["MajorVersion"], version["MinorVersion"]) != (5, 9):
        raise ValueError("expected Unreal Engine 5.9")
    dest = dest.absolute()
    if dest.exists() or dest.is_symlink() or engine in dest.resolve().parents:
        raise ValueError("use a new directory outside Engine")
    shader = Path("Shaders/Private/VirtualShadowMaps/VirtualShadowMapBuildPerPageDrawCommands.usf")
    text = (engine / shader).read_bytes()
    original = b"#define MARKING_JOB_QUEUE_SIZE (NUM_THREADS_PER_GROUP * 2U)"
    if text.count(original) != 1:
        raise ValueError("unsupported VSM shader")
    # UE 5.9 uses 64 threads and uint2 entries. Increase the transient
    # per-group queue from 1 to 8 KiB without changing the overflow path.
    replacement = original.replace(b"* 2U", b"* 16U")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        target = Path(temp) / "private"
        for subdir in ("", "Binaries", "Binaries/Linux"):
            here = target / "Engine" / subdir
            here.mkdir(parents=True)
            for entry in (engine / subdir).iterdir():
                relative = entry.relative_to(engine).as_posix()
                if relative in ("Binaries", "Binaries/Linux"):
                    continue
                if relative in ("Intermediate", "Saved"):
                    (here / entry.name).mkdir()
                elif relative == "Shaders":
                    shutil.copytree(entry, here / entry.name)
                    (target / "Engine" / shader).write_bytes(text.replace(original, replacement))
                elif relative in ("Binaries/Linux/UnrealEditor", "Binaries/Linux/ShaderCompileWorker"):
                    shutil.copy2(entry, here)
                else:
                    (here / entry.name).symlink_to(entry)
        target.rename(dest)
    return dest / "Engine/Binaries/Linux/UnrealEditor"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("editor", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    print(stage(args.editor, args.dest))
