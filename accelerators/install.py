"""Install one trusted locally built RM wheel beside the checkout and compile its scheduler."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = (
    "accelerators/rm/build.py",
    "accelerators/rm/clang++.sh",
    "accelerators/rm/lock.json",
    "accelerators/rm/A-to-RM.patch",
    "accelerators/devices/build.py",
    "accelerators/devices/dispatch.pyx",
)


def record(stage, target):
    """Checksum lines for the build inputs and for every library, under the names they have once stage becomes target."""
    files = [ROOT / name for name in INPUTS]
    files += sorted((ROOT / "accelerators/devices").glob("*.pxi"))
    files += sorted((ROOT / "robocare/physics").glob("_accelerated*.so"))
    rows = [(path.relative_to(ROOT), path) for path in files]
    libraries = sorted(path for path in (stage / "mujoco").rglob("*.so*") if path.is_file() and not path.is_symlink())
    rows += [(target.relative_to(ROOT) / path.relative_to(stage), path) for path in libraries]
    return "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n" for name, path in rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--link-mode", choices=("ThinLTO", "standard"), help="Recorded beside the engine")
    args = parser.parse_args()
    target = ROOT / ".runtime/mujoco"
    if target.exists():
        parser.error("Use a fresh checkout or move the existing .runtime/mujoco directory first.")
    wheel = args.wheel.resolve(strict=True)
    if not wheel.name.startswith("mujoco_core-4.2.0+robocare.rm-"):
        parser.error("Expected a pinned RoboCare RM wheel")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        stage = Path(tmp) / "stage"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-index",
                "--no-compile",
                "--target",
                stage,
                wheel,
            ],
            check=True,
        )
        subprocess.run(
            [sys.executable, "accelerators/devices/build.py", "build_ext", "--inplace", "--force"], cwd=ROOT, check=True
        )
        probe = (
            "from pathlib import Path; import sys; from robocare import acceleration as a; "
            "a.LOCAL=Path(sys.argv[1]); print(a.configure('rm'))"
        )
        subprocess.run(
            [sys.executable, "-c", probe, str(stage)], cwd=ROOT, env=dict(os.environ, MUJOCO_GL="disable"), check=True
        )
        # Complete the directory before it gets its name. An interrupted installation leaves nothing behind.
        shutil.copy2(wheel, stage)
        if args.link_mode:
            (stage / "link-mode").write_text(args.link_mode + "\n")
        (stage / "build.sha256").write_text(record(stage, target))
        stage.rename(target)


if __name__ == "__main__":
    main()
