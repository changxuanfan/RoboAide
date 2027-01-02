"""Install one trusted locally built RM wheel beside the checkout and compile its scheduler."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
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
        stage.rename(target)


if __name__ == "__main__":
    main()
