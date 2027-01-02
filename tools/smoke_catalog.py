"""Check the real source or installed catalog CLI against the checkout. No simulator or network."""

import argparse
import json
import subprocess
import sys
import sysconfig
import tempfile
import tomllib
from collections import Counter
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def smoke(installed):
    with tempfile.TemporaryDirectory() as temp:
        cwd = temp if installed else ROOT
        command = [sys.executable, "-B", "-S", str(ROOT / "src/robocare/catalog.py")]
        if installed:
            expected = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
            actual = metadata.version("robocare-catalog")
            if actual != expected:
                raise ValueError(
                    f"Installed robocare-catalog {actual}, expected {expected}. Install the matching wheel."
                )
            command = [sys.executable, "-IB", "-m", "robocare_catalog"]

        def run(*args, status=0):
            proc = subprocess.run([*command, *args], cwd=cwd, capture_output=True, encoding="utf-8", timeout=30)
            if proc.returncode != status:
                raise RuntimeError(f"{args} returned {proc.returncode}: {proc.stderr}")
            return proc.stdout

        result = run("--check")
        rows = json.loads(run("--json"))
        reference = json.loads((ROOT / "benchmark/requests.json").read_text(encoding="utf-8"))
        if rows != reference or len({row["id"] for row in rows}) != 120:
            raise ValueError("Request export differs from the source")
        counts = Counter(row["scene"] for row in rows)
        if counts != {"home": 30, **{f"s{i:02}": 15 for i in range(1, 7)}}:
            raise ValueError("Unexpected request distribution")
        for key in ("S02-10", "H03-03"):
            row = next(row for row in rows if row["id"] == key)
            output = run("--show", key)
            if any(row[field] not in output for field in ("id", "robot", "opening", "instruction")):
                raise ValueError(f"Incomplete request display: {key}")
        run("--show", "S99-99", status=2)
        if installed:
            command = [str(Path(sysconfig.get_path("scripts")) / "robocare-catalog")]
            if run("--check") != result:
                raise ValueError("Console command differs from the module")
        print(result.strip())
        print("PASS: JSON export, two requests, unknown ID" + (", installed command" if installed else ""))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true", help="Check the standalone catalog wheel instead of source")
    smoke(parser.parse_args().installed)
