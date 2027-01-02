"""Build just the public request catalog with Python 3.11+, without a package index."""

import argparse
import base64
import csv
import datetime
import hashlib
import io
import json
import re
import runpy
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "robocare_catalog"


def contents(version):
    """Keep the original relative layout inside one separate import namespace."""
    module = ROOT / "robocare/catalog.py"
    rows = runpy.run_path(str(module))["requests"]()
    index = (ROOT / "benchmark/requests.json").read_bytes()
    if rows != json.loads(index) or len(rows) != 120:
        raise ValueError("Unexpected catalog index")
    yield f"{NAME}/__init__.py", b""
    yield f"{NAME}/__main__.py", b'from .robocare.catalog import main\n\nif __name__ == "__main__":\n    main()\n'
    yield f"{NAME}/robocare/__init__.py", b""
    yield f"{NAME}/robocare/catalog.py", module.read_bytes()
    yield f"{NAME}/benchmark/requests.json", index
    for row in rows:
        path = ROOT / "benchmark" / row["file"]
        body = path.read_bytes()
        if path.name != "public.yaml" or hashlib.sha256(body).hexdigest() != row["sha256"]:
            raise ValueError(f"Unexpected input: {path}")
        yield f"{NAME}/benchmark/{row['file']}", body

    info = f"{NAME}-{version}.dist-info"
    licenses = [
        "LICENSE",
        "NOTICE",
        *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "docs/licenses").glob("*.txt")),
    ]
    license_headers = "".join(f"License-File: {name}\n" for name in licenses)
    yield (
        f"{info}/METADATA",
        (
            f"Metadata-Version: 2.4\nName: robocare-catalog\nVersion: {version}\n"
            "Summary: The 120 public RoboCare requests, without the simulator\n"
            f"Requires-Python: >=3.11\nLicense-Expression: MIT AND CC-BY-4.0\n{license_headers}\n"
            "Code: MIT. Public task text: CC BY 4.0. See the bundled notices.\n"
        ).encode(),
    )
    for leaf in licenses:
        yield f"{info}/licenses/{leaf}", (ROOT / leaf).read_bytes()
    yield f"{info}/WHEEL", b"Wheel-Version: 1.0\nGenerator: build_catalog\nRoot-Is-Purelib: true\nTag: py3-none-any\n"
    yield f"{info}/entry_points.txt", b"[console_scripts]\nrobocare-catalog = robocare_catalog.robocare.catalog:main\n"


def check_version(version, release):
    """A wheel revision may change code without changing the dated scene pack."""
    day = datetime.date.fromisoformat(release)
    calendar = f"{day.year}.{day.month}.{day.day}"
    if not re.fullmatch(re.escape(calendar) + r"(?:\.post[1-9][0-9]*)?", version):
        raise ValueError(f"Expected {calendar} with an optional positive post-release number")


def build(folder):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    descriptor = json.loads((ROOT / "robocare/data/asset_release.json").read_bytes())
    check_version(version, descriptor["version"])
    archive = io.BytesIO()
    record = io.StringIO(newline="")
    writer = csv.writer(record, lineterminator="\n")
    with zipfile.ZipFile(archive, "w") as wheel:
        for name, body in sorted(contents(version)):
            wheel.writestr(zipfile.ZipInfo(name), body, compress_type=zipfile.ZIP_DEFLATED)
            digest = base64.urlsafe_b64encode(hashlib.sha256(body).digest()).decode().rstrip("=")
            writer.writerow([name, "sha256=" + digest, len(body)])
        leaf = f"{NAME}-{version}.dist-info/RECORD"
        writer.writerow([leaf, "", ""])
        wheel.writestr(zipfile.ZipInfo(leaf), record.getvalue().encode())
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{NAME}-{version}-py3-none-any.whl"
    with path.open("xb") as stream:
        stream.write(archive.getvalue())
    print(f"{hashlib.sha256(archive.getvalue()).hexdigest()}  {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Output directory; existing wheels are not overwritten")
    build(parser.parse_args().folder)
