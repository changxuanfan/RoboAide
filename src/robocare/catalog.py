"""Explore the public RoboCare requests without a simulator installation."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

# The standalone catalog wheel contains only this module and the public files.
_base = Path(__file__).resolve().parent.parent
ROOT = (_base.parent if _base.name == "src" else _base) / "benchmark"
# Digest of the published request index.
INDEX_SHA256 = "97fe522a758f5ebfc4a1b97e22a1e14b3e84ddbeac2e8c5e5e0c7ef5176f4bae"


def services():
    """Yield the request IDs and their scene in catalog order."""
    for prefix, count in (("S", 15), ("H", 5)):
        for room in range(1, 7):
            scene = "home" if prefix == "H" else f"s{room:02}"
            for i in range(1, count + 1):
                yield f"{prefix}{room:02}-{i:02}", scene


def validate(rows):
    """Check catalog identities, robot balance, openings and source files."""
    expected = dict(services())
    if len(rows) != len(expected) or {r["id"] for r in rows} != expected.keys():
        raise ValueError("Expected one request for each of 120 services")
    assigned = Counter((r["robot"], r["id"][0]) for r in rows)
    if assigned != {(robot, p): n for robot in ("g1", "tiago_dual", "rby1a") for p, n in [("S", 30), ("H", 10)]}:
        raise ValueError("Unexpected robot assignment")
    for row in rows:
        key = row["id"]
        scene = expected[key]
        if any(type(row[k]) is not int or row[k] != n for k, n in [("starts", 1), ("ordinal", 0)]):
            raise ValueError(f"Expected one opening for {key}")
        if row["scene"] != scene or row["file"] != f"{scene}/tasks/{key.lower()}/public.yaml":
            raise ValueError(f"Invalid task path: {key}")
        task = ROOT / row["file"]
        if task.resolve(strict=True) != task or hashlib.sha256(task.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Public request changed: {key}")
        if any(not isinstance(row[k], str) or not row[k].strip() for k in ("instruction", "opening")):
            raise ValueError(f"Empty public request: {key}")


def requests():
    """Load the public requests and verify the original task files."""
    payload = (ROOT / "requests.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != INDEX_SHA256:
        raise ValueError("Public request index changed")
    rows = json.loads(payload)
    validate(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Verify the public catalog and source-file hashes")
    mode.add_argument("--show", metavar="ID", help="Print a request and its opening, for example S02-10")
    mode.add_argument("--json", action="store_true", help="Print all requests in JSON format")
    args = parser.parse_args()
    rows = requests()
    if args.check:
        print("Verified 120 public requests (90 single-room, 30 cross-room, 40 per robot). No simulation or grading.")
    elif args.show is not None:
        row = next((r for r in rows if r["id"] == args.show.upper()), None)
        if row is None:
            parser.error(f"Unknown request: {args.show}")
        print(
            f"{row['id']} | {row['scene']} | {row['robot']} | opening {row['ordinal'] + 1} of {row['starts']}\n\nOpening: {row['opening']}\n\nRequest: {row['instruction']}"
        )
        if row.get("scene_brief"):
            print("\nScene:", row["scene_brief"])
        if row.get("house_rules"):
            print("\nHouse rules:")
            for rule in row["house_rules"]:
                print("-", rule)
    elif args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        for row in rows:
            print(f"{row['id']}  {row['robot']:10}  {row['instruction']}")


if __name__ == "__main__":
    main()
