"""Archive or restore a single depth NPY outside a run. See docs/depth-archive.md."""

import argparse
import json
import sys
from pathlib import Path

import zstandard as zstd

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare.harness.depth_archive import (
    HEADER,
    MAGIC,
    MAX_BYTES,
    SCALES,
    SHA,
    UNITS_PER_M,
    depth,
    header,
    pack,
    unpack,
    verify,
)

__all__ = [
    "HEADER",
    "MAGIC",
    "MAX_BYTES",
    "SCALES",
    "SHA",
    "UNITS_PER_M",
    "depth",
    "header",
    "main",
    "pack",
    "unpack",
    "verify",
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("pack", "restore"))
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, help="New file; existing paths are never replaced")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--lossless", action="store_true", help="Preserve the entire NPY (default)")
    mode.add_argument("--quantize", action="store_true", help="Opt in to approximate depth for a known camera role")
    parser.add_argument("--role", help="head (10 mm) or wrist (1 mm); any other role stays lossless")
    args = parser.parse_args(argv)
    if args.action == "restore" and (args.quantize or args.lossless or args.role):
        parser.error("Restore uses the scale stored in the archive")
    try:
        with args.source.open("rb") as f:
            raw = f.read(MAX_BYTES + (1 << 20) + 1)
        if len(raw) > MAX_BYTES + (1 << 20):
            raise ValueError("Input exceeds the archive size limit")
        if args.action == "pack":
            scale = UNITS_PER_M.get(args.role, 0)
            blob = output = pack(raw, scale if args.quantize else 0)
        else:
            blob = raw
            output = unpack(blob)
        _, scale, h, w, invalid, _ = HEADER.unpack_from(blob)
        with args.destination.open("xb") as f:
            f.write(output)
    except (OSError, ValueError, EOFError, zstd.ZstdError) as exc:
        parser.error(str(exc))
    print(
        json.dumps(
            dict(
                lossless=not scale,
                spacing_mm=1000 / scale if scale else None,
                shape=[h, w],
                nan_pixels=invalid,
                input_bytes=len(raw),
                output_bytes=len(output),
            )
        )
    )


if __name__ == "__main__":
    main()
