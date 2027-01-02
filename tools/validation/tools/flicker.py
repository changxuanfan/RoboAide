"""Rank temporal changes in one fixed, static, 8-bit grayscale crop on stdin."""

import argparse
import json
import sys


def measure(stream, width, height, frames):
    n = width * height
    if min(width, height) < 1 or n > 1024 * 1024 or frames < 3:
        raise ValueError("need at least three frames and 1 to 1,048,576 pixels per crop")
    a = b = None
    differences, residuals, levels = [], [], []
    for i in range(frames):
        c = stream.read(n)
        if len(c) != n:
            raise ValueError(f"short input at frame {i}")
        levels.append(sum(c) / n)
        if b is not None:
            differences.append(sum(abs(y - z) for y, z in zip(b, c)) / n)
        if a is not None:
            residuals.append(sum(abs(2 * y - x - z) for x, y, z in zip(a, b, c)) / (2 * n))
        a, b = b, c
    if stream.read(1):
        raise ValueError("extra data after requested frame count")
    peak = max(residuals)
    rank = (95 * len(residuals) + 99) // 100
    return dict(
        frames=frames,
        pairs=len(differences),
        centers=len(residuals),
        repeated_pairs=differences.count(0),
        mean_level_range=max(levels) - min(levels),
        adjacent_mae=sum(differences) / len(differences),
        p95_center_mae=sorted(residuals)[rank - 1],
        peak_center_mae=peak,
        first_peak_frame=residuals.index(peak) + 1 if peak else None,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--width", required=True, type=int)
    ap.add_argument("--height", required=True, type=int)
    ap.add_argument("--frames", required=True, type=int)
    args = ap.parse_args()
    try:
        result = measure(sys.stdin.buffer, args.width, args.height, args.frames)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2))
