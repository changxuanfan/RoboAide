"""Screen a simulated rigid object's signed extents against one support panel."""
import argparse
import csv
import json
import math
from pathlib import Path


def analyze(rows, thickness):
    if not math.isfinite(thickness) or thickness <= 0:
        raise ValueError('expected a positive panel thickness in mm')
    start = previous = None
    buried = []
    crossings = []
    count = inside = 0
    for row in rows:
        t, lo, hi = (float(row[k]) for k in ('time_ms', 'low_mm', 'high_mm'))
        if not all(map(math.isfinite, (t, lo, hi))) or hi < lo:
            raise ValueError('invalid sample or reversed extents')
        if previous is not None and t <= previous:
            raise ValueError('sample times must increase')
        previous = t
        count += 1
        if row['inside'] == '0':
            start = None  # exit around an edge cannot establish a crossing
            continue
        if row['inside'] != '1':
            raise ValueError('inside must be 0 or 1')
        inside += 1
        if lo >= 0:
            start = t
        elif hi <= -thickness:
            if start is not None:
                crossings.append([start, t])
                start = None
        elif lo > -thickness and hi < 0:
            buried.append(t)
    if count < 2 or not inside:
        raise ValueError('need at least two samples and one inside the footprint')
    return dict(samples=count, inside_samples=inside,
                downward_crossings_ms=crossings, fully_buried_ms=buried)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace', type=Path)
    ap.add_argument('--thickness-mm', type=float, required=True)
    args = ap.parse_args()
    try:
        with args.trace.open(encoding='utf-8', newline='') as f:
            result = analyze(csv.DictReader(f), args.thickness_mm)
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2))
