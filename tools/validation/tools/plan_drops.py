"""Select distinct drop probes without enumerating the product of all choices."""

import argparse
import json
import math
import random
from pathlib import Path


def plan(spec, budget, seed):
    """Return a deterministic sample, covering each marginal at least once."""
    axes = [spec[key] for key in ("objects", "supports", "heights_m")]
    for axis in axes:
        if not isinstance(axis, list) or not axis:
            raise ValueError("each axis needs a nonempty list")
    for v in axes[0] + axes[1]:
        if not isinstance(v, str) or not v.strip():
            raise ValueError("object and support point IDs must be nonempty strings")
    if not all(type(h) in (int, float) and 0 < h < math.inf for h in axes[2]):
        raise ValueError("heights must be positive finite metres")
    if any(len(set(a)) != len(a) for a in axes):
        raise ValueError("duplicate axis entry")
    counts = [len(a) for a in axes]
    required, capacity = max(counts), math.prod(counts)
    if not required <= budget <= capacity:
        raise ValueError(f"choose a budget between {required} and {capacity}")

    rng = random.Random(seed)
    order = [rng.sample(range(n), n) for n in counts]
    chosen = {}
    for i in range(required):
        # The largest axis does not repeat during the coverage pass.
        indices = tuple(seq[i % len(seq)] for seq in order)
        chosen[indices] = "cover"
    if budget > required:
        # A sample of `budget` unique codes contains at most `required` overlaps.
        # Large populations stay lazy when the requested sample is small.
        for code in rng.sample(range(capacity), budget):
            pair, h = divmod(code, counts[2])
            obj, support = divmod(pair, counts[1])
            chosen.setdefault((obj, support, h), "extra")
            if len(chosen) == budget:
                break
    return {
        "seed": seed,
        "population": capacity,
        "planned": len(chosen),
        "cases": [
            dict(object=axes[0][i], support=axes[1][j], height_m=axes[2][k], why=why)
            for (i, j, k), why in chosen.items()
        ],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inventory", type=Path)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    try:
        result = plan(json.loads(args.inventory.read_text(encoding="utf-8")), args.budget, args.seed)
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        ap.error(str(exc))
    print(json.dumps(result, indent=2))
