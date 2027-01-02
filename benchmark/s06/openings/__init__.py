"""Nursery service openings."""

from robocare.harness.service import OpeningSpec

OPENINGS = {f"S06-{i:02d}": OpeningSpec(".handling.prepare") for i in range(1, 16)}
