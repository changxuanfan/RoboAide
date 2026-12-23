"""Child's room services."""

from roboaide.harness.service import OpeningSpec

OPENINGS = {f"S05-{n:02}": OpeningSpec(".local.prepare") for n in range(1, 16)}
