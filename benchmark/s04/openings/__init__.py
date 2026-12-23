"""Initial conditions for bathroom requests."""
from roboaide.harness.service import OpeningSpec

OPENINGS = {
    "S04-01": OpeningSpec(),
    "S04-02": OpeningSpec(),
    "S04-03": OpeningSpec(".storage.footrests"),
    "S04-04": OpeningSpec(".glasses.prepare"),
    "S04-05": OpeningSpec(".storage.cleaning"),
    "S04-06": OpeningSpec(".handovers.wipes"),
    "S04-07": OpeningSpec(".storage.lotion"),
    "S04-08": OpeningSpec(".handovers.roll"),
    "S04-09": OpeningSpec(".storage.warmer"),
    "S04-10": OpeningSpec(".storage.bin_lid"),
    "S04-11": OpeningSpec(".storage.cases"),
    "S04-12": OpeningSpec(".handovers.parking"),
    "S04-13": OpeningSpec(".handovers.practice"),
    "S04-14": OpeningSpec(".handovers.rinsing"),
    "S04-15": OpeningSpec(".storage.side_access"),
}
