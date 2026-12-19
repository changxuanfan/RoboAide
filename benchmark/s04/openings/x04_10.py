from benchmark.home.openings import configure

from .apartment import MIRROR, TUBE, bedside_cluster


def prepare(b, setup):
    configure(b, setup, dict(stage={TUBE: [-2.908, -.342, 1.4838]}, keep=[MIRROR, *bedside_cluster(b)]))
