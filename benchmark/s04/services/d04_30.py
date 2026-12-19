from .tile import STOOL


def prepare(b, setup):
    b.data.joint(STOOL + "_free").qpos[:3] = [3.11, 1.72, 0.0007]
