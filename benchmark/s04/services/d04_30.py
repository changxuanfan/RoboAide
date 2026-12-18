from .tile import STOOL

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": 0.8}
OPTIONS = {"robot_pose": [3.05, 2.2, 180.0]}


def prepare(b, setup):
    b.data.joint(STOOL + "_free").qpos[:3] = [3.11, 1.72, 0.0007]
