from . import reading as r

BASE = "mahjong_case_leather_base"
TRAY = "mahjong_tray_tray"


def prepare(b, setup):
    for item in (BASE, TRAY, r.RED, r.GREEN):
        b.data.joint(item + "_free").qpos[:3] += [-0.20, 0.925, -0.298]
