from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.LAP)
SETUP = dict(settle_s=1.65)


def prepare(b, setup):
    for side in "lr":
        for kind in ("brake", "shoearm", "shoe", "roller"):
            b.data.joint(f"wheelchair_{kind}_{side}").qpos[0] = 0.0
