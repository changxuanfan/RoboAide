from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA, wet_garment=True)
SETUP = dict(settle_s=1.8)


def prepare(b, setup):
    r.dryer(b)
