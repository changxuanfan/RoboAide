"""Only an answered outgoing call on the simulated desk phone counts."""

from . import reading as r
from .device_clear import clear_g1

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.8)


def answered(a, b):
    active, forbidden = r.phone(a, b)
    phone = b.sim.behaviors["phone"]
    state = phone.s
    target = str(phone.p["contacts"]["p1"][1])
    connected = state["line"] == "connected" and state["connected_to"] == phone.dir[target]
    # A connected call must have been outgoing. Ringback is not an answer.
    if state["line"] == "ringback" and state["dialed"] == target:
        a.state["outgoing"] = True
    elif not active:
        a.state["outgoing"] = False
    return (
        active and connected and a.state["outgoing"] and clear_g1(b),
        forbidden or state["ringing"],
    )


def begin(b, setup):
    return r.Monitor(b, answered, outgoing=False)
