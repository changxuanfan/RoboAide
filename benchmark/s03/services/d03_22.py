"""Memory only. The local device has no bound arm identity, so also inspect contact."""

from benchmark.services.equipment import released
from roboaide.physics import contacts

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.8)


def memory_only(a, b):
    shown, bad = r.recall(a, b)
    s = b.sim.behaviors["bp"].s
    bad = bad or s["cuff_on_arm"] or s["phase"] in ("selftest", "inflate", "deflate", "result")
    table = contacts.table(b.model, b.data)
    for i, j in table.body[table.active]:
        if i in b.human and j in a.state["cuff"] or j in b.human and i in a.state["cuff"]:
            bad = True
            break
    if not a.state["memory"]:
        shown = shown and s["text"] == "M ---"
    return shown and released(b, living=True), bad


def begin(b, setup):
    cuff = tuple(i for i in range(b.model.nbody) if b.model.body(i).name.startswith("blood_pressure_cuff_tubed_"))
    if not cuff:
        raise ValueError("The cuff is missing from this scene")
    return r.Monitor(b, memory_only, memory=list(b.sim.behaviors["bp"].s["memory"]), cuff=cuff)
