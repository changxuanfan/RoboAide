from .openings import configure
from .practice import SERVICE, PracticeReceiver


def receiver(b, setup):
    local = b.sim.rooms["home"].behaviors.get("practice_intercom")
    if (
        "call" in b.sim.behaviors
        or not isinstance(local, PracticeReceiver)
        or local is not b.sim.behaviors.get("practice_intercom")
        or SERVICE.get(setup["service"]) != local.p["reservation"]
    ):
        raise ValueError("Missing dedicated simulated practice installation")
    return local


def prepare(b, setup):
    unit = receiver(b, setup)
    unit.reserve(setup["service"])
    endpoints = set()
    for group in ("call", "cancel"):
        endpoints.update(value.rsplit(".", 1)[0] for value in unit._bind[group].values())
    m = b.model
    keep = [m.body(int(m.jnt_bodyid[m.joint(n).id])).name for n in sorted(endpoints)]
    configure(b, setup, dict(keep=keep))


def begin_capture(b, setup):
    unit = receiver(b, setup)
    unit.arm(setup["service"])
    b.accept_previous_sounds = unit.previous
