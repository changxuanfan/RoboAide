"""Physical outcomes for occupied apartment services."""

from .reading import joint, upright

LOUNGE = "s03/mu_radio_"
KITCHEN = "s02/radio_sideboard_"
CHAIR = [0.95, 4.54, 180.0]


def match(a, b):
    dial = joint(b, KITCHEN + "tuning")
    level = joint(b, KITCHEN + "volume")
    turned = abs(joint(b, LOUNGE + "tuning") - a.state["tune"]) > 0.1
    ok = (
        abs(dial - a.state["tune"]) < 0.14
        and abs(level - a.state["level"]) < 0.14
        and joint(b, LOUNGE + "volume") < 0.08
        and abs(joint(b, KITCHEN + "antenna") - 1.57) < 0.2
    )
    return ok, turned or any(upright(b, n + "radio") < 0.75 for n in (LOUNGE, KITCHEN))
