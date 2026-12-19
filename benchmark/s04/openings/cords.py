TESTS = {"D04-04": ("cord_wc", "cord_shower"), "D04-06": ("cord_wc",), "D04-23": ("cord_wc",)}
URGENT = "D04-25"


def reserve(b, setup):
    """Bind a fresh S04-only reservation before settling, never during a call.

    The shared receiver admits a pair of distinct test stations. Restrict that
    pair *before the first poll* for single-cord drills; a disallowed station
    then interrupts the receiver even when its activation coincides with reset.
    For the request for help no reset source is authorized at all.
    """
    key = setup["service"]
    if key not in TESTS and key != URGENT:
        raise ValueError("No call permission")
    line = b.sim.behaviors["bath_call"]
    if line.s["active"] or line.s["log"]:
        raise ValueError("Line already active")
    line.reserve_test_line(("cord_wc", "cord_shower"), "panel")
    restriction = line.s["_test_line"]
    restriction["sources"] = list(TESTS[key]) if key in TESTS else ["cord_shower"]
    if key == URGENT:
        restriction["reset"] = None
