"""Isolated S04 practice line and a distinct non-resettable request for help."""

import numpy as np

from benchmark.services.measure import mask
from roboaide.physics import contacts

from .checks import device, panel

SOURCES = {
    "cord_wc_call": "cord_wc",
    "cord_shower_call": "cord_shower",
    "bath_call_panel_call": "panel",
    "bath_call_panel_pull": "panel_pull",
}
RESET = "bath_call_panel_cancel"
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


def start_line(b, setup):
    key = setup["service"]
    s = panel(b)
    reservation = s.get("_test_line")
    expected = list(TESTS.get(key, ("cord_shower",)))
    if (
        not reservation
        or reservation["sources"] != expected
        or reservation["reset"] != ("panel" if key != URGENT else None)
        or reservation["interrupted"]
        or reservation["used"]
        or s["active"]
        or s["log"]
        or s["cancel_count"]
        or s["call_count"]
        or s["press_count"]
        or any(device(b, k)["pressed"] or device(b, k)["press_count"] for k in (*SOURCES, RESET))
    ):
        raise ValueError("Expected isolated idle line and released controls")
    return {
        "seen": {k: 0 for k in (*SOURCES, RESET)},
        "station": None,
        "done": [],
        "pending": None,
        "events": 0,
        "last": None,
        "sources": expected,
        "urgent": key == URGENT,
    }


def line_status(b, d):
    """Return (violation, finished). Observe local button edges and receiver logs separately."""
    s = panel(b)
    now = float(b.t)
    if s["_test_line"]["interrupted"]:
        return True, False
    down = 0
    for k, old in d["seen"].items():
        v = device(b, k)
        down += int(v["pressed"])
        if v["press_count"] == old:
            continue
        if v["press_count"] != old + 1 or d["pending"]:
            return True, False
        if k == RESET:
            if not d["station"] or d["urgent"]:
                return True, False
            d["pending"] = ["cancel", "panel", now]
        else:
            src = SOURCES[k]
            if src not in d["sources"] or src in d["done"] or d["station"]:
                return True, False
            d["pending"] = ["call", src, now]
        d["seen"][k] = old + 1
    if down > 1 or d["events"] > len(s["log"]):
        return True, False
    for when, kind, src in s["log"][d["events"] :]:
        if not d["pending"] or d["pending"][:2] != [kind, src] or (d["last"] is not None and when <= d["last"]):
            return True, False
        if kind == "call":
            d["station"] = src
        else:
            d["done"].append(d["station"])
            d["station"] = None
        d.update(pending=None, events=d["events"] + 1, last=when)
    active = bool(d["station"])
    if (
        s["active"] != active
        or s["cancel_count"] != len(d["done"])
        or s["call_count"] != len(d["done"]) + int(active)
        or s["press_count"] != s["call_count"]
        or (active and s["last_source"] != d["station"])
        or (d["pending"] and now - d["pending"][2] > 0.011)
    ):
        return True, False
    complete = d["station"] == "cord_shower" if d["urgent"] else set(d["done"]) == set(d["sources"]) and not active
    return False, bool(complete and not down and not d["pending"])


class Terminal:
    """A pull at the low links, not an inferred edge on the upper switch."""

    def __init__(self, b, name):
        self.tip = name + "_link10"
        self.origin = b.data.body(self.tip).xipos.copy()
        self.links = mask(b.model, name + "_link09", self.tip)
        self.external = np.array(
            [
                not b.model.body(i).name.startswith(name + "_") and b.model.body_weldid[i] != 0
                for i in range(b.model.nbody)
            ]
        )
        self.external[list(b.human)] = False

    def load(self, b):
        external = np.linalg.norm(b.data.xfrc_applied[self.links, :3], axis=1).max()
        return max(float(external), contacts.table(b.model, b.data).normal_between(self.links, self.external))

    def sample(self, b, state):
        if self.load(b) > 0.1 and np.linalg.norm(b.data.body(self.tip).xipos - self.origin) > 0.001:
            state["pull_at"] = float(b.t)
        return b.t - state.get("pull_at", -1.0) <= 0.20
