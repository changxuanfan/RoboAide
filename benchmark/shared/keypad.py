"""Digital clock and local keypad feedback for the compact handset.

The display never initiates a call, consumes an alert, or implies a connection.
Alarm registration, when present, is an independent reader of the same button.
"""

from robocare.behaviors.core import In, Obs, register
from robocare.behaviors.devices import Clock
from robocare.behaviors.events import ordered_presses

KEYS = (*"0123456789", "star", "hash", "call", "hangup", "up", "down", "vol_up", "vol_down", "sos")


@register
class KeypadDisplay(Clock):
    """Render digits, local state and alarm key feedback on the existing clock LCD."""

    every_s = 0.02
    ordered_inputs = ("keys",)
    inputs = dict(keys=In("observable", "cumulative press counts by key", many=True), t=In("time"))
    observables = dict(
        Clock.observables,
        display_text=Obs("str", "", "visible text on the LCD"),
        digits=Obs("str", "", "local dial buffer, maximum 16 characters"),
        volume=Obs("int", "", "local volume level from zero to nine"),
        last_key=Obs("str", "", "last key accepted by the LCD"),
    )

    def setup(self, info):
        self.s.update(digits="", display_text="", volume=5, last_key="", _seen={}, _until=-1.0, _status="", _page=0)
        return super().setup(info)

    def step(self, inp, dt):
        out = super().step(inp, dt)
        s = self.s
        t = float(inp.get("t", 0.0))
        for key in ordered_presses(s, inp.get("keys", {}), s["_seen"]):
            s.update(last_key=key, _until=t + 4.0, _status="")
            if key == "hangup":
                s.update(digits="", _until=-1.0, _page=0)
            elif key.isdigit() or key in ("hash", "star"):
                symbol = {"hash": "#", "star": "*"}.get(key, key)
                s["digits"] = (s["digits"] + symbol)[-16:]
            elif key in ("up", "down"):
                s["_page"] = (s["_page"] + (1 if key == "down" else -1)) % 3
                s["_status"] = ("Clock", "Dial", "Volume")[s["_page"]]
                # The volume menu stays open through a handoff. Transient key feedback still expires.
                if s["_page"] == 2:
                    s["_until"] = None
            elif key in ("vol_up", "vol_down"):
                s["volume"] = min(9, max(0, s["volume"] + (1 if key == "vol_up" else -1)))
                s["_status"] = "VOL " + str(s["volume"])
            elif key == "call":
                s["_status"] = "Offline" if s["digits"] else "No number"
            elif key == "sos":
                s["_status"] = "SOS key"
        if s["_until"] is not None and t >= s["_until"]:
            s.update(_status="", digits="", _page=0)
        s["display_text"] = out["text"] = s["_status"] or s["digits"][-9:] or s["time_text"]
        return out


def feedback(rows, prefix):
    """Upgrade a fully mounted clock handset, preserving the clock and all key sensors."""
    name = prefix + "_screen"
    keys = {k: f"{prefix}_{k}.press_count" for k in KEYS}
    names = {item["name"] for item in rows}
    if all(f"{prefix}_{k}" in names for k in KEYS):
        for item in rows:
            if item["name"] == name and item["type"] == "Clock":
                item["type"] = "KeypadDisplay"
                item["bind"]["keys"] = keys
