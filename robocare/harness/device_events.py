"""Small recorder-only state transitions. Never forwarded to either agent."""

from operator import itemgetter

# These counters survive brief button presses. A receiver is distinct from
# its transmitter. Keep the feeder's mechanical, outlet and arrival stages.
_TV = ("command_count", "last_command", "on", "channel", "muted", "volume")
_CHANNELS = {
    "SpringReturnButton": ("press_count",),
    "RemoteControl": ("command_count", "last_command"),
    "Television": _TV,
    "S03Television": (*_TV, "subtitles"),
    "Lamp": ("lit", "on", "powered"),
    "CallSystem": ("active", "call_count", "cancel_count", "last_source"),
    "ElectricKettle": ("heating", "lever_down", "on_base", "boil_count"),
    "TableRadio": ("on", "band", "station", "playing", "volume", "tune"),
    "WaterDispenser": ("dispensing", "mode", "lock_pushed", "tray_full"),
    "S06DiaperPail": ("sealed", "count"),
    "S06WipesWarmer": ("lid_shut", "loaded", "power_on"),
    "S06SteriliserCycle": ("hood_shut", "running", "started_count", "done"),
    "S06Humidifier": ("mode", "misting"),
    "S06BottleWarmer": ("mode", "ready", "ring"),
    "S05TwoBayFeeder": ("presses", "strokes", "crossed", "arrived", "portions"),
}


def bind(sim):
    """Resolve only known device types. HOME exposes room-qualified names."""
    fast, slow = [], []
    for name, device in getattr(sim, "behaviors", {}).items():
        kind = type(device).__name__
        fields = _CHANNELS.get(kind)
        if fields:
            read = itemgetter(*fields)
            (fast if kind == "S05TwoBayFeeder" else slow).append((name, device, fields, read))
    return fast, slow


def sample(watches, previous, t, write):
    for name, device, fields, read in watches:
        values = read(device.s)
        if len(fields) == 1:
            values = (values,)
        elif "tune" in fields:
            # Quantize analogue knobs below one percent to suppress joint jitter.
            values = (*values[:-2], round(values[-2], 2), round(values[-1], 2))
        elif "crossed" in fields:
            values = tuple(sum(v) if isinstance(v, list) else v for v in values)
        if previous.get(name) != values:
            previous[name] = values
            write(
                dict(
                    type="device_state",
                    src="scene",
                    t=round(t, 6),
                    device=name,
                    state=dict(zip(fields, values, strict=True)),
                )
            )
