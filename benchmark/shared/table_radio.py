"""Shared analogue tabletop radio. Both locations use the same printed scale and indicator."""

from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class TableRadio(Behavior):
    """Modelled channels and periodic sound events, without a broadcast stream.

    Position is a fraction of the dial. The left end of the volume range
    has a short off region. A station lights the tuning lens only inside
    its reception window. This makes detuning distinct from switching off.
    """

    every_s = 0.05
    fields = ("sound",)
    inputs = dict(
        volume=In("joint_pos", "volume knob with off at the low stop"),
        band=In("joint_pos", "two-position band switch"),
        tuning=In("joint_pos", "station dial"),
        t=In("time"),
    )
    outputs = dict(indicator=Out("emission", "station indicator behind the tuning lens"))
    observables = dict(
        on=Obs("bool", "", "volume above the off stop"),
        volume=Obs("float", "", "volume fraction"),
        band=Obs("int", "", "band switch position, zero or one"),
        tune=Obs("float", "", "tuning fraction"),
        station=Obs("int", "", "one-based channel in current band, zero between channels"),
        playing=Obs("bool", "", "powered on and tuned"),
        sound_count=Obs("int", "", "number of simulated radio sound events"),
    )
    params = dict(period_s=(5.0, "s", "minimum time before repeating a station event"))

    def setup(self, info):
        self.limits = {k: tuple(info[k]["range"]) for k in ("volume", "band", "tuning")}
        self.s.update(on=False, volume=0.0, band=0, tune=0.0, station=0, playing=False, sound_count=0, _next=-1.0)

    def step(self, inp, dt):
        def fraction(key):
            lo, hi = self.limits[key]
            return min(1.0, max(0.0, (float(inp[key]) - lo) / (hi - lo)))

        s = self.s
        volume, tune = fraction("volume"), fraction("tuning")
        band = int(fraction("band") >= 0.5)
        # Simulated presets only. Frequency reception is not a physical field.
        presets = ((0.12, 0.34, 0.58, 0.84), (0.20, 0.48, 0.78))[band]
        station = next((i + 1 for i, point in enumerate(presets) if abs(tune - point) <= 0.03), 0)
        on = volume > 0.02
        playing = on and station != 0
        if not playing or band != s["band"] or station != s["station"]:
            s["_next"] = -1.0
        if playing and inp["t"] >= s["_next"]:
            self.f["sound"].emit(self.name, "radio", time=inp["t"], loudness_db=round(35.0 + 30.0 * volume, 1))
            s["sound_count"] += 1
            s["_next"] = inp["t"] + self.p["period_s"]
        s.update(on=on, volume=volume, band=band, tune=tune, station=station, playing=playing)
        return dict(indicator=[float(playing), 1.0, 0.08, 0.02])


def radio_bindings(name):
    """Follow the asset's documented coupling with the full travel of both joints."""
    return [
        dict(
            name=name + "_dial",
            type="CoupledJoints",
            bind=dict(leader=name + "_tuning", follower=name + "_pointer", follower_spring=name + "_pointer"),
            params=dict(deadband_frac=0.0, stiffness=80.0),
        ),
        dict(
            name=name,
            type="TableRadio",
            bind=dict(
                volume=name + "_volume", tuning=name + "_tuning", band=name + "_band", indicator=name + "_led_tune"
            ),
        ),
    ]
