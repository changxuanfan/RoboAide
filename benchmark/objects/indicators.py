"""Local electrical and mechanical readouts. No indication is a proxy for work performed."""

from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class CircuitIndicator(Behavior):
    """Indicator connected across the switched circuit. No plug/load model is implied."""

    watch = ("live",)
    inputs = dict(live=In("observable", "rocker closed"))
    outputs = dict(led=Out("emission", "live indicator"))

    def step(self, inp, dt):
        return dict(led=[float(inp["live"]), 1.0, 0.08, 0.02])


@register
class MeterCounter(Behavior):
    """One count per completed meter excursion. The hopper has no grain simulation."""

    inputs = dict(meter=In("joint_pos", "travel of the geared measuring slide"))
    outputs = dict(display=Out("text", "completed meter strokes"))
    observables = dict(strokes=Obs("int", "", "number of full strokes since reset"))

    def setup(self, info):
        self.lo, self.hi = info["meter"]["range"]
        self.s.update(strokes=0, armed=False)

    def step(self, inp, dt):
        fraction = (inp["meter"] - self.lo) / (self.hi - self.lo)
        if fraction < 0.1:
            self.s["armed"] = True
        elif self.s["armed"] and fraction > 0.9:
            self.s["armed"] = False
            self.s["strokes"] += 1
        return dict(display=f"{self.s['strokes']:03d}")
