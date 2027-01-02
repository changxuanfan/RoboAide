"""Electrical indicators on S03 wall plates."""

from robocare.behaviors.core import Behavior, In, Out, register


@register
class PlateIndicator(Behavior):
    """Show a contact state or dimmer output on the physical plate's own lens."""

    watch = ("level",)
    inputs = dict(level=In("observable", "closed contact or dimmed lamp brightness"))
    outputs = dict(lens=Out("emission", "plate indicator"))

    def step(self, inp, dt):
        return dict(lens=[min(1.0, max(0.0, float(inp["level"]))), 1.0, 0.08, 0.02])
