"""Contracts shared by the field layer and the behavior registry."""


class BindingError(Exception):
    """The binding table is wrong: a required joint/frame is missing, a name is not in the model, or two behaviours claim the same output."""


class Obs:
    """A public state quantity: type, unit, one-line description. Graders read only these."""

    __slots__ = ("type", "unit", "doc")

    def __init__(self, type, unit, doc):
        self.type, self.unit, self.doc = type, unit, doc
