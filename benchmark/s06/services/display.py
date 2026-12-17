"""The family display has two real supports in a shared gap, in either order."""
from .apartment import Transfer, prepare

__all__ = ["Display", "prepare"]


class Display(Transfer):
    def initialize(self, b):
        super().initialize(b)
        # The planter and bottom block define the gap. The two upper blocks
        # are independent free bodies, subject to the same movement guard.
        for name in ("s06/bench_tower_1_body", "s06/bench_tower_2_body"):
            index = b.model.body(name).id
            self.spares[index] = b.data.xpos[index].copy()

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        if not ok:
            return False, bad
        d = b.data
        left, right = sorted(d.body(name).xipos[0] for name in self.setup["preserve"])
        frame, calendar = (d.body(name).xipos for name in ("s06/shelf_photo_frame", "s03/console_calendar_body"))
        distinct = abs(frame[0]-calendar[0]) > .10
        between = all(left < p[0] < right for p in (frame, calendar))
        return distinct and between, bad
