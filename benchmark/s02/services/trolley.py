"""Cart movement and retained cargo checks for the dining services."""
import numpy as np

from .meals import CARGO, TIN_LID, TROLLEY

# trolley_oak has 452 x 352 mm trays, at z=.128, .428 and .728 m in the
# trolley frame. Use the deck outline, not instantaneous contact or load.
HALF_DECK = np.array([.226, .176])
BOTTOM = .128
TOP = .728


class CartTrip:
    def __init__(self, n, b, setup):
        prefix = "s02/" if n == 10 else ""
        self.cart = prefix + TROLLEY
        self.load = [b.model.body(prefix + item).id for item in (*CARGO, TIN_LID)] if n != 13 else []
        super().__init__(n, b, setup)

    def sample(self, b):
        if "cart_start" not in self.state:
            self.state["cart_start"] = self.x(b, self.cart)[:2].tolist()
        super().sample(b)

    def check(self, b):
        ok, unsafe = super().check(b)
        frame = b.data.body(self.cart)
        if self.load:
            local = (b.data.xipos[self.load] - frame.xpos) @ frame.xmat.reshape(3, 3)
            if np.any(np.abs(local[:, :2]) > HALF_DECK) or np.any(local[:, 2] < BOTTOM):
                return False, True
        if not ok:
            return ok, unsafe
        # The kitchen endpoint already demands at least a quarter metre of
        # travel toward the peninsula. Mirror that allowance around 1/3 m.
        delta = frame.xipos[:2] - self.state["cart_start"]
        return np.linalg.norm(delta) <= 2 / 3 - 1 / 4, unsafe
