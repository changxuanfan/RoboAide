"""Track rigid free cargo on the cart. A hinged flap rotates about its own retained pack."""
from .handling import Handling, prepare

__all__ = ["StockedCart", "prepare"]


class StockedCart(Handling):
    def initialize(self, b):
        super().initialize(b)
        retained = b.model.body_rootid[self.supplies] == self.supplies
        self.supplies = self.supplies[retained]
        self.cart_local = self.cart_local[retained]
        if not len(self.supplies) or b.model.body("cart_wipes_pack").id not in self.supplies:
            raise ValueError("No stocked wipe pack to retain.")
