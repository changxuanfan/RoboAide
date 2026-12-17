"""The stool's feet can rest on either surface at the edge of the rug."""

from .local import Service


class StoolService(Service):
    def released(self, b, item, surface):
        if item == "craft_stool_stool" and surface == "world":
            surface = "floor_and_rug"
            if surface not in self.masks:
                self.masks[surface] = self.group(b, "world") | self.group(b, "rug_rug")
        return super().released(b, item, surface)
