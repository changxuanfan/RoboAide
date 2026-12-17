"""Only the empty glider is eligible for a parking lever operation."""

import numpy as np

from .handling import Handling, prepare

__all__ = ["Bedside", "prepare"]


def _parts(model, *names):
    ids = [model.body(name).id for name in names]
    physical = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    indices = np.flatnonzero(np.isin(model.geom_bodyid, ids) & physical)
    return indices, model.geom_aabb[indices]


def _footprints(data, parts):
    """Axis-aligned floor projections of the moving collision boxes."""
    indices, bounds = parts
    axes = data.geom_xmat[indices].reshape(-1, 3, 3)[:, :2]
    centers = data.geom_xpos[indices, :2] + np.einsum("ijk,ik->ij", axes, bounds[:, :3])
    spans = np.einsum("ijk,ik->ij", np.abs(axes), bounds[:, 3:])
    return centers - spans, centers + spans


def _clear(data, chair, pillow):
    lo, hi = _footprints(data, chair)
    start, end = _footprints(data, pillow)
    # Reserve the seat, arms and space under the mechanism. A pillow can
    # move anywhere else. Its individual curved sections keep separate bounds.
    return not np.any(np.all((start < hi.max(axis=0)) & (end > lo.min(axis=0)), axis=1))


class Bedside(Handling):
    def initialize(self, b):
        super().initialize(b)
        if "cart" in self.goals:
            retained = b.model.body_rootid[self.supplies] == self.supplies
            self.supplies = self.supplies[retained]
            self.cart_local = self.cart_local[retained]
        self.chair_parts = _parts(b.model, "glider_base", "glider_seat")
        if getattr(b, 'family_key', None) == 'D06-26':
            self.basket_parts = _parts(b.model, 'clean_laundry_basket_body')
        self.pillow_parts = _parts(b.model, "nursing_pillow_body")

    def landing(self, b, name):
        if not super().landing(b, name):
            return False
        if name != 'clean_laundry_basket_body' or not hasattr(self, 'basket_parts'):
            return True
        # Require the whole footprint outboard of both arms and clear of the
        # front/rear runner envelope. Project each world bound onto local X.
        direction = b.data.body('glider_base').xmat.reshape(3, 3)[:2, 0]
        def span(parts):
            lo, hi = _footprints(b.data, parts)
            c, radius = ((hi + lo) / 2) @ direction, ((hi - lo) / 2) @ abs(direction)
            return (c - radius).min(), (c + radius).max()
        left, right = span(self.chair_parts)
        first, last = span(self.basket_parts)
        return bool(first > right + .01 or last < left - .01)

    def device(self, b, name):
        if name == "chair":
            steady = abs(b.obs("glider.glide_mm")) < 3 and abs(b.data.joint("glider_glide").qvel[0]) < .01
            lock = b.obs("glider.locked") and b.data.eq_active[b.model.equality("glider_glide_lock").id]
            return lock and steady and _clear(b.data, self.chair_parts, self.pillow_parts), False
        return super().device(b, name)
