"""Dining services using the lounge coffee table assembly."""
from .visits import COFFEE_TRAY, DRY, LOUNGE, ROUND, Visit


class TableVisit(Visit):
    def supported(self, backend, item, supports):
        if item in (*DRY, *ROUND) and LOUNGE in supports:
            supports = list(supports)
            model = backend.model
            table = model.body_rootid[model.body(LOUNGE).id]
            for surface in ("s03/ct_napkin_body", COFFEE_TRAY):
                # The folded napkin is rigidly attached to this table. Motion
                # of a loose tray instead requires a separate load witness.
                if (model.body_rootid[model.body(surface).id] == table
                        or super().supported(backend, surface, [LOUNGE])):
                    supports.append(surface)
        return super().supported(backend, item, supports)
