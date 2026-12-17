"""Differentiate a supported descent to a requested lower surface from dropping a task item."""
import numpy as np

from benchmark.services.measure import load, mask
from roboaide.harness.rules import CONSTANTS
from roboaide.physics import contacts


def lost(history, height, supported, on_floor):
    # Check the landing sample before resetting the free-descent witness.
    high = history.get('unloaded_at', height)
    bad = bool(on_floor or high - height > CONSTANTS['dropped_m'][0])
    if supported:
        history.pop('unloaded_at', None)
    else:
        history['unloaded_at'] = max(height, high)
    return bad


class Custody:
    def __init__(self, b, names, aliases=None):
        m = b.model
        self.floor = np.array([i == 0 or m.body(i).name.startswith('world__cell') for i in range(m.nbody)])
        self.targets = {}
        for name in names:
            root = m.body(name).id
            label = (aliases or {}).get(name, name)
            if b._body_owner.get(root) != label:
                raise ValueError('Task cargo must match a registered free body')
            self.targets[label] = (root, mask(m, root, subtree=True), m.body_subtreemass[root] * -m.opt.gravity[2])

    def violation(self, b, state):
        tab = contacts.table(b.model, b.data)
        history = state.setdefault('custody', {})
        for name, (body, cargo, weight) in self.targets.items():
            on_floor = any(tab.active[row] and tab.dist[row] <= 0 for row in tab.rows_between(cargo, self.floor))
            supported = load(b, cargo, ~cargo) >= .2 * weight or b.robot.holds(name)
            if lost(history.setdefault(name, {}), float(b.data.xipos[body, 2]), supported, on_floor):
                state['dropped'] = name
                return True
        return False
