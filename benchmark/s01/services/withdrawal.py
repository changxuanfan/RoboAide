"""History for accepting an already offered item without pulling the wrist."""
from math import degrees, dist

from benchmark.services.measure import held
from roboaide.resident import handover

from .bedside_history import root_neighbors, skin
from .care import joint, position
from .hand_rows import hand_forces as contact_loads
from .hand_rows import takeover
from .hand_rows import upward as load
from .trolley import TABLE, on_table
from .trolley import brakes as stored_brakes


def brakes(b):
    # The device status is sampled more slowly than the observer. A lever
    # that left its detent cannot count merely because the old bit survives.
    return stored_brakes(b) and all(
        degrees(joint(b, f'overbed_table_caster{i}_brake')) > b.sim.behaviors[f'overbed_table_brake{i}'].p['engage_deg']
        for i in range(2))


class Withdrawal:
    prelocked = False

    def prepare_offer(self, b):
        self.remember(b, 'p_wrist.R', 'wheelchair_frame_r', TABLE)
        m = b.model
        palm, fingers = handover.hand_geoms(m, b.resident.R.h, 'R')
        self.parts = {int(m.geom_bodyid[i]) for i in palm | fingers}
        self.hand = {m.body(i).name for i in self.parts}
        self.weight = float(m.body_subtreemass[m.body(self.item).id]) * 9.81
        self.guard(bool(brakes(b)) == self.prelocked and load(b, self.item, self.hand) > .7 * self.weight)
        self.data.update(locked=self.prelocked, engaged=False, landed=False, steady=False, working=False, controlled=False,
                         released_at=None, initial_normal=contact_loads(b, self.item, self.parts)[0])

    def accepted(self, b):
        d = self.data
        for name in ('p_wrist.R', 'wheelchair_frame_r', TABLE):
            self.fixed(b, name, .015)
        near = root_neighbors(b, self.item)
        self.guard(not skin(b) and not near.intersection(b.human).difference(self.parts))
        normal, shear, copies = contact_loads(b, self.item, self.parts)
        if copies:
            d["duplicates"] = d.get("duplicates", 0) + int(copies)
        self.guard(normal <= max(self.weight * 1.2, d['initial_normal'] * 1.05) and shear < .5 * self.weight)
        carrying = bool(near.intersection(b.robot_bodies) or self.key in b.robot_state()['holding'])
        locked = bool(brakes(b))
        if carrying:
            # Lock on a preceding sample, before the first pickup or grip.
            self.guard(d['locked'] and locked)
            d['engaged'] = True
            if near.intersection(self.parts) and takeover(b, self.item, self.weight):
                d['controlled'] = True
        elif not d['landed'] and near.intersection(self.parts):
            # Returning to the source invalidates the previous takeover.
            d['controlled'] = False
        if b.model.body(TABLE).id in near:
            self.guard(d['locked'] and d['controlled'])
            d['landed'] = True
        if self.prelocked or d['engaged'] or d['landed']:
            self.guard(locked)
        d['locked'] = locked
        support = bool(on_table(b, self.item) and not carrying)
        if not near.intersection(self.parts) and not carrying and not d['landed']:
            self.guard(False)
        self.guard(not near.difference(self.parts, b.robot_bodies, {b.model.body(TABLE).id}))
        if support:
            here = (position(b, self.item) - position(b, TABLE)).tolist()
            if d['released_at'] is None:
                d['released_at'] = here
            elif dist(d['released_at'], here) > .003:
                self.guard(not d['working'])
                d['released_at'] = here
                support = False
        else:
            d['released_at'] = None
        ready = held(d, 'released', support and locked, b.data.time, .4)
        if self.moved(b):
            self.guard(d['steady'])
            d['working'] = True
        if d['working']:
            self.guard(ready)
        d['steady'] = ready
        return d['working'] and ready
