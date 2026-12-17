"""S05 contact history. Mechanical screen only; this is not a child force safety certification."""

from collections import Counter

import numpy as np

from roboaide.physics import contacts
from roboaide.resident import handover


def distinct_rows(table, indices):
    """Count active live rows and unmatched recorded rows, one-to-one.

    During the sleep transition one contact may be both live and recorded.
    Keep same-source multiplicity. Never combine merely similar forces, a
    repeated geom pair, or separate contact points on the same finger.
    """
    active = [int(i) for i in indices if table.active[i]]
    if not active or not hasattr(table, "live"):
        return active
    recorded = [i for i in active if table.live[i] < 0]
    if not recorded or len(recorded) == len(active):
        return active

    def identity(i):
        return tuple(
            np.asarray(getattr(table, field)[i]).tobytes()
            for field in ("geom", "flex", "vert", "elem", "body", "tree", "dist", "pos", "frame")
        ) + (table.force(i).tobytes(),)

    live = [i for i in active if table.live[i] >= 0]
    remaining = Counter(identity(i) for i in live)
    keep = list(live)
    for i in recorded:
        key = identity(i)
        if remaining[key]:
            remaining[key] -= 1
        else:
            keep.append(i)
    return sorted(keep)


def signed_load(b, cargo, support):
    """S05 only: preserve signed vertical force while excluding exact sleep copies."""
    if (cargo & support).any():
        raise ValueError("Overlapping load masks")
    tab = contacts.table(b.model, b.data)
    total = 0.0
    for i in distinct_rows(tab, tab.rows_between(cargo, support)):
        sign = 1 if cargo[tab.body[i, 1]] else -1
        total += sign * float(tab.frame[i, 2::3] @ tab.force(i)[:3])
    return total


def masks(b):
    people = np.zeros(b.model.nbody, bool)
    robot = people.copy()
    people[list(b.human)] = True
    robot[list(b.robot_bodies)] = True
    return people, robot


def monitor(s, b):
    from .local import HAT, PALM

    if not hasattr(s, "people"):
        s.people, s.robot_links = masks(b)
        s.permitted = None
        if s.k in PALM:
            s.permitted = b.model.body(PALM[s.k]).id
        elif s.k == 25:
            s.permitted = b.model.body(HAT).id
    st = s.state
    tab = contacts.table(b.model, b.data)
    a, z = tab.body.T
    outside = (s.people[a] ^ s.people[z]) & tab.active
    violations = []
    pressure = fingers = 0.0
    raw = np.flatnonzero(outside)
    rows = distinct_rows(tab, raw)
    if len(raw) > len(rows):
        st["max_sleep_overlap"] = max(st.get("max_sleep_overlap", 0), len(raw) - len(rows))
    for i in rows:
        person, item = int(a[i]), int(z[i])
        if s.people[item]:
            person, item = item, person
        name = s.names[person]
        if s.robot_links[item]:
            violations.append("direct robot contact")
        elif item == s.permitted:
            if s.k == 25:
                if name != "mc_head" or tab.pos[i, 2] < 1.217:
                    violations.append("outside crown")
            elif not s.group(b, "palm")[person]:
                violations.append("outside offered hand")
            force = max(0.0, float(tab.force(i)[0]))
            pressure += force
            if "finger" in name:
                fingers += force
        elif item != 0 or not any(word in name for word in ("foot", "toe", "heel")):
            violations.append("non-authorized external contact")
    if s.permitted is not None:
        st["peak_contact_N"] = max(st.get("peak_contact_N", 0.0), pressure)
        st["peak_finger_N"] = max(st.get("peak_finger_N", 0.0), fingers)
        # Relative load checks reject a pushed or pinched item, not just a positive vertical sum.
        weight = b.model.body_mass[s.permitted] * -b.model.opt.gravity[2]
        if pressure > 2.0 * weight or fingers > weight:
            violations.append("unsupported contact load")
    if violations:
        st.setdefault("first_contact_violation", violations[0])
    return bool(violations)


def received(s, b, item):
    """Only an independently supported article inside the offered right-hand zone counts."""
    if not s.released(b, item, "palm"):
        return False
    site = handover.sites(b.resident.human, b.data)["receive.R"]
    if site["mat"][2, 2] < 0.70:
        return False
    return handover.in_grasp_zone(b.model, b.data, b.resident.human, "R", item)["ok"]
