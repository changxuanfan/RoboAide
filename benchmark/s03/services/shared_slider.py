"""S03-only door clearance record. A closed door alone does not prove a safe return."""

import numpy as np

from roboaide.physics import contacts

from . import reading as r

SLIDE = "shell_balcony_slider_door"


def pinched(table, leaf, frame, axis):
    """Opposing pinch on one body, excluding incidental floor support."""
    hits = {}
    for side in (0, 1):
        panel, item = table.body.T[side], table.body.T[1 - side]
        for row in np.flatnonzero(table.active & ((panel == leaf) | (panel == frame))):
            other = item[row]
            if other in (leaf, frame) or other < 0:
                continue
            cosine = table.frame[row, :3] @ axis * (1 - 2 * side)
            if cosine**2 > 0.5 and table.force(row)[0] > 0:
                hits.setdefault(other, set()).add((panel[row], np.sign(cosine)))
    return any((leaf, sign) in pair and (frame, -sign) in pair for pair in hits.values() for sign in (-1, 1))


def slider(a, b):
    m, d = b.model, b.data
    leaf = m.body("shell_balcony_slider_leaf").id
    frame = m.body("shell_balcony_slider_frame").id
    jam = pinched(contacts.table(m, d), leaf, frame, d.xaxis[m.joint(SLIDE).id])
    if "roots" not in a.masks:
        a.masks["roots"] = [i for i in b.robot_bodies if m.body_parentid[i] not in b.robot_bodies]
        if not a.masks["roots"]:
            raise ValueError("Missing robot base")
    inside = all(d.xpos[i, 1] < 3.8 for i in a.masks["roots"])
    gap = r.joint(b, SLIDE)
    closing = d.joint(SLIDE).qvel[0] < -0.025 or gap < a.state.get("prior_gap", gap) - 0.001
    a.state["prior_gap"] = float(gap)
    return inside and gap < 0.01, jam or (closing and not inside)
