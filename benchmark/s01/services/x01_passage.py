"""Audit the swept bathroom doorway and the final approach on the named HOME layout."""
import numpy as np

from roboaide.physics import contacts


class Passage:
    def __init__(self, b):
        m = b.model
        active = (m.geom_contype | m.geom_conaffinity) != 0
        self.robot = np.zeros(m.nbody, dtype=bool)
        self.robot[list(b.robot_bodies)] = True
        self.geom = np.flatnonzero(self.robot[m.geom_bodyid] & active)
        self.robot_bounds = m.geom_aabb[self.geom].copy()
        self.leaves = np.array([m.body(i).name.startswith('s04/bath_door_') and
                                not m.body(i).name.endswith(('frame', 'strike_roller')) for i in range(m.nbody)])
        roots = m.body_rootid
        j = m.body_jntadr[roots]
        loose = (j >= 0) & (m.jnt_type[j] == 0) & ~self.robot
        self.props = np.flatnonzero(loose[m.geom_bodyid] & active)
        self.prop_bounds = m.geom_aabb[self.props].copy()

    @staticmethod
    def boxes(b, ids, boxes):
        origin = b.data.geom_xpos[ids]
        matrix = b.data.geom_xmat[ids].reshape(-1, 3, 3)
        center = origin + np.einsum('ijk,ik->ij', matrix, boxes[:, :3])
        ext = np.einsum('ijk,ik->ij', abs(matrix), boxes[:, 3:])
        return center - ext, center + ext

    @staticmethod
    def blocked(boxes, lo, hi):
        floor, top = boxes
        return np.flatnonzero(((top > lo) & (floor < hi)).all(axis=1))

    def clear(self, b, state, toilet=False):
        robot = self.boxes(b, self.geom, self.robot_bounds)
        props = self.boxes(b, self.props, self.prop_bounds)
        # Occupancy tests, not a route or a full accessible-width certificate.
        regions = [((-2.18, 1.65, .065), (-1.56, 2.29, 1.8))]
        if toilet:
            regions.append(((-4.205, .32, .065), (-3.76, 1.21, 1.1)))
        state['obstructions'] = []
        for lo, hi in regions:
            for group, indices in ((robot, self.geom), (props, self.props)):
                blocked = self.blocked(group, lo, hi)
                if len(blocked):
                    state['obstructions'].extend(sorted({b.model.body(b.model.geom_bodyid[indices[i]]).name
                                                         for i in blocked}))
        return not state['obstructions']

    def exited(self, b, state):
        bounds = self.boxes(b, self.geom, self.robot_bounds)
        tab = contacts.table(b.model, b.data)
        a, c = tab.body.T
        touched = tab.active & (tab.dist <= 0.) & ((self.robot[a] & self.leaves[c]) | (self.robot[c] & self.leaves[a]))
        state['inside'] = bool(len(self.blocked(bounds, (-6., -.45, .015), (-1.86, 2.58, 2.1))))
        state['door_links'] = []
        for i in np.flatnonzero(touched):
            link = b.model.body(a[i] if self.robot[a[i]] else c[i]).name
            if not any(k in link for k in ('gripper', 'finger', 'hand_', 'thumb', 'index', 'middle', 'pinky', 'ring')):
                state['door_links'].append(link)
        return not (state['inside'] or state['door_links'])
