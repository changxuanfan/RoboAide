"""History boundaries shared by two one-start request pairs."""
import numpy as np

from roboaide.physics import contacts


def neighbors(b, name):
    """Active mechanical counterparts, including sleeping contacts, either order."""
    t = contacts.table(b.model, b.data)
    i = b.model.body(name).id
    pairs = t.body[t.active & (t.dist <= 0)]
    left, right = pairs.T
    return set(map(int, left[right == i])) | set(map(int, right[left == i]))


def skin(b):
    t = contacts.table(b.model, b.data)
    pairs = t.body[t.active & (t.dist <= 0)]
    robot = np.zeros(b.model.nbody, bool)
    person = np.zeros_like(robot)
    robot[list(b.robot_bodies)] = True
    person[list(b.human)] = True
    i, j = pairs.T
    return bool(np.any((robot[i] & person[j]) | (robot[j] & person[i])))


def root_neighbors(b, name):
    """External contacts of a complete articulated item (including phone keys)."""
    table = contacts.table(b.model, b.data)
    pairs = table.body[table.active & (table.dist <= 0)]
    own = b.model.body_rootid[pairs] == b.model.body(name).id
    return set(map(int, pairs[own[:, 0] & ~own[:, 1], 1])) | set(map(int, pairs[own[:, 1] & ~own[:, 0], 0]))
