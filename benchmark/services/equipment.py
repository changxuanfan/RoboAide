"""Release witness for occupied-room device services, evaluated during endpoint dwell."""
import numpy as np

from roboaide.physics import contacts


def robot_contact_rows(table, robot_bodies, *, include_body=None):
    """Yield (row, first body, second body) across the robot boundary, in table order.

    Include active sleeping contacts, even at positive distance. A support check
    may also need every contact of one body, such as a mat touching the floor.
    """
    active = table.active
    prefiltered = np.count_nonzero(active) >= 128
    if prefiltered:
        on_robot = np.isin(table.body, list(robot_bodies))
        selected = on_robot[:, 0] ^ on_robot[:, 1]
        if include_body is not None:
            first, second = table.body.T
            selected |= (first == include_body) | (second == include_body)
        active = active & selected

    rows = np.flatnonzero(active)
    first, second = table.body[rows].T
    for k, i, j in zip(rows, first, second, strict=True):
        if prefiltered or (i in robot_bodies) != (j in robot_bodies) or include_body in (i, j):
            yield k, i, j


def released(b, *, living=False):
    """A held item or direct prop contact invalidates the current hold, not the whole episode."""
    if b.robot_state()['holding']:
        return False
    table = contacts.table(b.model, b.data)
    for _, i, j in robot_contact_rows(table, b.robot_bodies):
        other = j if i in b.robot_bodies else i
        if other == 0:
            continue
        name = b.model.body(other).name
        # Floor cells and the foyer rug support the robot, not the controls.
        if living and name == 'rug_living_rug':
            robot_link = b.model.body(i if i in b.robot_bodies else j).name
            if robot_link in ('robot/base', 'robot/link_right_wheel', 'robot/link_left_wheel',
                              'robot/wheel_front_left_link_r0', 'robot/wheel_front_right_link_r0',
                              'robot/wheel_rear_left_link_r0', 'robot/wheel_rear_right_link_r0'):
                continue
        if name != 'runner_foyer_rug' and not name.startswith('world__cell'):
            return False
    return True
