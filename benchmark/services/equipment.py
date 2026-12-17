"""Release witness for occupied-room device services, evaluated during endpoint dwell."""
import numpy as np

from roboaide.physics import contacts


def released(b, *, living=False):
    """A held item or direct prop contact invalidates the current hold, not the whole episode."""
    if b.robot_state()['holding']:
        return False
    table = contacts.table(b.model, b.data)
    # On large contact tables, preselect robot crossings before iterating.
    # Keep active rows in order, including sleepers and positive-distance rows.
    active = table.active
    prefiltered = np.count_nonzero(active) >= 128
    if prefiltered:
        on_robot = np.isin(table.body, list(b.robot_bodies))
        active = active & (on_robot[:, 0] ^ on_robot[:, 1])
    for i, j in table.body[active]:
        if not prefiltered and (i in b.robot_bodies) == (j in b.robot_bodies):
            continue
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
