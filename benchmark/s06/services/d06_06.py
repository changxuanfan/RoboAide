from .handling import prepare as _prepare


def prepare(b, setup):
    _prepare(b, setup)
    # A separate lid and a handle facing away, without shifting the table,
    # changing the person's pose or touching the cup during the trial.
    name = "side_table_cup_cup"
    q = b.data.joint(int(b.model.body_jntadr[b.model.body(name).id]))
    q.qpos[:] = (3.205, .235, .5202, 0., 0., 0., 1.)
    q.qvel[:] = 0.
