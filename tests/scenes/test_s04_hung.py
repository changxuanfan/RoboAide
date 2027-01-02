"""What hangs in the bathroom starts at rest on its hooks."""

from pathlib import Path

import mujoco
import numpy as np
import pytest

from robocare import paths


@pytest.mark.skipif(not Path(paths.OBJECTS).is_dir(), reason="Requires the installed scene pack")
def test_hooks_carry_only_the_weight_in_the_first_step():
    """An item that starts asleep keeps the force of its first step. Above its limits the hook lets go and the item falls."""
    from benchmark.s04 import room
    from robocare.physics.step import step_capped

    model, data, *_ = room.compile_occupied(standin=True, use_settled=True, opening="wheelchair")
    step_capped(model, data)
    rows = data.efc_type[: data.nefc] == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
    checked = 0
    for i in range(model.neq):
        name = model.eq(i).name
        if not name.startswith("hang_"):
            continue
        root = model.body_rootid[model.eq_obj2id[i]]
        weight = model.body_subtreemass[root] * 9.81
        force = np.linalg.norm(data.efc_force[: data.nefc][rows & (data.efc_id[: data.nefc] == i)][:3])
        assert force < 1.3 * weight + 0.1, f"{name}: {force:.2f} N for {weight:.2f} N"
        checked += 1
    assert checked >= 5
