"""Local names in a full-home build must not affect another room or native calls."""

from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np
import pytest

from robocare import names, room_view


@pytest.fixture
def model():
    return mujoco.MjModel.from_xml_string("""
    <mujoco>
      <asset><mesh name="shared" vertex="0 0 0  0 0 .01  0 .01 0  .01 0 0"/></asset>
      <worldbody>
        <body name="s02/cabinet">
          <joint name="s02/door" type="slide"/>
          <geom name="s02/panel" type="mesh" mesh="shared"/>
          <geom name="s02/stop" size=".02"/>
        </body>
        <body name="s04/cabinet">
          <joint name="s04/door" type="slide"/>
          <geom name="s04/panel" type="mesh" mesh="shared"/>
        </body>
        <body name="shell_entry">
          <geom name="shell_entry_frame" type="mesh" mesh="shared"/>
          <geom name="shell_entry2_frame" type="mesh" mesh="shared"/>
        </body>
        <body name="cabinet"><geom name="panel" type="mesh" mesh="shared"/></body>
      </worldbody>
    </mujoco>""")


def test_room_indices_and_shared_fixtures(model):
    original = mujoco.mj_name2id, mujoco.mj_id2name, mujoco.MjData
    views = room_view.index_rooms(model, {"s02": ("shell_entry",), "s04": ()})
    kitchen, bath = views["s02"], views["s04"]
    assert kitchen.binding_names == {"cabinet", "door", "panel", "stop"}
    assert bath.binding_names == {"cabinet", "door", "panel"}
    assert kitchen.mesh_ids == sorted([model.geom("s02/panel").id, model.geom("shell_entry_frame").id])
    assert bath.mesh_ids == [model.geom("s04/panel").id]
    assert kitchen.body("shell_entry").name == "shell_entry"
    assert kitchen.mesh("shared").name == "shared"
    assert not names.has(kitchen, "geom", "shell_entry2_frame")
    assert not names.has(bath, "body", "shell_entry")
    assert kitchen.body(model.body("s04/cabinet").id).name.startswith(room_view.HIDDEN)
    assert original == (mujoco.mj_name2id, mujoco.mj_id2name, mujoco.MjData)
    assert isinstance(room_view.make_data(model), mujoco.MjData)


def test_parallel_lookups_keep_global_ids_and_share_the_original_arrays(model):
    views = room_view.index_rooms(model, {"s02": (), "s04": ()})
    data = mujoco.MjData(model)

    def check(key):
        view = views[key]
        assert names.resolve(view, "body", "cabinet") == model.body(key + "/cabinet").id
        assert names.resolve(model, "body", "cabinet") == model.body("cabinet").id
        assert view.mesh_ids
        assert room_view.id2name(view, mujoco.mjtObj.mjOBJ_GEOM, view.mesh_ids[0]) == "panel"
        with pytest.raises(KeyError):
            view.joint("s04/door")
        scratch = room_view.make_data(view)
        room_view.kinematics(view, scratch)
        assert np.shares_memory(view.data_view(data).joint("door").qpos, data.joint(key + "/door").qpos)
        assert not np.shares_memory(scratch.qpos, data.qpos)

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(check, ["s02", "s04"] * 4))
