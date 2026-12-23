"""A packed robot hull must never replace a similarly named scene mesh."""

from pathlib import Path

import numpy as np
import pytest

from roboaide.robots import meshpack

mujoco = pytest.importorskip("mujoco")


def _tetrahedron(edge):
    vertices = f"v 0 0 0\nv {edge} 0 0\nv 0 {edge} 0\nv 0 0 {edge}\n"
    return (vertices + "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n").encode()


def _robot(filename, model="rby1"):
    spec = mujoco.MjSpec()
    spec.modelname = model
    spec.add_mesh(name="rby1a_hull", file=filename)
    spec.assets[filename] = _tetrahedron(3)
    spec.worldbody.add_body(name="base").add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname="rby1a_hull")
    return spec


def _room(filename):
    spec = mujoco.MjSpec()
    spec.add_mesh(name="bench", file=filename)
    return spec


def _attach(parent, robot):
    meshpack.attach(parent, robot, prefix="robot/", frame=parent.worldbody.add_frame())


def _edge(model, mesh):
    start = model.mesh_vertadr[model.mesh(mesh).id]
    return np.linalg.norm(model.mesh_vert[start] - model.mesh_vert[start + 1])


@pytest.mark.parametrize("model", ["rby1", "tiago_dual"])
@pytest.mark.parametrize("basename", ["base_c10.obj", "BASE_C10.obj"])
def test_packed_hull_does_not_replace_disk_geometry(tmp_path, monkeypatch, model, basename):
    disk = tmp_path / "base_c10.obj"
    disk.write_bytes(_tetrahedron(1))
    packed = str(tmp_path / "robot" / basename)
    robot = _robot(packed, model)
    monkeypatch.setattr(meshpack, "_FILES", dict(robot.assets))

    room = _room(str(disk))
    _attach(room, robot)
    alias = room.mesh("robot/rby1a_hull").file
    assert Path(alias).name.casefold() != disk.name
    assert set(room.assets) == {alias}
    assert room.mesh("bench").file == str(disk)
    # A later body attachment can lose the assets dictionary.
    del room.assets[alias]
    assert meshpack.carry(room) == 1
    compiled = room.compile()
    assert _edge(compiled, "bench") == pytest.approx(1.0)
    assert _edge(compiled, "robot/rby1a_hull") == pytest.approx(3.0)

    # Reuse the same source robot both with and without the collision.
    other = _room(str(disk))
    _attach(other, robot)
    assert other.mesh("robot/rby1a_hull").file == alias
    empty = mujoco.MjSpec()
    _attach(empty, robot)
    assert set(empty.assets) == {packed}
    assert dict(robot.assets) == {packed: _tetrahedron(3)}
    assert robot.mesh("rby1a_hull").file == packed


@pytest.mark.parametrize("conflict", ["same-path", "relative", "missing", "already-shadowed"])
def test_ambiguous_ownership_is_not_renamed(tmp_path, conflict):
    disk = tmp_path / "base_c10.obj"
    if conflict != "missing":
        disk.write_bytes(_tetrahedron(1))
    packed = disk if conflict == "same-path" else tmp_path / "robot" / disk.name
    parent = _room(disk.name if conflict == "relative" else str(disk))
    if conflict == "already-shadowed":
        parent.assets[str(packed)] = _tetrahedron(3)
    before = dict(parent.assets)
    with pytest.raises(ValueError, match="Packed asset shadows parent disk mesh"):
        _attach(parent, _robot(str(packed)))
    assert dict(parent.assets) == before


@pytest.mark.parametrize("same_key", [False, True])
def test_conflicting_virtual_assets_still_fail(tmp_path, same_key):
    parent = mujoco.MjSpec()
    packed = tmp_path / "robot" / "base_c10.obj"
    path = packed if same_key else tmp_path / "other" / "BASE_C10.obj"
    parent.assets[str(path)] = _tetrahedron(1)
    with pytest.raises(ValueError, match="Conflicting robot asset"):
        _attach(parent, _robot(str(packed)))
    assert dict(parent.assets) == {str(path): _tetrahedron(1)}
