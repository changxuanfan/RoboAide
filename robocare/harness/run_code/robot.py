"""Export only standalone robot mechanics from verified local inputs during setup."""

import hashlib
import json
import os
import tempfile
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from .env import owned_folder

ROBOTS = ("rby1a", "tiago_dual", "g1")
SOURCES = Path(__file__).resolve().parents[2] / "robots"


@lru_cache
def _target(name):
    if name not in ROBOTS:
        raise ValueError("No offline description for this robot")
    digest = hashlib.sha256(f"{os.getuid()}:{name}".encode())
    for path in [
        Path(__file__),
        SOURCES / "sources.json",
        *sorted(SOURCES.glob("*.py")),
        *sorted((SOURCES / name).glob("*.*")),
    ]:
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return Path("/var/tmp") / ("robot-" + digest.hexdigest()[:24])


def location(name):
    folder = _target(name)
    if not owned_folder(folder) or not (folder / "robot.xml").is_file():
        raise RuntimeError(f"Missing offline description for {name}. Run ./robocare.sh setup.")
    return folder


def _export(name, folder):
    import mujoco
    import numpy as np

    from ...physics.serial_compile import compile_spec
    from ...robots.interface import build

    spec = build(name)
    original = compile_spec(spec)
    root = ET.fromstring(spec.to_xml())
    root.find("compiler").set("meshdir", "meshes")
    meshes = folder / "meshes"
    meshes.mkdir()
    assets = spec.assets
    for i, node in enumerate(root.findall("./asset/mesh[@file]")):
        file = node.attrib["file"]
        data = assets.get(file)
        if data is None:
            data = (Path(spec.modelfiledir) / spec.meshdir / file).read_bytes()
        local = f"{i}{Path(file).suffix.lower()}"
        (meshes / local).write_bytes(data)
        node.set("file", local)
    xml = ET.tostring(root, encoding="unicode")
    if any(Path(n.attrib["file"]).name != n.attrib["file"] for n in root.iter() if "file" in n.attrib):
        raise ValueError("Unexpected external reference in standalone model")
    path = folder / "robot.xml"
    path.write_text(xml)
    model = compile_spec(mujoco.MjSpec.from_file(str(path)))
    for field in ("jnt_type", "jnt_range", "jnt_axis", "body_pos", "body_mass", "cam_pos", "cam_quat"):
        np.testing.assert_allclose(getattr(original, field), getattr(model, field), atol=1e-5, rtol=1e-5)

    def names(m):
        return [m.joint(i).name for i in range(m.njnt)]

    if names(original) != names(model):
        raise ValueError("Joint order changed during export")
    info = dict(
        robot=name,
        joints=names(model),
        cameras=[model.camera(i).name for i in range(model.ncam)],
        units=dict(length="m", angle="rad", mass="kg"),
    )
    (folder / "description.json").write_text(json.dumps(info, indent=2) + "\n")


def prepare(name):
    path = _target(name)
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            folder = Path(temp) / "model"
            folder.mkdir(mode=0o700)
            _export(name, folder)
            try:
                folder.rename(path)
            except OSError:
                if not path.exists():
                    raise
    return location(name)


if __name__ == "__main__":
    import sys

    for robot in ROBOTS:
        print(robot, (location if "--check" in sys.argv else prepare)(robot))
