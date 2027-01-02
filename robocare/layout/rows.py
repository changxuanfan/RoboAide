"""Room-neutral builder of layout v2 rows (docs/home-layout.md): physics and rendering inputs of a room, collected row by row.

Every room except S01 builds through this module; S01 keeps its own Scene class (benchmark/s01/room.py) and is not changed.

    S = RowScene(steps={"name": fn(S)}, selfcollide=path_or_None, prefix="", offset=(0.0, 0.0))
    for row in rows: S.add(row)
    S.world, S.mesh (assets), S.contact, S.equality, S.actuator, S.looks, S.lights, S.cameras, S.used, S.info

Row kinds: object, xml, step, camera, light (exactly one per row). In home mode a room is built with prefix "<room>/" and the
offset of its local origin in the home frame: object rows are shifted and renamed, camera and light rows are shifted;
`xml` rows are taken as they are (they name bodies, not positions); steps receive the scene and read S.offset themselves.
"""

import re

import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare.physics import selfcollide as SC
from robocare.physics.asset import Asset

KINDS = ("object", "xml", "step", "camera", "light")


class RowScene:
    def __init__(self, steps=None, selfcollide=None, prefix="", offset=(0.0, 0.0), meta_equality=True):
        self.steps = dict(steps or {})
        # self-collision tables, searched in order for an object's row (the room's own table first, then S01's for the shared pack)
        tables = selfcollide if isinstance(selfcollide, (list, tuple)) else [selfcollide] if selfcollide else []
        self.selfcollide = [t for t in tables if t] + [SC.TABLE]
        self.prefix, self.offset = prefix, (float(offset[0]), float(offset[1]))
        self.meta_equality = meta_equality
        self.world, self.mesh, self.contact, self.equality, self.actuator = "", "", "", "", ""
        self.looks, self.lights, self.cameras = [], [], {}
        self.used, self.info = {}, {}
        self._seen = set()

    # ---------------------------------------------------------------- rows
    def add(self, row):
        kinds = [k for k in KINDS if k in row]
        if len(kinds) != 1:
            raise ValueError(f"a layout row has exactly one kind key of {KINDS}: {row}")
        k = kinds[0]
        if k == "object":
            self.put(
                row["object"],
                tuple(row.get("xy", (0.0, 0.0))),
                row.get("yaw", 0.0),
                row.get("z", 0.0),
                row.get("fixed", True),
                row.get("mass"),
                row.get("name"),
                row.get("raw", False),
                row.get("pose"),
                row.get("collide", True),
            )
        elif k == "xml":
            into = row.get("into", "world")
            setattr(self, into, getattr(self, into) + row["xml"])
        elif k == "step":
            self.steps[row["step"]](self, **{a: v for a, v in row.items() if a not in ("step", "when", "note", "zone")})
        elif k == "camera":
            self.camera(
                self.prefix + row["camera"],
                self._shift3(row["pos"]),
                self._shift3(row["target"]),
                row.get("fovy", 60),
                row.get("purpose", "review"),
            )
        else:
            self.lights.append(
                dict(
                    {a: v for a, v in row.items() if a not in ("when", "note")},
                    name=self.prefix + row["light"],
                    pos=self._shift3(row["pos"]),
                )
            )

    def _shift3(self, p):
        return [float(p[0]) + self.offset[0], float(p[1]) + self.offset[1], float(p[2])]

    def put(self, a, xy=(0, 0), yaw=0.0, z=0.0, fixed=True, mass=None, name=None, raw=False, pose=None, collide=True):
        """Place one published object; name is the instance name (the object's name when left out). raw: by the asset's own origin,
        else its bounding box rests on z. pose: [x y z qw qx qy qz] of the root body. collide=False: a look only. Returns the top."""
        if isinstance(a, str):
            a = Asset(a)
        inst = self.prefix + (name or a.name)
        xy = (float(xy[0]) + self.offset[0], float(xy[1]) + self.offset[1])
        roots = [k for k, b in a.meta["bodies"].items() if not b["parent"]]
        if mass is not None and len(roots) > 1:
            mass = None  # several root bodies (loose lids, parked twins): the meta masses hold
        rp = None
        if pose is not None:
            pose = [pose[0] + self.offset[0], pose[1] + self.offset[1], *pose[2:]]
            rp = {inst + "_" + roots[0]: list(pose)}
            if len(roots) > 1:
                T0 = np.eye(4)
                T0[:3, :3] = R.from_quat(pose[3:7], scalar_first=True).as_matrix()
                T0[:3, 3] = pose[:3]
                Tr = T0 @ np.linalg.inv(np.array(a.meta["bodies"][roots[0]]["T_world"]))
                for k in roots[1:]:
                    Tk = Tr @ np.array(a.meta["bodies"][k]["T_world"])
                    rp[inst + "_" + k] = [*Tk[:3, 3], *R.from_matrix(Tk[:3, :3]).as_quat(scalar_first=True)]
        n0 = len(self.world)
        if raw:
            frag = a.body_xml(pos=(xy[0], xy[1], z), yaw=yaw, fixed=fixed, prefix=inst, mass=mass, root_pose=rp)
        else:
            frag = a.placed(xy, yaw=yaw, z=z, fixed=fixed, mass=mass, prefix=inst, root_pose=rp)
        self.world += frag
        if a.name not in self._seen:
            self.mesh += a.asset_xml
            self._seen.add(a.name)
        self.used[inst] = a
        self.info[inst] = dict(asset=a.name, mass=mass, fixed=fixed, z=float(z), xy=[xy[0], xy[1]])
        self.contact += a.contact_xml()
        eq = a.meta.get("equality")
        if eq and self.meta_equality and not re.search(r"\{(?!P\})[A-Z]+\}", eq):
            self.equality += eq.replace("{P}", inst + "_")
        act = a.meta.get("actuator")  # scene actuators an asset declares (a door closer's torque and damping)
        if act and self.meta_equality:
            self.actuator += act.replace("{P}", inst + "_")
        import os

        # the room's own tables first, else the union of every room's table (an object whose row another room wrote: pocket_radio
        # in S03, its row in S04's file); an object has one row in the union, so the result does not depend on the room
        path = next(
            (t for t in self.selfcollide if os.path.exists(t) and a.name in SC.table(t).get("assets", {})), None
        )
        self.contact += SC.contact_xml(a, inst, fixed=fixed, body_xml=frag, path=path)
        self.looks.extend(a.look_assets())
        if not collide:
            self.world = self.world[:n0] + self.world[n0:].replace('group="3"', 'group="3" contype="0" conaffinity="0"')
        return z + float(a.bounds[1][2] - a.bounds[0][2])

    def camera(self, name, pos, target, fovy=60, purpose="review"):
        self.cameras[name] = dict(pos=list(pos), look_at=list(target), fovy=fovy, purpose=purpose)
        self.world += (
            f'<body name="camera_target_{name}" pos="{target[0]} {target[1]} {target[2]}"/>'
            f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" mode="targetbody" target="camera_target_{name}" fovy="{fovy}"/>'
        )
