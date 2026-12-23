"""Moving visual world geoms must not delete references or unrelated frame contents."""
import unittest
from unittest.mock import patch


class WorldVisuals(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import mujoco
        except ModuleNotFoundError as e:
            if e.name != "mujoco":
                raise
            raise unittest.SkipTest("needs MuJoCo") from e
        from roboaide.physics import speed
        cls.mj, cls.speed = mujoco, speed

    def spec(self, extra=""):
        return self.mj.MjSpec.from_string(f'''<mujoco>
          <asset><material name="wall" rgba=".4 .5 .6 1"/></asset>
          <worldbody>
            <geom name="strip" type="box" size=".2 .3 .002" material="wall" contype="0" conaffinity="0"/>
            <frame name="room" pos="1 0 0">
              <geom name="panel" type="box" size=".1 .1 .001" contype="0" conaffinity="0"/>
              <site name="marker" size=".01"/>
            </frame>
            <geom name="floor" type="plane" size="2 2 .1"/>
            <geom name="edge" type="box" size=".1 .001 .1" pos="0 1 2" contype="0" conaffinity="0"/>
            <body name="table"><geom name="leg" size=".1"/></body>
          </worldbody>{extra}</mujoco>''')

    def test_visual_order_and_existing_frame(self):
        spec = self.spec()
        removed = []
        delete = self.mj.MjSpec.delete

        def record(parent, item):
            removed.append(type(item))
            return delete(parent, item)

        with patch.object(self.mj.MjSpec, "delete", record):
            self.assertEqual(self.speed.split_world(spec), dict(look=3, cells=0, moved=0))
        if self.mj.__version__ == "4.1.0":
            self.assertEqual(removed, [self.mj.MjsFrame, self.mj.MjsGeom])
        self.assertEqual([g.name for g in spec.worldbody.geoms], ["floor"])
        self.assertEqual([g.name for g in spec.body("world_look").geoms], ["strip", "edge"])
        self.assertEqual(spec.geom("strip").material, "wall")
        self.assertEqual(list(spec.geom("edge").pos), [0., 1., 2.])
        self.assertEqual([f.name for f in spec.frames], ["room"])
        self.assertIs(spec.site("marker").frame, spec.frame("room"))
        self.assertIs(spec.geom("panel").parent.frame, spec.frame("room"))
        self.assertIs(spec.geom("leg").parent, spec.body("table"))

    def test_references_survive(self):
        for extra, kind in [
            ('<sensor><framepos objtype="geom" objname="strip"/></sensor>', "sensors"),
            ('<contact><pair geom1="leg" geom2="edge"/></contact>', "pairs"),
        ]:
            with self.subTest(kind=kind):
                spec = self.spec(extra)
                self.speed.split_world(spec)
                self.assertEqual(len(getattr(spec, kind)), 1)
                self.assertEqual([g.name for g in spec.body("world_look").geoms], ["strip", "edge"])
                self.assertEqual([f.name for f in spec.frames], ["room"])

    def test_tuple_uses_original_individual_deletes(self):
        spec = self.spec('<custom><tuple name="parts"><element objtype="geom" objname="edge"/></tuple></custom>')
        removed = []
        delete = self.mj.MjSpec.delete

        def record(parent, item):
            removed.append(item.name)
            return delete(parent, item)

        with patch.object(self.mj.MjSpec, "delete", record):
            self.speed.split_world(spec)
        self.assertEqual(removed, ["strip", "edge", "panel"])

    def test_keyframe_for_later_attachment(self):
        spec = self.spec('<keyframe><key name="start" qpos=".25"/></keyframe>')
        self.speed.split_world(spec)
        robot = self.mj.MjSpec.from_string('<mujoco><worldbody><body name="base"><joint name="turn"/>'
                                           '<geom size=".1"/></body></worldbody></mujoco>')
        spec.attach(robot, prefix="robot/", frame=spec.worldbody.add_frame())
        self.assertEqual(spec.compile().key_qpos.tolist(), [[.25]])
