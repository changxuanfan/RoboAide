"""Check the HOME scene option without requiring a scene pack or a controller."""

import sys
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.home import adapter


class HomeThreads(unittest.TestCase):
    def test_pool_independent_of_sleep(self):
        for sleep in (False, True):
            for threads in (None, 1, 4):
                with self.subTest(threads=threads, sleep=sleep):
                    opts = {"sleep": True} if sleep else {}
                    if threads is not None:
                        opts["threads"] = threads
                    model = mujoco.MjModel.from_xml_string("<mujoco/>")
                    b = SimpleNamespace(
                        model=model, data=mujoco.MjData(model), sleep=False, attach_robot=lambda robot: None
                    )
                    b.enable_sleep = partial(adapter.MujocoBackend.enable_sleep, b)
                    with (
                        patch.object(adapter.home, "build"),
                        patch.object(adapter, "_backend", return_value=b),
                        patch.object(adapter, "ScriptedRobot"),
                    ):
                        adapter.build(options=opts)
                    self.assertEqual(b.sleep, sleep)
                    self.assertEqual(bool(b.data.threadpool), threads == 4)
                    # Staging an opening resets the data after the backend has been built.
                    mujoco.mj_resetData(model, b.data)
                    self.assertEqual(bool(b.data.threadpool), threads == 4)


if __name__ == "__main__":
    unittest.main()
