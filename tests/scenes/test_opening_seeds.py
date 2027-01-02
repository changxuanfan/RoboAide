"""The published episode draws stay fixed independently of task text or catalog order."""

import hashlib
import unittest

from robocare import catalog
from robocare.harness import runner
from robocare.harness.task import Task


class OpeningSeeds(unittest.TestCase):
    def test_registered_draws(self):
        for key, scene in catalog.services():
            with self.subTest(service=key):
                task = Task(catalog.ROOT / scene / "tasks" / key.lower(), metadata_only=True)
                base = (50000 if key.startswith("S") else 60000) + 100 * int(key[1:3]) + int(key[4:])
                self.assertEqual(task.rand["base_seed"], base)
                self.assertEqual(task.rand["episodes"], 1)
                message = f"{base}:{scene}-{key.lower()}:0"
                expected = int(hashlib.sha256(message.encode()).hexdigest()[:12], 16)
                draw = runner.realize(task, 0)
                self.assertEqual(draw["seed"], expected)
                self.assertEqual(draw, runner.realize(task, 0))
