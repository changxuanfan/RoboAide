"""Renaming a task must not redraw its published openings. No simulation or assets needed."""
import unittest

from roboaide import catalog
from roboaide.harness import runner
from roboaide.harness.task import Task


class OpeningSeeds(unittest.TestCase):
    def test_registered_draws(self):
        # Independently recorded before the four directory changes. Include both openings
        # of D06-22 and an unchanged two-opening request as a control.
        seeds = {
            'D03-20': [61123409234985],
            'D05-16': [185188510036241],  # also checked by the helicopter opening itself
            'D06-22': [239348563851087, 98007274753764],
            'X03-01': [256866466990006],
            'X01-01': [172390961151340, 113645664026589],
        }
        requests = {r['id']: r for r in catalog.requests()}
        for key, expected in seeds.items():
            with self.subTest(service=key):
                row = requests[key]
                task = Task((catalog.ROOT / row['file']).parent)
                self.assertEqual([runner.realize(task, i)['seed'] for i in range(row['starts'])], expected)
                self.assertEqual(task.id, f"{row['scene']}-{key.lower()}")
