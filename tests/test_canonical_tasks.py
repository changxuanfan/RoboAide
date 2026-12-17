"""Catalog IDs name task folders; they do not select the implementation of a service."""
import unittest
from pathlib import Path
from unittest.mock import patch

from roboaide import catalog
from roboaide.harness import offline, task


class CanonicalTasks(unittest.TestCase):
    def test_exactly_one_directory_per_catalog_id(self):
        folders = {catalog.ROOT / row['scene'] / 'tasks' / row['id'].lower() for row in catalog.requests()}
        self.assertEqual(len(folders), 240)
        self.assertCountEqual(map(Path, task.service_paths()), folders)
        self.assertCountEqual(map(Path, task.find_tasks(catalog.ROOT)), folders)

    def test_alias_is_rejected_even_if_catalog_digest_is_valid(self):
        rows = catalog.requests()
        row = next(r for r in rows if r['id'] == 'D03-20')
        row['file'] = 's03/tasks/D03-20/public.yaml'
        with patch.object(catalog.json, 'loads', return_value=rows), self.assertRaisesRegex(ValueError, 'Invalid task path'):
            catalog.requests()

    def test_custom_tasks_retain_their_own_openings(self):
        for key, scene, ordinal in [('D03-20', 's03', 0), ('D05-16', 's05', 0), ('D06-22', 's06', 1), ('X03-01', 'home', 0)]:
            with self.subTest(key=key):
                folder, episode = offline._opening(key, None)
                self.assertEqual(episode, ordinal)
                self.assertEqual(Path(folder), catalog.ROOT / scene / 'tasks' / key.lower())
                self.assertEqual(task.CALIBRATION[scene][key.lower()], key)
                # Validate the real task metadata and service dispatch without importing a simulator.
                with patch.object(task.Task, '_check_names'):
                    spec = task.Task(folder)
                self.assertEqual((spec.id, spec.calibration), (f'{scene}-{key.lower()}', key))
                self.assertNotIn('service', spec.init)
                if key == 'D06-22':
                    self.assertEqual(spec.meta['scene_options']['setup'], 'pass-the-pacifier')
