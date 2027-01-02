"""Catalog IDs name task folders; they do not select the implementation of a service."""

import unittest
from pathlib import Path
from unittest.mock import patch

from robocare import catalog
from robocare.harness import offline, task


class CanonicalTasks(unittest.TestCase):
    def test_exactly_one_directory_per_catalog_id(self):
        folders = {catalog.ROOT / row["scene"] / "tasks" / row["id"].lower() for row in catalog.requests()}
        self.assertEqual(len(folders), 120)
        self.assertCountEqual(map(Path, task.service_paths()), folders)
        self.assertCountEqual(map(Path, task.find_tasks(catalog.ROOT)), folders)

    def test_alias_is_rejected_even_if_catalog_digest_is_valid(self):
        rows = catalog.requests()
        row = next(r for r in rows if r["id"] == "S03-01")
        row["file"] = "s03/tasks/S03-01/public.yaml"
        with (
            patch.object(catalog.json, "loads", return_value=rows),
            self.assertRaisesRegex(ValueError, "Invalid task path"),
        ):
            catalog.requests()

    def test_catalog_ids_resolve_to_their_registered_openings(self):
        rows = catalog.requests()
        with patch.object(catalog, "requests", return_value=rows):
            for key, scene in catalog.services():
                with self.subTest(key=key):
                    folder, episode = offline._opening(key, None)
                    self.assertEqual(episode, 0)
                    self.assertEqual(Path(folder), catalog.ROOT / scene / "tasks" / key.lower())
                    self.assertEqual(task.DEVELOPMENT[scene][key.lower()], key)
                    spec = task.Task(folder, metadata_only=True)
                    self.assertEqual((spec.id, spec.calibration), (f"{scene}-{key.lower()}", key))
                    self.assertEqual(spec.init["service"], key)
                    with self.assertRaisesRegex(ValueError, "outside"):
                        offline._opening(key, 1)

    def test_everyday_care_starts_in_daylight(self):
        for folder in task.service_paths():
            spec = task.Task(folder, metadata_only=True)
            with self.subTest(request=spec.id):
                settings = spec.meta["scene_options"]
                self.assertEqual(settings.get("time", "day"), "day")
                self.assertEqual(settings.get("lighting_time", "day"), "day")
                self.assertIn(spec.init.get("time_of_day"), (None, "morning", "noon", "afternoon"))
