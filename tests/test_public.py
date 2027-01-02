"""Public request/schema tests. No scene or policy is run."""

import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from unittest.mock import patch

import yaml

from robocare import catalog
from robocare.harness import cli, task


class PublicCatalog(unittest.TestCase):
    def test_catalog_matches_public_requests(self):
        records = catalog.requests()
        self.assertEqual(len(records), 120)
        self.assertEqual(Counter(r["scene"] for r in records), {"home": 30, **{f"s0{i}": 15 for i in range(1, 7)}})
        for row in records:
            path = catalog.ROOT / row["file"]
            public = yaml.safe_load(path.read_bytes())
            self.assertEqual(
                public,
                {
                    k: v
                    for k, v in row.items()
                    if k not in {"id", "robot", "scene", "file", "sha256", "ordinal", "starts"}
                },
            )

    def test_public_validation_does_not_read_evaluator_files(self):
        output = io.StringIO()
        with (
            patch("robocare.harness.task.Task", side_effect=AssertionError("unexpected evaluator read")),
            redirect_stdout(output),
        ):
            self.assertEqual(cli.main(["validate", "services", "--public"]), 0)
        self.assertEqual(output.getvalue().count("PASS  "), 120)

    def test_public_validation_is_not_deep_validation(self):
        with self.assertRaisesRegex(SystemExit, "--deep"):
            cli.main(["validate", "services", "--public", "--deep"])

    def test_video_only_openings(self):
        rows = catalog.requests()
        self.assertEqual(sum(r["starts"] for r in rows), 120)
        canaries = set()
        for r in rows:
            self.assertEqual((r["starts"], r["ordinal"]), (1, 0))
            folder = (catalog.ROOT / r["file"]).parent
            private = yaml.safe_load((folder / "private.yaml").read_bytes())
            self.assertEqual(set(private), {"meta", "role_card", "initial_state", "randomization"})
            self.assertEqual(r["starts"], private["randomization"]["episodes"])
            self.assertEqual(private["meta"]["scene_options"]["robot"], r["robot"])
            spec = task.Task(folder, metadata_only=True)
            self.assertEqual(spec.role["goal"], r["instruction"])
            secrets = {private[section]["canary"] for section in task.PRIVATE_SECTIONS}
            self.assertTrue(canaries.isdisjoint(secrets), r["id"])
            canaries.update(secrets)
            payload = json.dumps(spec.public_payload())
            self.assertNotIn(task.CANARY_PREFIX, payload)
            self.assertNotRegex(payload, r"(?i)\b[sh]0[1-6]-\d{2}\b")
            self.assertEqual(spec.public["observation"], "camera")
            self.assertEqual(spec.public["tool_profile"], "standard")

    def test_json_index(self):
        raw = json.loads((catalog.ROOT / "requests.json").read_bytes())
        self.assertEqual(len({r["file"] for r in raw}), len(raw))
        self.assertNotIn(task.CANARY_PREFIX, json.dumps(raw))
        for row in raw:
            self.assertFalse({"grader", "role_card", "initial_state", "randomization", "review"} & row.keys())


if __name__ == "__main__":
    unittest.main()
