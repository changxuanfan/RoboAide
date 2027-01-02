"""Run from any directory: python -IB path/to/tools/validation/tests/test_tools.py"""

import csv
import hashlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EX = ROOT / "examples"


def tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cadence = tool("cadence")
flicker = tool("flicker")
panel_crossings = tool("panel_crossings")
plan_drops = tool("plan_drops")
verify_pack = tool("verify_pack")


def rows(name):
    with (EX / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Checks(unittest.TestCase):
    def test_coverage(self):
        spec = json.loads((EX / "inventory.json").read_text(encoding="utf-8"))
        small = plan_drops.plan(spec, 4, 7)
        full = plan_drops.plan(spec, 24, 7)
        self.assertEqual(full["cases"][:4], small["cases"])
        for key, axis in [("object", "objects"), ("support", "supports"), ("height_m", "heights_m")]:
            self.assertEqual({r[key] for r in small["cases"]}, set(spec[axis]))
        self.assertEqual(len({(r["object"], r["support"], r["height_m"]) for r in full["cases"]}), 24)
        for budget in (3, 25):
            with self.assertRaises(ValueError):
                plan_drops.plan(spec, budget, 7)
        with self.assertRaises(ValueError):
            plan_drops.plan(dict(spec, objects=["one", "one"]), 5, 7)

    def test_large_product_small_sample(self):
        ids = [str(i) for i in range(1000)]
        spec = dict(objects=ids, supports=ids, heights_m=list(range(1, 1001)))
        result = plan_drops.plan(spec, 1001, 7)
        self.assertEqual((result["population"], result["planned"]), (10**9, 1001))

    def test_crossing_and_edge_exit(self):
        data = rows("panel.csv")
        result = panel_crossings.analyze(data, 9)
        self.assertEqual(result["downward_crossings_ms"], [[1, 3]])
        self.assertEqual(result["fully_buried_ms"], [2])
        data[2]["inside"] = "0"
        result = panel_crossings.analyze(data, 9)
        self.assertEqual(result["downward_crossings_ms"], [])
        data[3]["time_ms"] = "1"
        with self.assertRaises(ValueError):
            panel_crossings.analyze(data, 9)

    def test_cadence(self):
        data = rows("observations.csv")
        score = cadence.analyze(data, 5, 6)
        self.assertEqual((score["eligible"], score["longest_eligible_gap_ms"]), (4, 410))
        self.assertEqual(score["misses"][0]["reasons"], ["late"])
        self.assertEqual(score["misses"][1]["reasons"], ["skipped"])
        self.assertEqual(score["max_state_age_ms"], 182)
        self.assertEqual(score["max_release_to_ready_ms"], 222)
        with self.assertRaises(ValueError):
            cadence.analyze(data[:-1], 5, 6)

    def test_cadence_boundary(self):
        data = rows("observations.csv")[:2]
        data[0]["ready_ms"] = "1000/3"
        data[1].update(state_id="a", source_ms="0", ready_ms="340")
        score = cadence.analyze(data, 3, 2)
        self.assertEqual(score["eligible"], 1)
        self.assertEqual(score["misses"][0]["reasons"], ["reused", "stale"])
        self.assertIsNone(score["longest_eligible_gap_ms"])

    def test_fixed_crop(self):
        flash = flicker.measure(io.BytesIO(bytes([10, 30, 10])), 1, 1, 3)
        self.assertEqual((flash["peak_center_mae"], flash["first_peak_frame"]), (20, 1))
        ramp = flicker.measure(io.BytesIO(bytes([10, 20, 30])), 1, 1, 3)
        self.assertEqual((ramp["peak_center_mae"], ramp["mean_level_range"]), (0, 20))
        static = flicker.measure(io.BytesIO(bytes([0] * 6)), 2, 1, 3)
        self.assertEqual((static["repeated_pairs"], static["first_peak_frame"]), (2, None))
        for data in (bytes(5), bytes(7)):
            with self.assertRaises(ValueError):
                flicker.measure(io.BytesIO(data), 2, 1, 3)

    def test_pack(self):
        raw = (EX / "pack" / "manifest.json").read_bytes()
        pin = hashlib.sha256(raw).hexdigest()
        self.assertEqual(verify_pack.check(EX / "pack", pin)["verified"], 1)
        with self.assertRaises(ValueError):
            verify_pack.check(EX / "pack", "0" * 64)
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "manifest.json").write_bytes(raw)
            (root / "label.txt").write_bytes(b"X" * 14)
            with self.assertRaisesRegex(ValueError, "wrong digest"):
                verify_pack.check(root, pin)
            with self.assertRaises(ValueError):
                json.loads('{"files":{},"files":{}}', object_pairs_hook=verify_pack.unique)

    def test_cli(self):
        p = subprocess.run(
            [
                sys.executable,
                "-IB",
                str(ROOT / "tools" / "cadence.py"),
                str(EX / "observations.csv"),
                "--hz",
                "5",
                "--slots",
                "6",
                "--strict",
            ],
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(p.returncode, 1)
        self.assertEqual(json.loads(p.stdout)["eligible"], 4)


if __name__ == "__main__":
    unittest.main()
