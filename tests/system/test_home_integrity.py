"""Exercise full HOME admission without installing scene assets or building a model."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.home import room as build


class HomeIntegrity(unittest.TestCase):
    def setUp(self):
        rooms = ("s01", *build.ORDER)
        self.worlds = {name: SimpleNamespace(bindings=[{}]) for name in (*rooms, "home")}
        self.meta = {
            "rooms": {name: {"ok": True} for name in rooms},
            "behaviours": {name: {"rows": 1, "dropped": [], "skipped": ["shared owner"]} for name in self.worlds},
        }

    def check(self):
        build._require_complete_home(build.ORDER, True, self.meta, self.worlds)

    def test_shared_bindings_and_diagnostic_builds(self):
        self.check()
        build._require_complete_home(build.ORDER, False, {}, {})
        build._require_complete_home(("s02",), True, {}, {})

    def test_missing_world(self):
        for name in list(self.worlds):
            with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, name):
                build._require_complete_home(build.ORDER, True, self.meta, self.worlds | {name: None})

    def test_dropped_binding_after_successful_retry(self):
        self.meta["behaviours"]["s03"]["dropped"].append({"name": "switch", "reason": "unbound"})
        with self.assertRaisesRegex(RuntimeError, "s03: dropped switch: unbound"):
            self.check()

    def test_failed_constructor_even_if_geometry_is_complete(self):
        for name in self.meta["rooms"]:
            del self.worlds[name]
            self.meta["behaviours"][name]["dropped"].append({"name": "*", "reason": "Could not allocate memory"})
        with self.assertRaisesRegex(RuntimeError, "s01: dropped .*Could not allocate memory.*s06: missing"):
            self.check()

    def test_failed_room_or_device(self):
        self.meta["rooms"]["s02"] = {"ok": False, "error": "compile failed"}
        self.meta["rooms"]["s06"]["device_state_errors"] = ["crib initialization failed"]
        with self.assertRaisesRegex(RuntimeError, "s02: compile failed.*s06: device state: crib"):
            self.check()

    def test_binding_error_or_incomplete_count(self):
        self.meta["behaviours"]["s04"]["error"] = "bad binding"
        self.meta["behaviours"]["home"]["rows"] = 2
        with self.assertRaisesRegex(RuntimeError, "s04: bad binding.*home: missing or incomplete"):
            self.check()


if __name__ == "__main__":
    unittest.main()
