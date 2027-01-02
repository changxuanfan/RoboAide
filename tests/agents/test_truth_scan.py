"""Check the robot reply audit without building a scene."""

from types import SimpleNamespace
from unittest import TestCase

from robocare.harness.episode import Episode


def findings(names, payload, **flags):
    episode = SimpleNamespace(b=SimpleNamespace(objects=dict.fromkeys(names)))
    return Episode._truth_in(episode, payload, **flags)


class TruthScan(TestCase):
    def test_exact_names_and_ascii_boundaries(self):
        names = ["ab", "cup", "s02/cup", "a.b", "pad[1]"]
        self.assertEqual(findings(names, "ab Cup xcup cup_ cup2 aXb pad1"), [])
        payload = {"nested": ["cup2 s02/cup", "\u00e9a.b!", "pad[1]"]}
        self.assertEqual(
            findings(names, payload),
            ["object name a.b", "object name cup", "object name pad[1]", "object name s02/cup"],
        )

    def test_order_limit_and_independent_flags(self):
        names = ["six", "two", "one", "five", "four", "three"]
        payload = {"objects": names, "position": [1.0, -2.0, 3.0], "distance_m": 0.5}
        expected = ["object name " + name for name in sorted(names)[:5]]
        self.assertEqual(findings(names, payload), expected + ["coordinate triple", "distance to the person"])
        self.assertEqual(findings(names, payload, coords=False), expected + ["distance to the person"])
        self.assertEqual(findings(names, payload, coords=False, dist=False), expected)

    def test_search_uses_serialized_text(self):
        self.assertEqual(findings(["x\ny", r"x\ny"], "x\ny"), [r"object name x\ny"])
