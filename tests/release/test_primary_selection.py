"""Opt-in catalog plans, without a simulator, controller or model call."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from robocare import catalog
from robocare.harness import config
from robocare.harness.task import find_tasks

ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")


def folders(scene):
    return [Path(d).name for d in find_tasks(catalog.ROOT / scene / "tasks")]


def request(scene):
    return dict(
        name=f"pilot-{scene}",
        scene=scene,
        select=dict(tasks="primary", models=["first"]),
        models={key: dict(harness="codex", model="unused") for key in ("first", "second")},
        dev=dict(profile="standard"),
    )


class PrimarySelection(unittest.TestCase):
    def test_trailing_newlines_in_path_components(self):
        known = folders("s02")
        raw = request("s02")
        raw["name"] += "\n"
        with self.assertRaisesRegex(config.ConfigError, "name"):
            config.validate(raw, known, ROBOTS)
        raw = request("s02")
        raw["models"]["first\n"] = raw["models"].pop("first")
        raw["select"]["models"] = ["first\n"]
        with self.assertRaisesRegex(config.ConfigError, "key must be a short lower-case name"):
            config.validate(raw, known, ROBOTS)

    def test_one_assigned_robot_and_opening_per_request(self):
        rows = catalog.requests()
        plans = []
        for scene in ("home", "s01", "s02", "s03", "s04", "s05", "s06"):
            cfg = config.validate(request(scene), folders(scene), ROBOTS)
            eps = config.episodes(cfg)
            self.assertIs(cfg["formal"], False)
            per_robot = 10 if scene == "home" else 5
            self.assertEqual(
                Counter(e["robot"] for e in eps), {name: per_robot for name in ("g1", "tiago_dual", "rby1a")}
            )
            self.assertEqual(set(cfg["select"]["robots"]), {e["robot"] for e in eps})
            self.assertCountEqual(
                eps,
                [
                    dict(task=Path(r["file"]).parent.name, robot=r["robot"], model="first", episode=r["ordinal"])
                    for r in rows
                    if r["scene"] == scene
                ],
            )
            plans.extend(eps)
        self.assertEqual(len(plans), 120)
        self.assertEqual(len({config.episode_name(e) for e in plans}), 120)
        self.assertEqual(Counter(e["robot"] for e in plans), dict(g1=40, tiago_dual=40, rby1a=40))
        self.assertEqual(Counter(r["id"][0] for r in rows), {"S": 90, "H": 30})
        self.assertEqual({e["episode"] for e in plans}, {0})
        names = {config.episode_name(e) for e in plans}
        self.assertIn("s02-02__tiago_dual__first__00", names)
        self.assertIn("s06-12__g1__first__00", names)
        self.assertIn("h01-01__rby1a__first__00", names)
        self.assertEqual({e["task"] for e in plans}, {r["id"].lower() for r in rows})

    def test_retired_directories_cannot_be_selected_even_if_present(self):
        for scene, prefix in (("s02", "d"), ("home", "x")):
            name = f"{prefix}02-01"
            raw = request(scene)
            raw["select"]["tasks"] = [name]
            with self.subTest(scene=scene), self.assertRaisesRegex(config.ConfigError, "retired"):
                config.validate(raw, [name], ROBOTS)

    def test_chosen_models_and_frozen_continuation(self):
        raw = request("home")
        raw["select"]["models"] = ["second", "first"]
        cfg = config.validate(raw, folders("home"), ROBOTS)
        eps = config.episodes(cfg)
        self.assertEqual(Counter(e["model"] for e in eps), dict(first=30, second=30))
        self.assertEqual([e["model"] for e in eps if e["task"] == "h01-01"], ["second", "first"])
        self.assertIn(
            "30 primary requests (assigned robot and opening) x 2 models = 60 episodes", config.plan_text(cfg)
        )
        with tempfile.TemporaryDirectory() as tmp:
            config.freeze(cfg, tmp, release="example")
            with patch.object(catalog, "requests", side_effect=AssertionError("do not reselect frozen rows")):
                saved = config.load_frozen(tmp)
                self.assertEqual(config.episodes(saved), eps)
            resumed = config.freeze(config.with_machine(cfg, {"parallel": 2}), tmp, release="example")
            self.assertEqual(config.episodes(resumed), eps)
            next(row for row in cfg["select"]["primary"] if row["task"] == "h01-01")["episode"] = 1
            with self.assertRaisesRegex(config.ConfigError, "frozen"):
                config.freeze(cfg, tmp, release="example")

    def test_invalid_or_incomplete_primary_never_expands(self):
        known = folders("s02")
        raw = request("s02")
        for override in (
            {"robots": "all"},
            {"robots": ["tiago_dual"]},
            {"episodes": 1},
            {"episodes": 2},
            {"primary": []},
            {"models": ["first", "first"]},
        ):
            with self.subTest(override=override), self.assertRaises(config.ConfigError):
                config.validate(dict(raw, select=raw["select"] | override), known, ROBOTS)
        for dev in ({}, {"robot": "standin"}, {"robot": "g1"}):
            with self.subTest(dev=dev), self.assertRaises(config.ConfigError):
                config.validate(dict(raw, dev=dev), known, ROBOTS)
        with self.assertRaises(config.ConfigError):
            config.validate(raw, [n for n in known if n != "s02-01"], ROBOTS)
        with self.assertRaises(config.ConfigError):
            config.validate(raw, known, ["g1"])
        with (
            patch.object(catalog, "requests", side_effect=ValueError("bad catalog")),
            self.assertRaises(config.ConfigError),
        ):
            config.validate(raw, known, ROBOTS)
        with self.assertRaises(config.ConfigError):
            config.validate(request("s06"), [n for n in folders("s06") if n != "s06-12"], ROBOTS)
        rows = catalog.requests()
        row = next(r for r in rows if r["id"] == "S02-02")
        for ordinal in (-1, 1, False):
            row["ordinal"] = ordinal
            with (
                patch.object(catalog, "requests", return_value=rows),
                self.assertRaisesRegex(config.ConfigError, "opening"),
            ):
                config.validate(raw, known, ROBOTS)

    def test_legacy_selection_does_not_consult_catalog(self):
        raw = request("s02")
        raw["select"] = dict(tasks="services", robots=["g1", "tiago_dual"], models=["first"], episodes=2)
        with patch.object(catalog, "requests", side_effect=AssertionError("legacy selection")):
            cfg = config.validate(raw, folders("s02"), ROBOTS)
            self.assertNotIn("primary", cfg["select"])
            self.assertEqual(len(config.episodes(cfg)), 60)
            self.assertIn("15 tasks x 2 robots x 1 models x 2 episodes = 60 episodes", config.plan_text(cfg))
