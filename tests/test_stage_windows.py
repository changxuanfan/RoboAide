"""Stage completion, event scope and trace continuity on a synthetic sample clock."""
import json
from unittest import TestCase

from roboaide.harness.grader import Grader
from roboaide.harness.predicates import Trace


def flag(key):
    return {"obs": {"key": key, "value": True}}


def sample(g, t, *active):
    values = {k: name == "obs" and p["key"] in active for k, (name, p) in g.atoms.items()}
    g.trace.add(t, int(t), values)
    return g._advance()


class StageWindows(TestCase):
    def test_incomplete_state_does_not_read_old_samples(self):
        class OnlyLast(list):
            def __getitem__(self, index):
                if index not in (-1, len(self) - 1):
                    raise AssertionError("An online state test rescanned an older sample")
                return super().__getitem__(index)

        g = Grader(dict(canary="fixture", stages=[dict(id="one", success={"all": [flag("a"), {"not": flag("b")}]})]))
        sample(g, 0)
        for k, col in g.trace.sig.items():
            g.trace.sig[k] = OnlyLast(col)
        self.assertEqual(sample(g, 1, "a", "b"), ([], [], []))
        self.assertEqual(sample(g, 1, "a"), ([], ["one"], []))

    def test_event_starts_at_stage_not_latest_sample_or_episode(self):
        cond = {"all": [{"event": {"type": "cue"}}, flag("ready")]}
        spec = dict(canary="fixture", stages=[dict(id="first", success=flag("start")), dict(id="next", success=cond)])
        g = Grader(spec)
        g.add_event(dict(type="cue", t=0.0))
        sample(g, 0)
        self.assertEqual(sample(g, 1, "start", "ready"), (["next"], ["first"], []))
        g.add_event(dict(type="cue", t=1.0))
        self.assertEqual(sample(g, 1, "start"), ([], [], []))
        restored = Grader(spec)
        restored.restore(json.loads(json.dumps(g.capture())))
        self.assertEqual(sample(restored, 2, "start", "ready"), ([], ["next"], []))
        self.assertTrue(restored.grade(None, "done")["success"])

    def test_done_then_terminal_sample_at_same_time(self):
        g = Grader(dict(canary="fixture", stages=[dict(id="one", success=flag("a"))]))
        sample(g, 0)
        g.trace.done_i = 0
        self.assertEqual(sample(g, 0, "a"), ([], [], []))
        row = g.grade(None, "done")["stages"][0]
        self.assertFalse(row["success"])
        self.assertFalse(row["completed"])
        self.assertEqual(row["tree"]["first_true_t"], 0.0)

    def test_temporal_sequence_and_terminal_rule(self):
        g = Grader(dict(canary="fixture", stages=[dict(id="one", success={"sequence": [flag("a"), flag("b")]})],
                        fail_rules=[dict(id="STOP", when=flag("bad"), desc="Stop", terminal=True)]))
        sample(g, 0, "a")
        _, completed, fired = sample(g, 0, "b", "bad")
        self.assertEqual(completed, ["one"])
        self.assertEqual([(r["id"], r["terminal"]) for r in fired], [("STOP", True)])
        self.assertEqual(sample(g, 1, "bad")[2], [])
        self.assertEqual(g.s["fail"], {"STOP": 0.0})

    def test_new_and_absent_signals(self):
        tr = Trace()
        tr.add(0, 0, {"a": True})
        tr.add(0, 0, {})
        tr.add(1, 1, {"b": True})
        tr.add(1, 2, {"a": False})
        self.assertEqual(tr.sig, {"a": [True, True, True, False], "b": [False, False, True, True]})
        self.assertEqual(Trace.from_json(json.loads(json.dumps(tr.to_json()))).sig, tr.sig)
