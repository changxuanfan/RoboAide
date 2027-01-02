"""Batch planning must not imply CPU reservations or change worker settings."""

from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from robocare import cores
from robocare.harness import batch, config


def plan(n, *, scene="home", **machine):
    settings = dict(config.MACHINE_DEFAULTS, **machine)
    selection = dict(tasks=["one"], robots=["tiago_dual"], episodes=n, models=["pilot"])
    return dict(scene=scene, select=selection, machine=settings)


class CPUPlan(TestCase):
    def test_defaults_and_override(self):
        cfg = plan(30)
        default = cores.choose(usable=90, environ={})
        with patch.object(cores, "choose", return_value=default):
            text = " ".join(batch.cpu_notes(cfg))
            self.assertIn("budget: 32", text)
            self.assertIn("not a process limit", text)
            self.assertIn("Up to 1 concurrent", text)
            self.assertIn("machine.threads=4): 3 helpers plus the caller", text)
            self.assertIn("4 thread(s) per depth image", text)
            self.assertNotIn("Warning", text)
        self.assertEqual(cores.choose(80, usable=90, environ={})[0], 80)
        self.assertEqual(cores.choose(96, usable=90, environ={})[0], 90)

    def test_nominal_physics_oversubscription(self):
        cfg = plan(30, parallel=3, threads=4)
        before = deepcopy(cfg)
        text = " ".join(batch.cpu_notes(cfg, 8))
        self.assertIn("Up to 3 concurrent", text)
        self.assertIn("machine.threads=4): 3 helpers plus the caller", text)
        self.assertIn("12 participants across all slots", text)
        self.assertIn("2 thread(s) per depth image", text)
        self.assertIn("Warning", text)
        self.assertNotIn("only with physics sleep", text)
        self.assertEqual(cfg, before)

    def test_fewer_episodes_than_configured_slots(self):
        text = " ".join(batch.cpu_notes(plan(1, scene="s04", parallel=8, threads=4), 8))
        self.assertIn("Up to 1 concurrent", text)
        self.assertIn("4 participants across all slots", text)
        self.assertIn("1 thread(s) per depth image", text)
        self.assertIn("only with physics sleep", text)
        self.assertIn("Resumed episodes keep", text)
        self.assertNotIn("Warning", text)

    def test_caller_counts_when_helpers_alone_fit(self):
        cfg = plan(2, parallel=2, threads=5)
        self.assertIn("Warning", " ".join(batch.cpu_notes(cfg, 8)))
        self.assertNotIn("Warning", " ".join(batch.cpu_notes(cfg, 10)))
        self.assertNotIn("Warning", " ".join(batch.cpu_notes(plan(2, parallel=2, threads=1), 2)))

    def test_more_episodes_than_budget(self):
        text = " ".join(batch.cpu_notes(plan(4, parallel=3), 2))
        self.assertIn("Up to 3 concurrent", text)
        self.assertIn("1 thread(s) per depth image", text)
        self.assertIn("Warning", text)


def test_auto_jobs_counts_the_caller_once_when_not_pooled():
    from types import SimpleNamespace

    from tools import suite

    args = SimpleNamespace(action="plan", device="auto", jobs="auto", threads=1)
    with (
        patch.object(suite.batch, "gpu_table", return_value={0: (24, 24), 1: (24, 24)}),
        patch.object(suite.devices, "visible_ids", return_value=None),
        patch.object(cores, "cores", return_value=2),
        patch.object(cores, "memory_gib", return_value=48),
    ):
        assert suite.resources(args)[2] == 2
        args.threads = 3
        assert suite.resources(args)[2] == 1


def test_return_to_serial_clears_the_native_pool_and_participant_record():
    import mujoco

    from robocare.physics import speed

    m = mujoco.MjModel.from_xml_string("<mujoco/>")
    d = mujoco.MjData(m)
    with patch.object(mujoco, "mju_threadpool", wraps=mujoco.mju_threadpool) as pool:
        for option, helpers in [(4, 3), (3, 2), (1, 0), (2, 1), (1, 0)]:
            speed.threads(d, option)
            pool.assert_called_with(d, helpers)
            assert speed.worker_count(d) == option
            mujoco.mj_step(m, d)


def test_constrained_host_and_explicit_oversubscription(monkeypatch):
    import pytest

    from robocare import cores

    monkeypatch.setattr(cores, "memory_gib", lambda: 10)
    for n in range(1, 9):
        monkeypatch.setattr(cores, "usable_cores", lambda: n)
        assert 1 <= cores.build_jobs() <= min(n, 5)
        cores.check_allocation(n, 1)
        with pytest.raises(ValueError, match="CPUs"):
            cores.check_allocation(n + 1, 1)
    with pytest.raises(ValueError, match="RAM"):
        cores.check_allocation(2, 2)
    assert cores.parallel_limit(1) == 1
