"""Exercise the launcher's device mapping without touching a driver or a network."""

from types import SimpleNamespace

import pytest

GPU = "GPU-11111111-2222-3333-4444-555555555555"


@pytest.mark.parametrize(
    "mask,selected,expected",
    [
        (None, None, None),
        ("", None, ""),
        ("-1", None, ""),
        ("5,3", None, "5"),
        ("5,3", "3", "3"),
        ("5,3", "", ""),
        (None, "3", "3"),
    ],
)
def test_direct_and_batch_simulators_use_one_visible_card(monkeypatch, mask, selected, expected):
    from robocare.harness import runner

    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    extra = {} if selected is None else {"CUDA_VISIBLE_DEVICES": selected}
    env = runner._simulation_environment(extra)
    assert env.get("CUDA_VISIBLE_DEVICES") == expected


@pytest.mark.parametrize("mask", ["", "-1", "bad", "2,-1,0", "5,", "5,5", "3,5"])
def test_no_selection_can_escape_the_inherited_mask(monkeypatch, mask):
    from robocare.harness import runner

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        runner._simulation_environment({"CUDA_VISIBLE_DEVICES": "0"})


def test_uuid_allocation_maps_to_same_card_in_single_task_and_simulator(monkeypatch):
    from robocare.harness import batch, devices, runner
    from tools import suite

    table = {0: (40, 39), 3: (40, 10), 5: (40, 22)}
    monkeypatch.setattr(batch, "gpu_table", lambda: table)
    monkeypatch.setattr(batch.cores_, "cores", lambda **kw: 6)
    monkeypatch.setattr(devices.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=f"5, {GPU}\n"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", f"{GPU},3")
    args = SimpleNamespace(
        action="run",
        jobs="1",
        threads=1,
        device="auto",
        tasks="pilot",
        name=None,
        model="demo",
        debug=False,
        isolated=True,
    )
    raw, _ = suite.plans(args)[0]
    assert raw["machine"]["gpu"] == [5]
    assert runner._simulation_environment()["CUDA_VISIBLE_DEVICES"] == "5"
    assert devices.visible_ids("GPU-11111111") == [5]
    with pytest.raises(ValueError, match="Duplicate"):
        devices.visible_ids(f"{GPU},5")
    monkeypatch.setattr(
        devices.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout=f"5, {GPU}\n6, {GPU[:-1]}7\n")
    )
    with pytest.raises(ValueError, match="unique"):
        devices.visible_ids("GPU-11111111")


@pytest.mark.parametrize(
    "mask,requested,expected",
    [("5,3", None, [5, 3]), ("5,3", [3, 5, 3], [3, 5, 3]), ("5,3", 0, None), ("", None, None), ("5,", None, None)],
)
def test_yaml_uses_visible_cards_and_rejects_wrong_placement(tmp_path, monkeypatch, mask, requested, expected):
    import yaml

    from robocare import acceleration
    from robocare.harness import batch, cli

    seen = []

    def dry_stub(cfg, *a, **kw):
        seen.append(cfg["machine"]["gpu"])
        return dict(folder=str(tmp_path), open=[], sealed=1, episodes=1)

    monkeypatch.setattr(batch, "run", dry_stub)
    monkeypatch.setattr(batch, "gpu_table", lambda: {5: (24, 22), 3: (24, 18)})
    monkeypatch.setattr(batch.cores_, "check_allocation", lambda *a, **kw: None)
    monkeypatch.setattr(batch, "gpu_notes", lambda cfg: [])
    monkeypatch.setattr(batch, "cpu_notes", lambda cfg: [])
    monkeypatch.setattr(acceleration, "configure", lambda *a: None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    raw = dict(
        name="fixture",
        scene="s02",
        select=dict(tasks=["s02-02"], robots=["tiago_dual"]),
        dev=dict(images="lumen"),
        models=dict(agent=dict(harness="codex", model="test")),
    )
    slots = len(expected) if expected else 1
    raw["select"]["robots"] = ["tiago_dual", "g1", "rby1a"][:slots]
    raw["machine"] = {"parallel": slots}
    if requested is not None:
        raw["machine"]["gpu"] = requested
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(raw))
    status = cli.main(["run", str(path)])
    assert status == (0 if expected else 2)
    assert seen == ([expected] if expected else [])


def test_concurrent_slots_retain_the_assigned_physical_devices(monkeypatch, tmp_path):
    import threading
    from pathlib import Path

    from robocare.harness import batch

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    cfg = dict(
        formal=True,
        machine=dict(gpu=[3, 5, 3], parallel=3, render_device="auto"),
        models=dict(agent=dict(harness="codex")),
    )
    eps = [dict(task="demo", robot="mock", model="agent", episode=i) for i in range(3)]
    gate = threading.Barrier(3, timeout=5)
    slots = []
    paths = []

    def record(*a, extra_env, **kw):
        slots.append(extra_env["CUDA_VISIBLE_DEVICES"])
        if extra_env["CUDA_VISIBLE_DEVICES"] == "3":
            path = Path(extra_env[batch.GPU_GATE])
            assert path.parent.is_dir()
            paths.append(path)
        else:
            assert batch.GPU_GATE not in extra_env
        gate.wait()

    monkeypatch.setattr(batch, "run_episode", record)
    batch._run_pending(cfg, "", str(tmp_path), eps, {}, None, lambda _: None)
    assert sorted(slots) == ["3", "3", "5"]
    assert len(paths) == 2 and paths[0] == paths[1]
    assert not paths[0].parent.exists()
    cfg["machine"]["gpu"] = [0, 3]
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        batch._run_pending(cfg, "", str(tmp_path), eps, {}, None, lambda _: None)
    assert len(slots) == 3


def test_pair_budget_requires_a_full_hardware_pair_and_explicit_concurrency(monkeypatch):
    from robocare.harness import batch

    table = {5: (16, 15.3), 3: (16, 14.75)}
    monkeypatch.setattr(batch, "gpu_table", lambda: table)
    monkeypatch.setattr(batch.cores_, "parallel_limit", lambda _: 8)
    monkeypatch.setattr(batch, "_request_lumen_rt", lambda gpu: True)

    def allocate(jobs, request=None):
        return batch.lumen_cards(4, jobs, request, action="run", allowed=[5, 3])

    assert allocate("auto") == [5, 3]
    assert allocate(4) == [5, 3, 5, 3]
    with pytest.raises(ValueError, match="memory"):
        allocate(3, [3, 3, 3])
    table[3] = (16, 14.74)
    assert allocate(3) == [5, 3, 5]
    with pytest.raises(ValueError, match="Only 3"):
        allocate(4)
    table[3] = (16, 15.3)
    monkeypatch.setattr(batch, "_request_lumen_rt", lambda gpu: gpu == "5")
    with pytest.raises(ValueError, match="Only 3"):
        allocate(4)


def test_simulators_ignore_ambient_batch_paths(monkeypatch):
    from robocare.harness import runner

    for key in (runner.GPU_GATE, runner.BATCH_LIBRARIES):
        monkeypatch.setenv(key, "unrelated")
        assert key not in runner._simulation_environment()
        assert runner._simulation_environment({key: "assigned"})[key] == "assigned"
