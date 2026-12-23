"""Exercise the launcher's device mapping without touching a driver or a network."""

import json
import sys
from types import SimpleNamespace

import pytest

from roboaide.harness import run_code
from roboaide.harness.run_code import worker

GPU = "GPU-11111111-2222-3333-4444-555555555555"


@pytest.fixture
def local_worker(tmp_path, monkeypatch):
    (tmp_path / "env/bin").mkdir(parents=True)
    (tmp_path / "env/bin/python").touch()
    monkeypatch.setattr(run_code, "CODE_ENV_NET", str(tmp_path / "env"))
    monkeypatch.setattr(run_code, "neutral_workspace", lambda path: path)
    proxy = SimpleNamespace(start=lambda: 45678, bytes_total=lambda: dict(bytes_up=0, bytes_down=0, connections=0))
    launches = []
    queries = []

    def launch(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            assert cmd[1] == "-i"
            queries.append(cmd[2])
            # Deliberately use a minor number different from the scheduler index.
            xml = f"""<nvidia_smi_log><gpu><uuid>{GPU}</uuid><minor_number>7</minor_number>
            <fb_memory_usage><used>2048 MiB</used><free>28672 MiB</free></fb_memory_usage></gpu></nvidia_smi_log>"""
            return SimpleNamespace(stdout=xml)
        launches.append((cmd, kw["env"]))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(run_code.subprocess, "run", launch)

    def run(mask, gpu=True):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        return run_code.run_code_net("pass", str(tmp_path / "workspace"), proxy, gpu=gpu)

    return run, launches, queries


@pytest.mark.parametrize("mask", ["5", "5,3", GPU])
def test_code_uses_the_render_device_and_its_memory(local_worker, monkeypatch, mask):
    run, launches, queries = local_worker
    result = run(mask)
    assert queries == [mask.split(",")[0]]
    assert result["ok"]
    assert result["usage"]["gpu_used_gb_before"] == 2.0
    assert result["usage"]["gpu_free_gb_before"] == 28.0
    assert GPU not in json.dumps(result)
    ((cmd, env),) = launches
    assert env == {}
    args = cmd[cmd.index("--workspace") :]
    monkeypatch.setattr(sys, "argv", ["worker", *args])
    monkeypatch.setattr(worker, "main_net", lambda workspace, root, port, gpu, timeout: gpu)
    assert worker.main() == (GPU, "/dev/nvidia7")
    assert all(not path[-1].isdigit() for path in worker.GPU_SHARED)


@pytest.mark.parametrize("mask,enabled", [("", True), ("-1", True), ("5", False)])
def test_cpu_workers_do_not_request_a_gpu(local_worker, mask, enabled):
    run, launches, queries = local_worker
    result = run(mask, enabled)
    assert not queries
    assert "--gpu" not in launches[0][0]
    assert result["usage"]["gpu_free_gb_before"] is None


@pytest.mark.parametrize("uuid,minor", [(GPU, ""), (GPU, "1,2"), (GPU, "-1"), ("5", "7")])
def test_worker_accepts_only_one_device(uuid, minor):
    with pytest.raises(ValueError):
        worker.gpu_device(uuid, minor)


def test_cannot_resolve_device_never_defaults_to_another_gpu(local_worker, monkeypatch):
    run, launches, _ = local_worker
    monkeypatch.setattr(run_code.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="<nvidia_smi_log/>"))
    assert not run("5")["ok"]
    assert not launches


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
    from roboaide.harness import runner

    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    extra = {} if selected is None else {"CUDA_VISIBLE_DEVICES": selected}
    env = runner._simulation_environment(extra)
    assert env.get("CUDA_VISIBLE_DEVICES") == expected


@pytest.mark.parametrize("mask", ["", "-1", "bad", "2,-1,0", "5,", "5,5", "3,5"])
def test_no_selection_can_escape_the_inherited_mask(monkeypatch, mask):
    from roboaide.harness import runner

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        runner._simulation_environment({"CUDA_VISIBLE_DEVICES": "0"})


def test_uuid_allocation_maps_to_same_card_in_single_task_and_simulator(monkeypatch):
    from roboaide.harness import batch, devices, runner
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

    from roboaide import acceleration
    from roboaide.harness import batch, cli

    seen = []

    def dry_stub(cfg, *a, **kw):
        seen.append(cfg["machine"]["gpu"])
        return dict(folder=str(tmp_path), open=[], sealed=1, episodes=1)

    monkeypatch.setattr(batch, "run", dry_stub)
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
    if requested is not None:
        raw["machine"] = {"gpu": requested}
    path = tmp_path / "batch.yaml"
    path.write_text(yaml.safe_dump(raw))
    status = cli.main(["run", str(path)])
    assert status == (0 if expected else 2)
    assert seen == ([expected] if expected else [])


def test_concurrent_slots_retain_the_assigned_physical_devices(monkeypatch, tmp_path):
    import threading

    from roboaide.harness import batch

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,3")
    cfg = dict(
        formal=True,
        machine=dict(gpu=[3, 5, 3], parallel=3, render_device="auto"),
        models=dict(agent=dict(harness="codex")),
    )
    eps = [dict(task="demo", robot="mock", model="agent", episode=i) for i in range(3)]
    gate = threading.Barrier(3, timeout=5)
    slots = []

    def record(*a, extra_env, **kw):
        slots.append(extra_env["CUDA_VISIBLE_DEVICES"])
        gate.wait()

    monkeypatch.setattr(batch, "run_episode", record)
    batch._run_pending(cfg, "", str(tmp_path), eps, {}, None, lambda _: None)
    assert sorted(slots) == ["3", "3", "5"]
    cfg["machine"]["gpu"] = [0, 3]
    with pytest.raises(ValueError, match="outside CUDA_VISIBLE_DEVICES"):
        batch._run_pending(cfg, "", str(tmp_path), eps, {}, None, lambda _: None)
    assert len(slots) == 3
