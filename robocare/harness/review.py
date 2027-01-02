"""Verify an archived recording and summarize the timeline for a human reviewer."""

import hashlib
import json
import math
import os
import re
import tarfile
from typing import Any

import numpy as np

from . import record_io as records
from .timing import STEP_WALL_US


def _require(test, message):
    if not test:
        raise records.RunModeError(message)


def _motion(source, receipt, byte_count):
    """Validate the timeline without a scene, model, renderer or physics engine."""
    total = receipt["perf"]["steps"]
    _require(type(total) is int and total >= 0, "Invalid step count")
    unstable = receipt["terminated"] == "sim_unstable"
    with records._open_member(source, records.MOTION) as stream:
        frames = records._frames(stream)
        header = next(frames, None)
        if header is None or header[0] != 0:
            raise records.RunModeError("Missing motion header")
        meta = json.loads(header[1])
        layout = re.fullmatch(r"qpos:(\d+),mocap_pos:(\d+),mocap_quat:(\d+)", meta["layout"])
        _require(layout is not None and meta["dtype"] == records.MOTION_DTYPE, "Unexpected motion layout")
        q, p, r = map(int, layout.groups())
        n = meta["n"]
        _require(type(n) is int and n == q + p + r and n > 0 and p * 4 == r * 3, "Invalid position counts")
        hz = meta["fps"]
        _require(hz in (10, 20), "Unexpected motion rate")
        step = 1000 // int(hz)
        dtype = np.dtype(meta["dtype"])
        count = end = 0
        opening = last = None
        tick = -1
        for kind, payload, end in frames:
            t, _, _ = records._motion_sample(kind, payload, n, dtype)
            if not count:
                _require(kind == 1, "Missing opening pose")
                opening = t
            _require(tick < total, "Extra frame after the terminal pose")
            tick = min(count * step, total)
            _require(
                records.matches_tick(t, opening, tick) and (last is None or t > last), "Unexpected frame timestamp"
            )
            last, count = t, count + 1
        if opening is None or end != byte_count:
            raise records.RunModeError("Incomplete motion frames")
        _require(total == tick or (unstable and 0 < total - tick <= step), "Missing terminal frame")
        return dict(hz=hz, frames=count, first_s=opening, last_s=opening + tick / 1000, coordinates=n)


def inspect(source) -> dict[str, Any]:
    """Check a trusted local episode directory or sealed tar. The result contains no performance verdict."""
    result = records.read_result(source)
    manifest = records.read_json_member(source, records.MANIFEST)
    _require(
        isinstance(result, dict)
        and result.get("state") == "finished"
        and isinstance(manifest, dict)
        and manifest.get("review") == "video",
        "Expected a completed video recording",
    )
    files = result.get("files")
    _require(isinstance(files, dict), "Invalid recording inventory")
    expected = {records.MANIFEST, records.MOTION, records.LOG}
    if "cameras.zip" in files and records.debug_mode(manifest):
        expected.add("cameras.zip")
    _require(set(files) == expected, "Unexpected recording members")
    if os.path.isfile(source):
        with tarfile.open(source) as archive:
            _require(records._inventory_matches(archive, [*expected, records.RESULT]), "Archive inventory mismatch")
    for name in expected:
        with records._open_member(source, name) as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            _require(files[name] == dict(bytes=stream.tell(), sha256=digest), f"Changed recording member {name}")
    info = check_timeline(source, result, manifest, files[records.MOTION]["bytes"])
    return dict(info, bytes={k: v["bytes"] for k, v in files.items()})


def _check_metrics(receipt, continuous):
    """Cross-check the receipt against the verified tick count and model clock.

    Wall time has no independent clock in Motion. Check its units and internal
    rounding consistency without treating it as authenticated timing data.
    """
    perf, efficiency = receipt["perf"], receipt["efficiency"]
    steps = perf["steps"]

    def duration(mapping, key):
        value = mapping.get(key)
        _require(type(value) in (int, float) and 0 <= value < math.inf, f"Invalid {key}")
        return value

    elapsed = duration(efficiency, "sim_time_s")
    model = duration(efficiency, "model_time_s")
    # A failed integration can reset the engine clock. Motion already checks
    # that the last usable pose was within one recording period of failure.
    if receipt["terminated"] != "sim_unstable":
        _require(elapsed == steps / 1000, "Simulation duration differs from the journal")
    if "elapsed_s" in efficiency:
        duration(efficiency, "elapsed_s")
    else:
        # Earlier recordings used a pair of clocks.
        expected = max(elapsed, model) if continuous else elapsed + model
        _require(abs(duration(efficiency, "budget_used_s") - expected) <= 0.000501, "Incorrect budget usage")

    step_ms = duration(perf, "step_ms")
    wall = duration(perf, "wall_step_s")
    _require(duration(perf, "wall_loop_s") >= wall, "Physics steps exceed loop duration")
    # wall_step_s rounds to 1 ms, step_ms to 0.0001 ms.
    n = max(1, steps)
    _require(abs(step_ms - 1000 * wall / n) <= 0.500001 / n + 0.000050001, "Incorrect mean step time")
    if "live_steps" in perf:
        live = perf["live_steps"]
        _require(isinstance(live, dict), "Invalid live step metrics")
        count = live.get("n")
        _require(type(count) is int and 0 < count <= steps, "Invalid live step count")
        p90, p99 = duration(live, "p90_ms"), duration(live, "p99_ms")
        _require(p90 <= p99, "Invalid step percentiles")
        # Nearest ranks bound the two disjoint tails. Allow half a microsecond
        # per binned step and half a millisecond for the rounded total.
        rank90, rank99 = (count * 90 + 99) // 100, (count * 99 + 99) // 100
        minimum = (rank99 - rank90) * max(0, p90 - 0.0005) + (count - rank99 + 1) * max(0, p99 - 0.0005)
        _require(minimum <= wall * 1000 + 0.500001, "Step percentiles exceed total step time")
    if "pacing" in perf:
        pacing = perf["pacing"]
        _require(continuous and isinstance(pacing, dict), "Invalid paced run")
        target = perf.get("target_wall_us_per_step")
        _require(type(target) is int and STEP_WALL_US <= target <= 100000, "Invalid pacing target")
        live_s, wait = duration(pacing, "live_s"), duration(pacing, "sleep_s")
        slow, excess = duration(pacing, "slow_s"), duration(pacing, "excess_s")
        _require(excess <= slow and slow + wait <= live_s + 0.000002, "Inconsistent pacing durations")
        _require(live_s <= perf["wall_loop_s"] + 0.000501, "Invalid live loop duration")
        measured = perf.get("live_steps", {}).get("n", 0)
        rtf = duration(pacing, "realtime_factor")
        _require(abs(rtf * live_s - measured / 1000) <= 0.000006 * live_s + 0.000002, "Invalid live speed")
    taken = receipt.get("images_taken")
    images = perf.get("images")
    measured = images.get("n") if isinstance(images, dict) else None
    _require(type(taken) is int and type(measured) is int and measured >= 0, "Invalid image count")
    # A continuous episode can terminate inside the final exposure, before
    # an image is delivered and its time is appended.
    interrupted = continuous and receipt["terminated"] != "done"
    _require(taken == measured or (interrupted and taken == measured + 1), "Inconsistent image count")


def check_timeline(source, result, manifest, motion_bytes, *, log_name=records.LOG):
    """Check the staged compact journal before publication or the finished archive."""
    receipt = records.outcome(result)
    if "formal" in result:
        _require(result["formal"] is manifest.get("formal"), "Recording formality differs from the manifest")
    _require(manifest["task"]["id"] == receipt["task_id"], "Task and recording differ")
    motion = _motion(source, receipt, motion_bytes)
    calls = counted = sounds = changes = prior_steps = openings = 0
    between = blocked_total = unclassified = 0
    visual = final = model_time = stop_detail = None
    continuous = manifest.get("clock") == "continuous"
    temperatures = set()
    failures = {}
    crashes = resumes = 0
    client_pauses = client_starts = 0
    usage = {}
    versions = []
    first = motion["first_s"]
    period = 1 / motion["hz"]
    tolerance = records.CLOCK_TOLERANCE_S
    last = last_sound = first - tolerance
    # An unstable episode may still have sounds after the last valid pose.
    sound_end = first + receipt["perf"]["steps"] / 1000 + tolerance
    with records._open_member(source, log_name) as stream:
        for line in stream:
            row = records._parse_line(line[:-1]) if line.endswith(b"\n") else None
            if row is None:
                raise records.RunModeError("Incomplete journal")
            if row["k"] == "note":
                if row.get("what") == "segment":
                    versions.append(row.get("tool_version"))
                if row.get("what") == "model_tool":
                    usage = records.usage_counts(row)
                crashes += row.get("what") == "crash"
                resumes += row.get("what") == "resume"
                client_pauses += row.get("what") == "model_paused"
                client_starts += row.get("what") == "model_running"
            if row["k"] == "note" and row.get("what") == "start":
                openings += 1
                if "runtime" in manifest:
                    _require(
                        isinstance(row.get("randomization"), dict)
                        and all(isinstance(row.get(k), str) and row[k] for k in ("assets_digest", "model_fingerprint")),
                        "Incomplete opening identity",
                    )
            elif row["k"] == "call":
                calls += 1
                if row.get("ok") is False:
                    tool = row.get("tool")
                    if isinstance(tool, str):
                        failures[tool] = failures.get(tool, 0) + 1
                if row.get("over") and ("timeout_s" in manifest or "elapsed_s" in row):
                    elapsed = receipt["efficiency"].get("elapsed_s")
                    _require(
                        type(elapsed) in (float, int) and row.get("elapsed_s") == elapsed,
                        "Recording wall time differs from the journal",
                    )
                    if "timeout_s" in manifest:
                        limit = manifest["timeout_s"]
                        _require(type(limit) in (float, int) and 0 < limit < math.inf, "Invalid timeout")
                        if row["over"] == "timeout":
                            _require(elapsed >= limit, "Premature timeout")
                if "model_s" in row:
                    sample = row["model_s"]
                    _require(
                        type(sample) in (float, int) and math.isfinite(sample) and sample >= (model_time or 0.0),
                        "Invalid model clock",
                    )
                    model_time = sample
                _require(final is None and row["call"] == calls, "Out-of-order call")
                _require(type(row.get("counted")) is bool, "Invalid call accounting")
                counted += row["counted"]
                _require(
                    row["calls"] == counted
                    and type(row.get("steps")) is int
                    and prior_steps <= row["steps"] <= receipt["perf"]["steps"],
                    "Inconsistent action progress",
                )
                if "control_step" in row or "blocked_steps" in row:
                    continuous = True
                    start, blocked = row.get("control_step"), row.get("blocked_steps")
                    _require(
                        type(start) is int
                        and type(blocked) is int
                        and blocked >= 0
                        and prior_steps <= start <= row["steps"] - blocked,
                        "Inconsistent continuous clock",
                    )
                    between += start - prior_steps
                    blocked_total += blocked
                elif row.get("tool") == "<external>" and manifest.get("clock") == "continuous":
                    # The model ended between calls. There was no final tool operation.
                    between += row["steps"] - prior_steps
                else:
                    unclassified += row["steps"] - prior_steps
                prior_steps = row["steps"]
                final = row["over"]
                if row.get("tool") == "<external>":
                    stop_detail = row["args"].get("detail") or None
                if final is not None:
                    _require(row["steps"] == receipt["perf"]["steps"], "Terminal step mismatch")
            elif row["k"] == "visual":
                stamp = row.get("t")
                _require(
                    type(stamp) in (int, float) and last <= stamp <= motion["last_s"] + tolerance,
                    "Visual event outside the timeline",
                )
                sample = first + round((stamp - first) / period) * period
                _require(
                    abs(stamp - sample) <= tolerance or abs(stamp - motion["last_s"]) <= tolerance,
                    "Visual event between motion frames",
                )
                if not changes:
                    _require(abs(row["t"] - motion["first_s"]) < 0.0001, "Missing opening display state")
                last = row["t"]
                update = row.get("state", row.get("change"))
                if not isinstance(update, dict):
                    raise records.RunModeError("Invalid visual sample")
                for key, value in update.items():
                    if key.startswith("temperature:"):
                        _require(isinstance(value, (int, float)) and math.isfinite(value), "Invalid temperature")
                        temperatures.add(key.removeprefix("temperature:"))
                visual = records.visual_update(visual, row)
                changes += 1
            elif row["k"] == "event" and row["type"] == "sound":
                _require(
                    isinstance(row.get("kind"), str)
                    and type(row.get("t")) in (float, int)
                    and last_sound <= row["t"] <= sound_end,
                    "Invalid sound event or out-of-order timestamp",
                )
                last_sound = row["t"]
                sounds += 1
    _require(openings == 1, "Expected exactly one opening note")
    _require(final and final == receipt["terminated"] and changes, "Missing terminal call or display state")
    _require(
        final == result["reason"] and counted == result["calls"] == receipt["efficiency"]["robot_calls"],
        "Recording receipt disagrees with the journal",
    )
    timing = dict(
        sim_steps=prior_steps,
        model_s=receipt["efficiency"].get("model_time_s"),
        loop_s=receipt["perf"].get("wall_loop_s"),
        clock=manifest.get("clock"),
    )
    if model_time is not None:
        _require(timing["model_s"] == model_time, "Recording model time differs from the journal")
    _check_metrics(receipt, continuous)
    target = manifest.get("protocol", {}).get("step_wall_us")
    if target is not None:
        perf = receipt["perf"]
        _require(continuous and "pacing" in perf, "Missing live timing")
        _require(target == perf.get("target_wall_us_per_step"), "Pacing target differs from manifest")
        _require(not manifest.get("formal") or target == STEP_WALL_US, "Invalid formal pacing")
    if "elapsed_s" in receipt["efficiency"]:
        timing["elapsed_s"] = receipt["efficiency"]["elapsed_s"]
    if timing["clock"] == "continuous":
        timing["steps"] = dict(
            between_calls=between,
            blocking_work=blocked_total,
            other_in_call=prior_steps - between - blocked_total - unclassified,
            unclassified=unclassified,
        )
    agent = manifest.get("agents", {}).get("robot", {})
    return dict(
        verified=True,
        perf=receipt["perf"],
        tools=dict(calls=counted, failed_by_tool=failures),
        recovery=dict(
            crashes=crashes, resumes=resumes, client_pauses=client_pauses, client_restarts=max(client_starts - 1, 0)
        ),
        model_usage=records.usage_summary(usage),
        protocol=manifest.get("protocol"),
        conditions=dict(
            tool_versions=versions,
            provider=agent.get("kind"),
            model=agent.get("model"),
            effort=agent.get("effort"),
            context_profile=agent.get("context_profile"),
            threads=manifest.get("scene", {}).get("options", {}).get("threads"),
            images=manifest.get("scene", {}).get("options", {}).get("images"),
            realtime=manifest.get("scene", {}).get("options", {}).get("realtime"),
            release=manifest.get("code", {}).get("tree_sha"),
            timeout_s=manifest.get("timeout_s"),
            engine=manifest.get("runtime", {}).get("engine") if manifest.get("runtime") else None,
            full_home=manifest.get("scene", {}).get("id") == "home"
            or bool(manifest.get("scene", {}).get("options", {}).get("full_home")),
        ),
        timing=timing,
        task=manifest["task"].get("calibration", receipt["task_id"]),
        episode=manifest["randomization"]["episode"],
        terminated=final,
        stop_detail=stop_detail,
        agent_outcome=receipt.get("agent_outcome"),
        pending_actions=receipt.get("pending_actions"),
        holding_actions=receipt.get("holding_actions"),
        action_deliveries=receipt.get("action_deliveries"),
        motion=motion,
        visual_samples=changes,
        sounds=sounds,
        temperatures=sorted(temperatures),
        debug=records.debug_mode(manifest),
        instability=receipt.get("instability"),
    )
