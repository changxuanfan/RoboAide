"""End-of-run projection. Keep recovery data intact until the episode finishes."""

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

from . import record_io as records
from .agent_python import Sources

# Why an API model or a script stopped without done. Anything else a client says when it leaves is free text and is dropped.
STOP_DETAILS = ("model_end_turn", "model_refusal", "model_max_tokens", "max_turns", "script_end")


def _event(event):
    # The matching call already contains its arguments.
    if event.get("src") == "robot" and event.get("type") == "tool_call":
        event.pop("args", None)
    return event


def _failure(result, python):
    """Keep structured failure evidence without retaining the full tool reply."""
    if python is not None:
        # stdout, traceback and input arguments may contain credentials.
        if python.get("exception_type"):
            return python["exception_type"]
        if type(python.get("exit_code")) is int:
            return f"exit_code={python['exit_code']}"
        return "python_failed_without_diagnostic"
    reasons = []
    for record in [result, *(result.get("member_records") or [])]:
        if not isinstance(record, dict):
            continue
        for key in ("error", "stop_error", "stop_reason", "reason", "note"):
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                if records.SECRET_TEXT.search(value.encode()):
                    return "redacted_failure"
                reasons.append(records.without_machine_names(value))
                break
    if reasons:
        return " | ".join(dict.fromkeys(reasons)).encode()[:512].decode("utf-8", "ignore")
    for key in ("execution_status", "request_status"):
        if result.get(key) in ("rejected", "unsupported", "failed", "preempted"):
            return result[key] + "_without_diagnostic"
    return "failed_without_diagnostic"


def project(row, sources):
    kind = row["k"]
    if kind == "call":
        if row["tool"] == "run_code":
            sources.call(row)
        if "response" in row:
            result = row["response"]
            if isinstance(result, dict):
                result = result.get("result", result)
            if isinstance(result, dict) and isinstance(result.get("ok"), bool):
                row["ok"] = result["ok"]
                if not result["ok"]:
                    row["error"] = _failure(result, row.get("python", {}) if row["tool"] == "run_code" else None)
            raw = json.dumps(row.pop("response"), sort_keys=True, separators=(",", ":"), allow_nan=False)
            row["response_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
        for key in ("wall_s", "motion_bytes", "key", "depth_sha256"):
            row.pop(key, None)
        if row["tool"] == "<external>":
            detail = row["args"].get("detail")
            row["args"] = {"detail": detail if detail in STOP_DETAILS else ""}
    elif kind == "event":
        _event(row)
    elif kind == "note":
        what = row["what"]
        if what not in ("start", "timeline"):
            # Retain audit exclusions, never process output, credentials,
            # private model session IDs, prompts or tool transcripts.
            keys = ("k", "what", "resume", "resumes", "continuing", "state_hash_mismatches")
            public = {k: row[k] for k in keys if k in row}
            if what == "segment":
                # Retain a version number, never arbitrary stdout from the client.
                version = row.get("tool_version")
                if isinstance(version, str) and (
                    match := re.fullmatch(
                        r"(?:codex-cli |claude )?([0-9]+\.[0-9]+\.[0-9]+)(?: \(Claude Code\))?", version
                    )
                ):
                    public["tool_version"] = match.group(1)
            if what == "model_tool":
                public.update(records.usage_counts(row))
            row = public
            if len(row) == 2 and what not in ("resume", "gave_up", "crash", "model_paused"):
                return None
    elif kind == "image":
        return None  # camera requests and timing are in the calls
    elif kind != "visual":
        raise records.SealError(f"Unrecognized log kind {kind}")
    return row


def check_motion(folder):
    """A finished writer has one header and at least the opening key frame."""
    with (Path(folder) / records.MOTION).open("rb") as f:
        end = count = 0
        for kind, _, end in records._frames(f):
            if (count < 2 and kind != count) or (count >= 2 and kind not in (1, 2)):
                raise records.SealError("Unexpected motion frame")
            count += 1
        if count < 2 or end != os.fstat(f.fileno()).st_size:
            raise records.SealError("Incomplete motion, keeping recovery files")


def compact(folder, *, result=None):
    """Atomically replace the live log. Reject damaged input instead of truncating it."""
    if result is None:
        check_motion(folder)
    manifest = records.online_manifest(folder) if result is not None else {}
    provider = manifest.get("agents", {}).get("robot", {}).get("kind")
    recover_usage = provider in ("codex", "claude_code")
    path = Path(folder) / records.LOG
    if not path.is_file() or path.is_symlink():
        raise records.SealError("Missing or linked live log")
    fd, temp = tempfile.mkstemp(dir=folder, prefix=".compact-")
    os.close(fd)
    try:
        dest = records.Log(temp)
        sources, previous = Sources(), None
        try:
            with path.open("rb") as src:
                for line in src:
                    row = records._parse_line(line[:-1]) if line.endswith(b"\n") else None
                    if row is None:
                        raise records.SealError("Incomplete log, keeping recovery files")
                    if row["k"] == "note" and row["what"] == "model_tool":
                        recover_usage = False
                    if row["k"] == "note" and row["what"] == "agent_python":
                        if previous is not None:
                            raise records.SealError("Duplicate Python source table")
                        previous = row
                        continue
                    kept = project(row, sources)
                    if kept is not None:
                        dest.append(kept)
            if recover_usage:
                # The simulator can finish before the supervisor publishes the
                # CLI aggregate. Recover only journaled counts, never session IDs.
                from .agent.stream import ClientStream

                stream = ClientStream(None, None, None, paired=False)
                stream.restore(records.records(folder, "note"))
                if report := stream.report():
                    row = dict(k="note", what="model_tool", tool=provider, usage=report["usage"], complete=False)
                    if kept := project(row, sources):
                        dest.append(kept)
            note = sources.finish(path.parent / "workspace", previous)
            if note:
                dest.append(note)
        finally:
            dest.close()
        if not dest.count or os.path.getsize(temp) != dest.size:
            raise records.SealError("Incomplete compact log")
        if result is None:
            if records._valid_prefix(temp) != (dest.count, dest.size):
                raise records.SealError("Incomplete compact log")
        else:
            # Replace the old CRC-only passes. A complete prefix can still lack
            # the terminal call or pose. Preserve the full log on any error.
            from . import review

            size = os.path.getsize(path.parent / records.MOTION)
            review.check_timeline(folder, result, manifest, size, log_name=os.path.basename(temp))
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)
