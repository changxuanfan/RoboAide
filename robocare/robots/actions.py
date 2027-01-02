"""Status shared by blocking calls, explicit event waits and turn boundaries."""

import math


def phase(record):
    status = record["execution_status"]
    if status == "running" and (record.get("_ready") or record.get("phase") == "holding"):
        return "holding"
    return status


def events(records, ids):
    return [
        dict(call_id=cid, execution_status=records[cid]["execution_status"], phase=state)
        for cid in ids
        if (state := phase(records[cid])) != "running"
    ]


def summary(records, active):
    pending, holding = [], []
    for cid in active:
        record = records[cid]
        for member in record.get("members", (cid,)):
            state = phase(records[member])
            if state == "running":
                pending.append(member)
            elif state == "holding":
                holding.append(member)
    return dict(pending_actions=pending, holding_actions=holding)


def wait_ticks(seconds, dt):
    # Drop rounding noise at integral tick boundaries. A fractional tick rounds up.
    ticks = seconds / dt
    return math.ceil(math.nextafter(ticks, 0.0))


def poll(records, wait, tick):
    ids = wait["ids"]
    ready = events(records, ids)
    if ids and not ready and tick < wait["deadline"]:
        return None
    reason = "event" if ready else "timeout" if ids else "idle"
    return dict(
        ok=True,
        call_id=wait["cid"],
        reason=reason,
        timeout=reason == "timeout",
        events=ready,
        still_running=[cid for cid in ids if phase(records[cid]) == "running"],
        holding=[cid for cid in ids if phase(records[cid]) == "holding"],
    )
