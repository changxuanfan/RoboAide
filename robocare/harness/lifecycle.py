"""One-shot delivery of asynchronous action results at a model turn boundary.

Only the simulator owns this state. An action ID is unique within an episode.
A result already read through a tool must not buy a second model turn.
"""

from time import time


def observe(state, args, result):
    if not result or not result.get("ok") or result.get("retried"):
        return
    unseen = state.setdefault("unseen", {})
    op = args["op"]
    if op == "job":
        job = result["execution"]
        if job["execution_status"] != "running" or job.get("phase") == "holding":
            unseen.pop(job["call_id"], None)
    elif op == "wait_events":
        for event in result["events"]:
            unseen.pop(event["call_id"], None)
    elif op == "stop":
        unseen.pop(result["stopped"], None)
    elif args["data"].get("wait") is False and result.get("execution_status") == "running":
        unseen[result["call_id"]] = None


def restore(state, notes):
    # Tool calls rebuild the pending IDs on replay. A delivery happens between
    # calls, so its acknowledgement must survive a rewind independently.
    for row in notes:
        if row["what"] == "turn_waiting":
            state["turn_waiting"] = True
        elif row["what"] == "turn_offered":
            state["offer"] = row["offer"]
        elif row["what"] == "turn_delivered":
            _accept(state, row["delivery"], row["ids"])


def _accept(state, number, ids):
    for cid in ids:
        state.get("unseen", {}).pop(cid, None)
    state["deliveries"] = number
    state["turn_waiting"] = False
    state.pop("offer", None)


def acknowledge(ep, number):
    state = ep.s
    if type(number) is not int or number < 1:
        return {"accepted": False}
    if number == state.get("deliveries"):
        return {"accepted": True}
    offer = state.get("offer")
    if not offer or number != offer["delivery"]:
        return {"accepted": False}
    ids = [item["call_id"] for item in offer["events"]]
    ep.log.note("turn_delivered", delivery=number, ids=ids, keep=True)
    ep.log.commit()
    _accept(state, number, ids)
    return {"accepted": True}


def turn_end(ep):
    """Wait only for explicitly asynchronous work. Never issue a robot command."""
    state = ep.s
    if ep.expire():
        return {"finished": True}
    if state.get("offer"):
        return state["offer"]
    ids = state.get("unseen")
    if not ids:
        return {}
    if not state.get("turn_waiting"):
        state["turn_waiting"] = True
        ep.log.note("turn_waiting", keep=True)
        ep.log.commit()

    read = ep.b.robot.action_events
    ready = read(ids)
    if not ready:
        # Waiting advances physics and the wall clock, but is not model time.
        ep.pause_clock(True)
        reason = ep._advance(10.0, until=lambda: bool(read(ids)), background=True)
        if reason:
            ep.external_end(reason)
            return {"finished": True}
        ep.pause_clock(False)
        ready = read(ids)
        if not ready:
            # Bound each RPC independently of a long or slow movement.
            return {"waiting": True}
    if ep.expire():
        return {"finished": True}

    # Commit the precise physics boundary even when an action finished during
    # inference. A crash before acknowledgement must reproduce the same result.
    state["offer"] = dict(delivery=state.get("deliveries", 0) + 1, events=ready)
    if ep.log.dir:
        ep.log.note("turn_offered", offer=state["offer"])
        ep.last_hash = ep.b.state_hash()
        ep.log.idle(ep.cur_call, state["steps"], ep.last_hash, model_s=ep._model_time(time()))
    return state["offer"]
