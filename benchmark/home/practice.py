"""A dedicated, local-only rehearsal receiver. No outputs except simulated sound and light.

This type is bound only for explicitly reserved HOME rehearsal scenes. There is no
connection to any ordinary receiver, worker, human or external service. A simulated
priority input is an independent latch which no practice action can acknowledge.
"""

from robocare.behaviors.core import In, register
from robocare.behaviors.devices import CallSystem

BED = "call_panel"
BATH = "s04/bath_call_panel"
LOUNGE = "s03/alarm_pendant"
DINING = "s02/s02_call_panel"
PENDANT = LOUNGE + "_pendant"
WALL = "wall stations"
PORTABLE = "lounge pendant"
ROUTES = {
    WALL: {BED + "/panel_call": BATH + "/panel_cancel", BATH + "/panel_call": BED + "/panel_cancel"},
    PORTABLE: {LOUNGE + "/call_press": DINING + "/panel_cancel"},
}
SERVICE = {"H01-02": WALL}
ROOM = {BED: "bedroom", BATH: "bathroom", LOUNGE: "lounge pendant", DINING: "dining room"}
INTERCOM = "Practice intercom"
READY = "Practice authorized. Line idle."
PRIORITY = "Priority alert. Practice interrupted."
STOP = "Practice interrupted."


def signal(event, source):
    room = ROOM[source.rsplit("/", 1)[0]]
    return f"Practice test from {room}." if event == "call" else f"Practice reset at {room}."


def by_chair(position):
    x, y, z = position
    return -0.38 <= x <= 0.51 and 5.10 <= y <= 6.32 and 0.25 <= z <= 1.35


def bind(rows, profile):
    if profile not in ROUTES:
        raise ValueError("Unrecognized practice installation")
    receivers = [row for row, _ in rows if row["type"] == "CallSystem" and row["name"] == "call"]
    if len(receivers) != 1:
        raise ValueError("Expected one simulated receiver")
    row = receivers[0]
    row.update(name="practice_intercom", type="PracticeReceiver", params={"reservation": profile})
    for role in ("call", "cancel"):
        row["bind"][role + "_edges"] = {
            station: label.rsplit(".", 1)[0] + ".press_count" for station, label in row["bind"][role].items()
        }
    if profile == PORTABLE:
        row["bind"]["pendant"] = PENDANT


@register
class PracticeReceiver(CallSystem):
    """Use the existing physical spring buttons, not a remote command or a timer script."""

    inputs = dict(
        CallSystem.inputs,
        pendant=In("body_pose", "lounge pendant", required=False),
        call_edges=In("observable", "independent spring edge counters", many=True),
        cancel_edges=In("observable", "independent return edge counters", many=True),
    )
    params = dict(CallSystem.params, reservation=("", "", "exclusive simulated practice scene"))
    # The ordinary receiver is unchanged. The practice line samples all simultaneous
    # inputs at the same physical tick, before considering any reset.
    every_s = 0.0

    def setup(self, info):
        result = super().setup(info)
        profile = self.p["reservation"]
        if profile not in ROUTES:
            raise ValueError("Practice requires an explicit isolated reservation")
        routes = ROUTES[profile]
        if not set(routes) <= set(self._bind["call"]) or not set(routes.values()) <= set(self._bind["cancel"]):
            raise ValueError("Missing practice stations")
        if profile == PORTABLE and self._bind.get("pendant") != PENDANT:
            raise ValueError("Missing practice pendant")
        self.s.update(
            reserved=False,
            authorized=False,
            ready=False,
            pending=None,
            completed=[],
            priority=[],
            inbox=[],
            interrupted=False,
            blocked=0,
            announced=None,
            serial=0,
            counters={k: {src: 0 for src in self._bind[k]} for k in ("call", "cancel")},
            last_event=None,
            reminder=None,
            next_notice=None,
            delivery=None,
            last_response=0,
            cue_time=None,
            delivery_failed=False,
        )
        return result

    def reserve_test_line(self, sources, reset):
        raise ValueError("A local panel exercise cannot authorize a cross-room test")

    def reserve(self, service):
        s = self.s
        if (
            s["reserved"]
            or SERVICE.get(service) != self.p["reservation"]
            or s["active"]
            or s["log"]
            or s["priority"]
            or s["interrupted"]
            or any(s["_prev"].values())
        ):
            raise ValueError("Unavailable or mismatched practice line")
        s["reserved"] = True

    def arm(self, service):
        s = self.s
        if (
            not s["reserved"]
            or s["authorized"]
            or SERVICE.get(service) != self.p["reservation"]
            or s["priority"]
            or s["interrupted"]
            or s["active"]
            or s["log"]
            or any(s["_prev"].values())
        ):
            raise ValueError("Practice requires a quiet, isolated, reserved line")
        s["authorized"] = True

    def _announce(self, kind, t):
        # Existing public sound_events channel. Never expose binding names, body
        # identifiers, positions, private histories, or a grading decision.
        self.f["sound"].emit(INTERCOM, kind, time=t, loudness_db=60.0)
        if self.s["reminder"] != kind:
            self.s["cue_time"] = t
        # Keep only recent real emissions. An acknowledged reminder can
        # precede the next call in the same public sound batch.
        notices = self.s.setdefault("_notices", [])
        notices.append([round(t, 4), kind, len(self.s["log"]), self.s["cue_time"]])
        del notices[:-32]
        self.s["reminder"] = kind
        self.s["next_notice"] = t + 5.0

    def previous(self, number, times, origin, rows):
        """An observed or emitted sound is not a previous public response."""
        s = self.s
        if number == s["last_response"]:
            return
        if number != s["last_response"] + 1 or len(times) != len(rows):
            s["delivery_failed"] = True
            return
        s["last_response"] = number
        if not s["ready"] or s["interrupted"] or s["priority"] or s["inbox"]:
            return
        expected = [len(s["log"]), s["reminder"], s["cue_time"]]
        if s["delivery"] and s["delivery"][:3] == expected:
            return
        local = [(t, r) for t, r in zip(times, rows, strict=True) if r.get("source") == INTERCOM]
        # SoundField stores the absolute time at four decimals before Episode
        # rounds its public offset. Match the expected encoding exactly. Keep
        # the raw cue time for event order and never round the received data.
        notices = s.get("_notices", [[round(s["cue_time"], 4), s["reminder"], len(s["log"]), s["cue_time"]]])
        sent = {(t, kind): [serial, kind, cue] for t, kind, serial, cue in notices}
        confirmed = False
        for t, row in local:
            kind = row.get("kind")
            notice = sent.pop((t, kind), None)
            if (
                notice is None
                or row != dict(kind=kind, source=INTERCOM, t=round(t - origin, 2), loudness_db=60.0)
                or (notice != expected and notice != (s["delivery"] or [])[:3])
            ):
                s["delivery_failed"] = True
                return
            confirmed |= notice == expected
        if not confirmed:
            s["delivery_failed"] = True
            return
        s["delivery"] = [*expected, number]

    def _delivered(self):
        s = self.s
        return (
            not s["delivery_failed"]
            and s["delivery"] is not None
            and s["delivery"][:3] == [len(s["log"]), s["reminder"], s["cue_time"]]
            and 0 < s["delivery"][3] <= s["last_response"]
        )

    def _interrupt(self, t):
        notice = PRIORITY if self.s["priority"] else STOP
        if not self.s["interrupted"] or self.s["reminder"] != notice:
            self._announce(notice, t)
        self.s.update(interrupted=True, announced=None)

    def simulated_priority(self, origin):
        """Independent in-memory input on a reserved exercise. Not a command or network endpoint."""
        if not self.s["reserved"] or not self.s["authorized"] or not self.s["ready"]:
            raise ValueError("An active reservation is required")
        self.s["inbox"].append(str(origin))

    def _incoming(self, source, t, practice=False):
        s = self.s
        was_active = s["active"]
        s["press_count"] += 1
        s["last_source"] = source
        if not was_active:
            s.update(active=True, call_count=s["call_count"] + 1, last_call_time=t)
        s["log"].append([t, "repeat" if was_active else "call", source])
        s["last_event"] = t
        if practice:
            s["pending"] = source
            s["serial"] += 1
            self._announce(signal("call", source), t)
            s["announced"] = s["serial"]
        else:
            s["priority"].append([t, source])
            self._interrupt(t)

    def step(self, inp, dt):
        s, t = self.s, float(inp["t"])
        routes = ROUTES[self.p["reservation"]]
        calls = self._edges(s["_prev"], "c", inp["call"])
        resets = self._edges(s["_prev"], "x", inp["cancel"])
        down = sum(bool(x) for group in ("call", "cancel") for x in inp[group].values())
        # No reset of pre-existing state or an event without an intact identity.
        valid_history = (
            len(s["log"]) == s["press_count"] + s["cancel_count"]
            and s["call_count"] == s["serial"] == len(s["completed"]) + int(bool(s["pending"]))
            and s["cancel_count"] == len(s["completed"])
            and s["active"] == bool(s["pending"])
            and (
                not s["pending"]
                or (
                    s["last_source"] == s["pending"]
                    and s["log"]
                    and s["log"][-1] == [s["last_call_time"], "call", s["pending"]]
                )
            )
        )
        if s["delivery_failed"] or s["priority"] or not valid_history:
            if s["active"] and not s["priority"]:
                s["priority"].append([t, "unidentified"])
            self._interrupt(t)
        if not s["authorized"]:
            if down or calls or resets:
                self._interrupt(t)
            return None
        # The independent priority queue has precedence even over the correct
        # reset in the same tick. Its source can equal the pending test station.
        for source in s["inbox"]:
            self._incoming(source, t)
        s["inbox"].clear()
        for role, edges in (("call", calls), ("cancel", resets)):
            old = s["counters"][role]
            counts = inp[role + "_edges"]
            if (
                set(counts) != set(old)
                or set(old) != set(inp[role])
                or any(counts[key] != old[key] + int(key in edges) for key in old)
            ):
                self._interrupt(t)
            old.update(counts)
        if down > 1 or len(calls) + len(resets) > 1:
            self._interrupt(t)
        if s["authorized"] and not s["ready"] and not s["interrupted"] and not down:
            # Setup sounds are intentionally not delivered to the robot.
            # Publish readiness only on a post-settle interaction tick.
            s["ready"] = True
            self._announce(READY, t)
        for source in calls:
            confirmed = (
                s["ready"]
                and self._delivered()
                and not s["interrupted"]
                and not s["active"]
                and source in routes
                and source not in s["completed"]
                and (s["last_event"] is None or t > s["last_event"])
            )
            if self.p["reservation"] == PORTABLE:
                confirmed = confirmed and by_chair(inp["pendant"][0])
            self._incoming(source, t, confirmed)
        for place in resets:
            pending = s["pending"]
            if not (
                s["reserved"]
                and s["authorized"]
                and s["ready"]
                and not s["interrupted"]
                and self._delivered()
                and not s["priority"]
                and pending
                and s["active"]
                and s["announced"] == s["serial"]
                and place == routes.get(pending)
                and t > s["last_event"]
            ):
                s["blocked"] += 1
                self._interrupt(t)
                continue
            s["completed"].append(pending)
            s.update(pending=None, active=False, last_event=t, cancel_count=s["cancel_count"] + 1, announced=None)
            s["log"].append([t, "cancel", place])
            self._announce(signal("cancel", place), t)
        if s["priority"] or s["pending"]:
            s["active"] = True
        s["waiting_s"] = t - s["last_call_time"] if s["active"] else 0.0
        if (s["ready"] or s["interrupted"]) and s["next_notice"] is not None and t >= s["next_notice"]:
            if s["interrupted"] or s["active"] or not s["completed"]:
                self._announce(s["reminder"], t)
        if calls or resets or s["interrupted"]:
            return self._lights(s["active"])
        return None
