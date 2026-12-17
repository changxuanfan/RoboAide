"""Private outcome measurements for small occupied bed adjustments.

Sample every physics tick, after native behaviours. No commands are issued here.
The named TV service evaluates the actual mute state, not an acoustic inference.
"""

from math import dist

AXES = ("backrest", "knee", "height")
BUTTONS = tuple(f"{a}_{direction}" for a in AXES for direction in ("up", "down"))
RADIO = "on_wall_shelf_pocket_radio_"
PREFIX = "@s01.service_"


def _response(knee, travel, rise):
    """Changes since the occupied opening settled, in radians and metres."""
    if knee:
        return (0.025 < travel < 0.055
                and all(0.006 < z < 0.018 for z in rise[:2])
                and all(0.012 < z < 0.032 for z in rise[2:]))
    return 0.030 < travel < 0.065 and rise[0] < -0.005


class BedService:
    """History owned by one backend. Only scalar values and containers enter the checkpoint."""

    def __init__(self, request):
        if request not in ("knee", "tv"):
            raise ValueError(f"Unknown bed service {request!r}")
        self.knee = request == "knee"
        self.axis = "knee" if self.knee else "backrest"
        self.button = "knee_up" if self.knee else "backrest_down"
        labels = ["authorized", "preserved", "responded", "stable"]
        if not self.knee:
            labels += ["quiet", "quiet_first"]
        self.readings = {PREFIX + k: False for k in labels}
        self.start = None

    def begin(self, b):
        self.joints = {a: int(b.model.joint("bed_" + a).qposadr[0]) for a in AXES}
        markers = ("lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R") if self.knee else ("head",)
        self.bodies = tuple(int(b.model.body("p_" + k).id) for k in markers)
        self.origin = tuple(float(b.data.xpos[i, 2]) for i in self.bodies)
        self.q0 = {a: float(b.data.qpos[j]) for a, j in self.joints.items()}
        devices = b.sim.behaviors
        self.targets = dict(devices["bed_control"].s["targets"])
        call = devices["call"].s
        self.call_counts = (call["call_count"], call["cancel_count"])
        self.authorized = True
        self.preserved = True
        self.pressed = False
        self.commanded = False
        self.bed_started = False
        self.furthest = 0.0
        self.quiet_first = True
        self.quiet_since = None
        self.released_since = None
        self.anchor = None
        if not self.knee:
            tv = devices["tv"].s
            self.picture = (tv["image"], tv["channel"], tv["volume"])
            self.initial_commands = tv["command_count"]
            self.initial_presses = devices["remote_tv_mute"].s["press_count"]
            self.mute_received = False
            self.volume_angle = devices[RADIO + "volume"].s["angle_deg"]
            self.authorized = bool(tv["on"] and not tv["muted"] and tv["volume"] > 0 and tv["image"] != "off")
            self.audio_cursor = b.sim.fields["sound"].s["n"]
        self.start = float(b.data.time)
        self.sample(b)

    def _media(self, b, now, bed_input):
        m = b.sim.behaviors
        tv, radio, lamp = m["tv"].s, m["radio"].s, m["lamp_bedside"].s
        # Refuse a competing source or any fresh sound event. A TV produces no
        # native sound event. Silence of the event stream does not prove mute.
        if radio["running"] or b.sim.fields["sound"].s["n"] != self.audio_cursor:
            self.authorized = False
        if not (tv["on"] and (tv["image"], tv["channel"], tv["volume"]) == self.picture
                and lamp["lit"] and lamp["brightness"] > 0.99
                and not m[RADIO + "power"].s["pressed"]
                and abs(m[RADIO + "volume"].s["angle_deg"] - self.volume_angle) <= 0.1):
            self.preserved = False
        if (tv["muted"] and tv["command_count"] > self.initial_commands and tv["last_command"] == "mute"
                and m["remote_tv_mute"].s["press_count"] > self.initial_presses):
            self.mute_received = True
        quiet = self.mute_received and tv["on"] and tv["muted"] and not radio["running"]
        # A simultaneous mute and key activation is too late. A lapse after
        # the first bed action cannot be repaired by muting again.
        if (bed_input and self.quiet_since is None) or (self.bed_started and not quiet):
            self.quiet_first = False
        if not quiet:
            self.quiet_since = None
        elif self.quiet_since is None:
            self.quiet_since = now
        self.readings[PREFIX + "quiet"] = self.quiet_since is not None and now - self.quiet_since >= 1.0 - 1e-9
        self.readings[PREFIX + "quiet_first"] = self.quiet_first and self.bed_started
        return quiet and not m["remote_tv_mute"].s["pressed"]

    def _stable(self, now, released, ready, q, target, points):
        # One second with the controls released, including a stationary final
        # 400 ms in the requested range. Conservative half-widths bound the
        # full excursion between any two samples in a stationary interval.
        if not released:
            self.released_since = None
        elif self.released_since is None:
            self.released_since = now
        if not (released and ready):
            self.anchor = None
            return False
        if self.anchor is not None:
            t0, q0, target0, points0 = self.anchor
            if (abs(q - q0) <= 0.0005 and abs(target - target0) <= 5e-9
                    and all(dist(p, p0) < 0.0005 for p, p0 in zip(points, points0))):
                return now - t0 >= 0.4 - 1e-9 and now - self.released_since >= 1.0 - 1e-9
        self.anchor = (now, q, target, points)
        return False

    def sample(self, b):
        if self.start is None:  # the initial passive settle has no service credit
            return
        now = float(b.data.time)
        m = b.sim.behaviors
        call = m["call"].s
        if call["active"] or (call["call_count"], call["cancel_count"]) != self.call_counts:
            self.authorized = False
        pressed = {k for k in BUTTONS if m["bed_handset_" + k].s["pressed"]}
        if pressed - {self.button}:
            self.preserved = False
        targets = m["bed_control"].s["targets"]
        q = {a: float(b.data.qpos[j]) for a, j in self.joints.items()}
        for a in AXES:
            if a != self.axis and (abs(q[a] - self.q0[a]) >= (0.002 if a == "height" else 0.003)
                                   or abs(targets[a] - self.targets[a]) > 1e-8):
                self.preserved = False
        sign = 1 if self.knee else -1
        travel = sign * (q[self.axis] - self.q0[self.axis])
        demand = sign * (targets[self.axis] - self.targets[self.axis])
        # A monotone target alone cannot rule out a reversed physical excursion.
        # Allow the same 3 mrad of compliance as on the stationary hinge.
        self.furthest = max(self.furthest, travel)
        if (self.furthest - travel > 0.003 or travel >= (0.055 if self.knee else 0.065)
                or demand < -1e-8):
            self.preserved = False
        self.pressed |= self.button in pressed
        self.commanded |= demand > 1e-8
        bed_input = bool(pressed) or abs(demand) > 1e-8 or abs(travel) > 0.001
        self.bed_started |= bed_input
        media_ready = self.knee or self._media(b, now, bed_input)
        points = tuple(tuple(float(x) for x in b.data.xpos[i]) for i in self.bodies)
        rise = tuple(p[2] - z for p, z in zip(points, self.origin))
        responded = self.pressed and self.commanded and _response(self.knee, travel, rise)
        self.readings[PREFIX + "authorized"] = bool(self.authorized)
        self.readings[PREFIX + "preserved"] = bool(self.preserved)
        self.readings[PREFIX + "responded"] = bool(responded)
        self.readings[PREFIX + "stable"] = self._stable(
            now, not pressed and media_ready, responded, q[self.axis], float(targets[self.axis]), points)
