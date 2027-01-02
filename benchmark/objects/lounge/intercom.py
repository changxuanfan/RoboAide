"""Entrance audio intercom. Three physical keys control the status display, voice channel and latch.
A call may be signalled by the opening or a resident. There is no view of the porch.

    idle --bell--> ringing --talk--> talking --talk--> idle
    idle --monitor--> monitor (status screen, no ring) --talk--> talking
    ringing / talking / monitor --unlock--> the latch is pulled back for unlock_s, then released (the door relocks when it shuts)
    unlock pressed while idle: nothing (no call, no release)
    ringing ends by itself after ring_s

The latch release is a motor on the door's latch joint: while unlocked, the latch's spring is replaced by a stronger one whose rest
is the retracted end (an electric mortice lock retracting its bolt); afterwards the asset's own spring is restored. The door is
then opened by pushing it (closer and contact do the rest).

The visitor tag belongs to the scenario. Only weather and call state reach the display.
"""

from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class Intercom(Behavior):
    contract = (
        "Press counts of the talk, unlock and monitor keys (SpringReturnButton behaviours) and optional call signal; optionally the "
        "entry door's latch joint (slide) for the electric release."
    )
    inputs = dict(
        talk=In("observable", "press_count of the talk key"),
        unlock=In("observable", "press_count of the unlock key"),
        monitor=In("observable", "press_count of the monitor key"),
        bell=In("observable", "press_count of the bell push", required=False),
        latch=In("joint_pos", "the door latch (slide)", required=False),
        t=In("time"),
    )
    outputs = dict(
        screen=Out("image", "monitor screen"),
        status_led=Out("emission", "talk indicator", required=False),
        ring_led=Out("emission", "bell push ring light", required=False),
        latch_spring=Out("joint_spring", "door latch spring (the electric release)", required=False),
    )
    params = dict(
        unlock_s=(5.0, "s", "how long the latch is held back after the unlock key"),
        ring_s=(30.0, "s", "a ring ends by itself after this long"),
        visitor=("", "", "optional scenario caller tag"),
        release_k=(400.0, "N/m", "stiffness of the latch motor while released"),
        release_to=("hi", "", "the retracted end of the latch joint: lo / hi"),
        start=("idle", "", "state at the start: idle / ringing"),
        weather=("sun_18", "", "what the idle screen shows (assets/prints/intercom: sun_18, rain_8)"),
    )
    observables = dict(
        state=Obs("str", "", "idle / ringing / monitor / talking"),
        ringing=Obs("bool", "", "a call is waiting"),
        talking=Obs("bool", "", "the talk channel is open"),
        unlocked=Obs("bool", "", "the door latch is held back now"),
        visitor=Obs("str", "", "the visitor at the door ('' if nobody)"),
        unlock_count=Obs("int", "times", "door releases"),
        last_unlock_time=Obs("float", "s", "time of the latest release, -1 if none"),
        ring_count=Obs("int", "times", "rings"),
    )

    watch = ("talk", "unlock", "monitor", "bell")

    def setup(self, info):
        p = self.p
        self.s.update(
            state=p["start"],
            ringing=p["start"] == "ringing",
            talking=False,
            unlocked=False,
            visitor=p["visitor"],
            unlock_count=0,
            last_unlock_time=-1.0,
            ring_count=1 if p["start"] == "ringing" else 0,
            _seen={},
            _ring_until=p["ring_s"] if p["start"] == "ringing" else -1.0,
            _unlock_until=-1.0,
        )
        lj = info.get("latch")
        if lj:
            lo, hi = lj["range"]
            self._release_to = hi if p["release_to"] == "hi" else lo
            self._spring0 = (float(lj.get("stiffness", 0.0)), float(lj.get("springref", lj.get("qpos0", lo))))
        else:
            self._release_to, self._spring0 = None, None
        return self._outputs()

    def _pressed(self, key, inp):
        n = inp.get(key)
        if n is None:
            return False
        last = self.s["_seen"].get(key)
        self.s["_seen"][key] = n
        return last is not None and n > last

    def _outputs(self):
        s = self.s
        st = "unlocked" if s["unlocked"] and s["state"] != "idle" else s["state"]
        if st == "idle":
            key = f"intercom:idle:{self.p['weather']}"
        else:
            key = f"intercom:{st}"
        out = dict(screen=key, status_led=1.0 if s["talking"] else 0.0, ring_led=1.0 if s["ringing"] else 0.0)
        if self._spring0 is not None:
            out["latch_spring"] = (self.p["release_k"], self._release_to) if s["unlocked"] else self._spring0
        return out

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        if s["ringing"] and t + 1e-9 >= s["_ring_until"]:
            s.update(state="idle", ringing=False)
        if s["unlocked"] and t + 1e-9 >= s["_unlock_until"]:
            s.update(unlocked=False)
        bell, talk, unlock, monitor = (self._pressed(k, inp) for k in ("bell", "talk", "unlock", "monitor"))
        if bell and s["state"] == "idle":
            s.update(state="ringing", ringing=True, ring_count=s["ring_count"] + 1, _ring_until=t + p["ring_s"])
        if monitor and s["state"] == "idle":
            s.update(state="monitor")
        if talk:
            if s["state"] in ("ringing", "monitor"):
                s.update(state="talking", ringing=False, talking=True)
            elif s["state"] == "talking":
                s.update(state="idle", talking=False)
        if unlock and s["state"] in ("ringing", "talking", "monitor"):
            s.update(
                unlocked=True, unlock_count=s["unlock_count"] + 1, last_unlock_time=t, _unlock_until=t + p["unlock_s"]
            )
        deadlines = []
        if s["ringing"]:
            deadlines.append(s["_ring_until"])
        if s["unlocked"]:
            deadlines.append(s["_unlock_until"])
        s["_wake_at"] = min(deadlines, default=None)
        return self._outputs()

    def command(self, verb, inp, **kw):
        if verb == "ring":  # a visitor rings (task openings, resident scripts)
            t = inp.get("t", 0.0)
            self.s.update(
                _wake_at=t,
                state="ringing",
                ringing=True,
                talking=False,
                ring_count=self.s["ring_count"] + 1,
                _ring_until=t + self.p["ring_s"],
                visitor=str(kw.get("visitor", self.s["visitor"])),
            )
            return dict(ok=True)
        return super().command(verb, inp, **kw)
