"""Foyer and porch: big-button corded phone, combination key lockbox, lockable wall mailbox, automatic stick umbrella.

What is real physics and what is computed here:
    Telephone      real: the hook switch pressed down by the handset (handset weight against its spring), every key's travel and
                   return, the volume slider, the coiled cord pulling on the handset.
                   computed: the phone line (dial tone, dialling, ringback, connected, busy, incoming ring), the contact list, the
                   incoming-call lamp, the display text, the volume slider's three detent springs.
    ComboDials     real: whether the box opens is pure geometry (the pawls drop into the wheel notches or not, the push rod pushes
                   the catch, the catch holds the hook), the wheel detents (spring ball and star wheel).
                   computed: read-only; wheel angles to digits, door state, scrambled or not.
    KeyCylinder    real: the key enters the keyway (blade between the keyway walls), turning the key turns the plug (blade
                   against the walls), the bolt holds the door (contact).
                   computed: right key or not and fully inserted (the real thing: pins lifted flush by the key's bitting); when
                   true the plug's rotation limit is released, otherwise the plug is pinned where it is.
    UmbrellaState  real: opening (the button pulls the latch through a wire, a spring pushes the runner up, the ribs open
                   through four-bar links), closing (pull the runner down, the latch is pressed in by its ramp and snaps out to
                   hold), the strap holding the ribs closed.
                   computed: the canopy collision panels switch on when open, the strap ring's collision when fastened; rain
                   water held in the canopy, dripping (through the liquid field) and drying.
    StrapSnap      the strap's press stud: a spring pulling it home within snap_deg of closed.

Ported from an earlier implementation, logic unchanged; display texts and contact names are English
(module table TEXT and the binding helpers' defaults).
"""

import math

import numpy as np

from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, need_stable, register, travel

TEXT = dict(idle="CLEARCALL  CC-88", incoming="Call {}", missed="Missed {}", unknown="unknown number")


# ====================================================================== big-button corded phone
@register
class Telephone(Behavior):
    """The line of a corded phone. Off hook (hook switch up) or the speaker key -> dial tone; digits or a photo key -> dialling; a
    number in the contact list -> ringback, the other side answers after answer_s (connected); a number not in the list once it
    has enough digits -> invalid (busy tone). An incoming call (command `incoming`) flashes the call lamp and sets ringing; going
    off hook or pressing the speaker key while it rings answers. Hanging up (handset back on the hook switch, or the speaker key
    again in speaker mode) ends the call. With the handset not seated (hook switch not pressed) an incoming call cannot get
    through and counts one busy_reject."""

    every_s = 0.004
    contract = (
        "Hook switch slide joint `hook` (pressing down is positive, limited); key slide joints (keys: {key name: joint}, names "
        "d0-d9, star, hash, p1-p4, spk); volume slider joint `vol` (optional)."
    )
    inputs = dict(
        hook=In("joint_pos", "hook switch joint"),
        keys=In("joint_pos", "{key name: key joint}", many=True),
        vol=In("joint_pos", "volume slider joint", required=False),
        t=In("time"),
    )
    outputs = dict(
        vol_spring=Out(
            "joint_spring", "detent spring of the three volume steps, bind the same joint as vol", required=False
        ),
        led=Out("emission", "incoming-call lamp", required=False),
        spk_led=Out("emission", "speaker lamp", required=False),
        lcd=Out("text", "caller display", required=False),
    )
    params = dict(
        contacts=({}, "", "{photo key: [name, number]}"),
        directory=({}, "", "other known numbers {number: name} (photo keys are added)"),
        answer_s=(4.0, "s", "ringback before the other side answers"),
        ring_s=(30.0, "s", "an incoming call rings this long by default, then hangs up"),
        hook_on=(0.75, "", "hook switch travel fraction above this: on hook"),
        hook_off=(0.50, "", "below this: off hook"),
        press_frac=(0.6, "", "key travel fraction above this: pressed"),
        release_frac=(0.3, "", "below this: released"),
        vol_pos=([0.0, 0.012, 0.024], "m", "joint positions of the three volume steps"),
        vol_k=(170.0, "N/m", "stiffness of the volume detent spring"),
        max_digits=(11, "digits", "this many digits without a match: invalid number"),
    )
    observables = dict(
        off_hook=Obs("bool", "", "handset lifted (hook switch up)"),
        speaker=Obs("bool", "", "speaker on"),
        line=Obs("str", "", "line: idle / dial_tone / dialing / ringback / connected / ended / invalid / ringing"),
        dialed=Obs("str", "", "number dialled this time"),
        connected_to=Obs("str", "", "who the call is with (name), empty when none"),
        ringing=Obs("bool", "", "the phone is ringing"),
        caller=Obs("str", "", "the incoming caller (name or number)"),
        volume=Obs("int", "step", "volume 1-3"),
        missed_calls=Obs("int", "", "calls not answered (including those that got a busy line)"),
        busy_rejects=Obs("int", "", "incoming calls that could not get through because the handset was not seated"),
        offhook_idle_s=Obs("float", "s", "time off hook without a call (handset not put back)"),
        key_presses=Obs("int", "", "key presses so far"),
        last_key=Obs("str", "", "last key pressed"),
        call_s=Obs("float", "s", "duration of the current call"),
        log=Obs("list", "", "events: [time, event, detail]"),
    )

    watch = tuple(role for role in inputs if role != "t")

    def _active(self):
        # Keep ring and call timers live even with no key movement.
        return self.s["ringing"] or self.s["off_hook"] or self.s["speaker"]

    def setup(self, info):
        p = self.p
        h = info["hook"]
        self.h0, self.h1 = travel(h, "auto", self.name)
        self.krest = (
            {k: travel(j, "auto", self.name) for k, j in info["keys"].items()}
            if isinstance(info["keys"], dict)
            else None
        )
        if self.krest is None:
            raise BindingError(f"behaviour {self.name} (Telephone): bind keys as {{key name: joint}}")
        self.dir = {str(v[1]): str(v[0]) for v in p["contacts"].values()}
        self.dir.update({str(k): str(v) for k, v in p["directory"].items()})
        out = {}
        vol_i = 0
        if "vol" in info:
            j = info["vol"]
            need_stable(f"behaviour {self.name} (Telephone)", j, p["vol_k"], info["dt"])
            vol_i = int(np.argmin([abs(j["pos"] - x) for x in p["vol_pos"]]))
            out["vol_spring"] = (p["vol_k"], p["vol_pos"][vol_i])
        on = _frac(h["pos"], self.h0, self.h1) >= p["hook_on"]
        self.s.update(
            off_hook=not on,
            speaker=False,
            line="idle",
            dialed="",
            connected_to="",
            ringing=False,
            caller="",
            volume=vol_i + 1,
            missed_calls=0,
            busy_rejects=0,
            offhook_idle_s=0.0,
            key_presses=0,
            last_key="",
            call_s=0.0,
            log=[],
            _pressed={k: False for k in self.krest},
            _t_ans=-1.0,
            _ring_end=-1.0,
            _call_t0=-1.0,
            _vol_i=vol_i,
            _idle0=-1.0,
            _lcd="",
        )
        out.update(led=[0.0, 1.0, 0.1, 0.05], spk_led=[0.0, 0.2, 1.0, 0.3], lcd=TEXT["idle"])
        self.s["_lcd"] = TEXT["idle"]
        return out

    def command(self, verb, inp, caller=None, number=None, ring_s=None, **kw):
        s, t = self.s, inp["t"]
        if verb == "incoming":  # someone calls in: caller is a name (or a number)
            who = str(caller if caller is not None else self.dir.get(str(number), number or TEXT["unknown"]))
            if s["off_hook"] or s["speaker"]:
                s["busy_rejects"] += 1
                s["missed_calls"] += 1
                s["log"].append([t, "busy_reject", who])
                return dict(ok=False, reason="busy", caller=who)
            s.update(
                ringing=True,
                caller=who,
                line="ringing",
                _ring_end=t + float(ring_s if ring_s is not None else self.p["ring_s"]),
            )
            s["log"].append([t, "incoming", who])
            return dict(ok=True, caller=who)
        if verb == "remote_hangup":  # the other side hung up
            if s["line"] in ("connected", "ringback"):
                s["log"].append([t, "remote_hangup", s["connected_to"] or s["dialed"]])
                s.update(line="ended", connected_to="")
                return dict(ok=True)
            if s["ringing"]:
                self._missed(t)
                return dict(ok=True)
            return dict(ok=False, reason="no_call")
        return super().command(verb, inp, **kw)

    def _missed(self, t):
        s = self.s
        s["missed_calls"] += 1
        s["log"].append([t, "missed", s["caller"]])
        s.update(ringing=False, line="idle")
        if self._ready is not None:
            self._ready.invalidate()  # a remote hangup must also update the LCD and lamps

    def _dial(self, t):
        s = self.s
        num = s["dialed"]
        if num in self.dir:
            s.update(line="ringback", _t_ans=t + self.p["answer_s"])
            s["log"].append([t, "dial", num])
        elif len(num) >= self.p["max_digits"] or (len(num) >= 8 and not num.startswith("1")):
            s["line"] = "invalid"
            s["log"].append([t, "invalid", num])
        else:
            s["line"] = "dialing"

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        out = {}
        fh = _frac(inp["hook"], self.h0, self.h1)
        was_active = s["off_hook"] or s["speaker"]
        if s["off_hook"] and fh >= p["hook_on"]:
            s["off_hook"] = False
        elif not s["off_hook"] and fh <= p["hook_off"]:
            s["off_hook"] = True
            if s["speaker"]:  # handset lifted during a speaker call: the call moves to the handset, speaker lamp off
                s["speaker"] = False
        keys = []
        for k, q in inp["keys"].items():
            r0, r1 = self.krest[k]
            f = _frac(q, r0, r1)
            if not s["_pressed"][k] and f >= p["press_frac"]:
                s["_pressed"][k] = True
                keys.append(k)
            elif s["_pressed"][k] and f <= p["release_frac"]:
                s["_pressed"][k] = False
        for k in keys:
            s["key_presses"] += 1
            s["last_key"] = k
            if k == "spk":
                if s["speaker"]:
                    s["speaker"] = False
                elif not s["off_hook"]:
                    s["speaker"] = True
        active = s["off_hook"] or s["speaker"]
        if active and not was_active:
            if s["ringing"]:
                s.update(ringing=False, line="connected", connected_to=s["caller"], _call_t0=t)
                s["log"].append([t, "answer", s["caller"]])
            else:
                s.update(line="dial_tone", dialed="", _idle0=t)
                s["log"].append([t, "off_hook", "speaker" if s["speaker"] else "handset"])
        elif was_active and not active:
            if s["line"] == "connected":
                s["log"].append([t, "hangup", s["connected_to"]])
            else:
                s["log"].append([t, "on_hook", s["dialed"]])
            s.update(line="idle", dialed="", connected_to="", call_s=0.0, offhook_idle_s=0.0, _idle0=-1.0)
        if active:
            for k in keys:
                if s["line"] in ("dial_tone", "dialing"):
                    if k.startswith("d") or k in ("star", "hash"):
                        s["dialed"] += {"star": "*", "hash": "#"}.get(k, k[1:])
                        self._dial(t)
                    elif k in p["contacts"]:
                        s["dialed"] = str(p["contacts"][k][1])
                        self._dial(t)
            if s["line"] == "ringback" and t >= s["_t_ans"]:
                s.update(line="connected", connected_to=self.dir.get(s["dialed"], s["dialed"]), _call_t0=t)
                s["log"].append([t, "connected", s["connected_to"]])
            if s["line"] == "connected":
                s["call_s"] = t - s["_call_t0"]
            s["offhook_idle_s"] = (t - s["_idle0"]) if (s["line"] == "dial_tone" and s["_idle0"] >= 0) else 0.0
        if s["ringing"] and t >= s["_ring_end"]:
            self._missed(t)
        # volume
        if "vol" in inp:
            q = inp["vol"]
            pos = p["vol_pos"]
            i = s["_vol_i"]
            near = int(np.argmin([abs(q - x) for x in pos]))
            if near != i and abs(q - pos[i]) > 0.55 * abs(pos[near] - pos[i]):
                s["_vol_i"] = near
                s["volume"] = near + 1
                out["vol_spring"] = (p["vol_k"], pos[near])
        # lamps and display
        on = s["ringing"] and (t % 1.0) < 0.5
        out["led"] = [1.0 if on else 0.0, 1.0, 0.1, 0.05]
        out["spk_led"] = [1.0 if s["speaker"] else 0.0, 0.2, 1.0, 0.3]
        if s["ringing"]:
            txt = TEXT["incoming"].format(s["caller"])
        elif s["line"] == "connected":
            txt = f"{s['connected_to']}  {int(s['call_s']) // 60:02d}:{int(s['call_s']) % 60:02d}"
        elif s["line"] in ("dialing", "ringback", "invalid") and s["dialed"]:
            txt = s["dialed"]
        elif s["missed_calls"] and not active:
            txt = TEXT["missed"].format(s["missed_calls"])
        else:
            txt = TEXT["idle"]
        if txt != s["_lcd"]:
            s["_lcd"] = txt
            out["lcd"] = txt
        return out


# ====================================================================== combination key lockbox (read-only)
@register
class ComboDials(Behavior):
    """State of a four-wheel combination key lockbox, read-only: opening is entirely the asset's geometry (pawls, notches, push
    rod, catch, hook); this converts the wheel angles to digits and reports the door."""

    every_s = 0.01
    contract = (
        "Wheel hinge joints `wheels` (list, left to right; one step_deg forward adds 1 to the digit); push-button slide "
        "joint `slider`; door hinge joint `door`; optional dust cover `cover`."
    )
    inputs = dict(
        wheels=In("joint_pos", "wheel joints (list)", many=True),
        slider=In("joint_pos", "push button"),
        door=In("joint_pos", "door"),
        cover=In("joint_pos", "dust cover", required=False),
        t=In("time"),
    )
    params = dict(
        code=("1962", "", "the code (only for at_code / scrambled; the real code is in the wheels' geometry)"),
        step_deg=(36.0, "deg", "per step"),
        seat_tol_deg=(6.0, "deg", "this close to the nearest step counts as on a digit"),
        open_deg=(10.0, "deg", "door open past this"),
        cover_open_deg=(30.0, "deg", "dust cover lifted past this"),
    )
    observables = dict(
        digits=Obs("list", "", "the four wheels' digits"),
        text=Obs("str", "", "the four digits read off the wheels"),
        seated=Obs("bool", "", "all four wheels on a step"),
        at_code=Obs("bool", "", "all four digits right"),
        wrong_digits=Obs("int", "digits", "digits that differ from the code"),
        scrambled=Obs("bool", "", "scrambled (at least two digits wrong)"),
        button_mm=Obs("float", "mm", "push button travel"),
        door_deg=Obs("float", "deg", "door opening angle"),
        door_open=Obs("bool", "", "door open"),
        cover_open=Obs("bool", "", "dust cover lifted"),
        open_count=Obs("int", "", "times the door opened"),
        last_open_time=Obs("float", "s", "time of the last opening, -1 before"),
    )

    def setup(self, info):
        self.s.update(
            digits=[0, 0, 0, 0],
            text="0000",
            seated=True,
            at_code=False,
            wrong_digits=4,
            scrambled=True,
            button_mm=0.0,
            door_deg=0.0,
            door_open=False,
            cover_open=False,
            open_count=0,
            last_open_time=-1.0,
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        st = math.radians(p["step_deg"])
        ws = inp["wheels"]
        ws = list(ws.values()) if isinstance(ws, dict) else list(ws)
        dg, seated = [], True
        for q in ws:
            n = q / st
            k = int(round(n))
            seated &= abs(n - k) * p["step_deg"] <= p["seat_tol_deg"]
            dg.append(k % 10)
        s["digits"] = dg
        s["text"] = "".join(str(d) for d in dg)
        s["seated"] = bool(seated)
        code = str(p["code"])
        s["wrong_digits"] = sum(1 for a, b in zip(s["text"], code) if a != b)
        s["at_code"] = s["wrong_digits"] == 0 and seated
        s["scrambled"] = s["wrong_digits"] >= 2
        s["button_mm"] = inp["slider"] * 1000.0
        d = math.degrees(inp["door"])
        s["door_deg"] = d
        op = d > p["open_deg"]
        if op and not s["door_open"]:
            s["open_count"] += 1
            s["last_open_time"] = inp["t"]
        s["door_open"] = op
        if "cover" in inp:
            s["cover_open"] = math.degrees(inp["cover"]) > p["cover_open_deg"]


# ====================================================================== key cylinder
@register
class KeyCylinder(Behavior):
    """Key cylinder: with the right key fully in (tip deeper than depth_ok into the keyway, within lateral_ok of its centre line and
    angle_ok of its direction) the plug's rotation limit is released; otherwise the plug is pinned at its current angle (the real
    thing: pins not lifted flush, the plug cannot turn). Turning the plug is the key blade pushing on the keyway walls (real
    contact); the bolt holding the door is real contact too."""

    every_s = 0.004
    contract = (
        "Plug hinge joint `cyl` (limited, 0 = locked); keyway frame `keyway` (z: insertion direction); key tip frames `keys` "
        "({key name: frame}, z: insertion direction); optional door joint `door`."
    )
    inputs = dict(
        cyl=In("joint_pos", "plug joint"),
        keyway=In("frame_pose", "keyway frame"),
        keys=In("frame_pose", "{key name: key tip frame}", many=True, required=False),
        door=In("joint_pos", "door joint", required=False),
        t=In("time"),
    )
    outputs = dict(
        limit=Out("joint_range", "the plug's limit, bind the same joint"),
        hold=Out(
            "equality_active",
            "{key name: weld between the key and the plug} (turned off the locked position the key cannot be pulled)",
            many=True,
            required=False,
        ),
        hold_set=Out(
            "equality_capture", "the same, capturing the relative pose before activating", many=True, required=False
        ),
    )
    params = dict(
        right=("mailbox", "", "name of the key (in keys) that opens this lock"),
        depth=(0.0245, "m", "keyway depth (to the shoulder)"),
        depth_ok=(0.0225, "m", "tip this deep counts as fully in"),
        lateral_ok=(0.0015, "m", "tip within this of the keyway centre line"),
        angle_ok=(15.0, "deg", "angle between key and keyway directions within this"),
        locked_deg=(15.0, "deg", "plug turned less than this: locked"),
        open_deg=(3.0, "deg", "door open past this"),
        hold_deg=(10.0, "deg", "plug turned past this: the inserted key cannot be pulled"),
    )
    observables = dict(
        key_in=Obs("str", "", "name of the fully inserted key (right or not), empty when none"),
        inserted=Obs("bool", "", "the right key is fully in"),
        depth_mm=Obs("float", "mm", "depth of the key nearest the keyway"),
        wrong_key_tries=Obs("int", "", "times a wrong key was fully inserted"),
        turn_deg=Obs("float", "deg", "plug rotation"),
        locked=Obs("bool", "", "locked"),
        door_deg=Obs("float", "deg", "door opening angle"),
        door_open=Obs("bool", "", "door open"),
        unlock_count=Obs("int", "", "unlocks"),
        lock_count=Obs("int", "", "locks"),
    )

    watch = ("cyl", "keyway", "keys", "door")

    def setup(self, info):
        j = info["cyl"]
        self.lo, self.hi = j["range"]
        q = j["pos"]
        lk = math.degrees(q) < self.p["locked_deg"]
        self.s.update(
            key_in="",
            inserted=False,
            depth_mm=0.0,
            wrong_key_tries=0,
            turn_deg=math.degrees(q),
            locked=lk,
            door_deg=0.0,
            door_open=False,
            unlock_count=0,
            lock_count=0,
            _free=False,
            _hold=float(q),
            _held="",
        )
        out = dict(limit=self._pin(q))
        if "hold" in self._bind:
            out["hold"] = {k: False for k in self._bind["hold"]}
        return out

    def _pin(self, q):
        e = math.radians(0.3)
        return (max(self.lo, q - e), min(self.hi, q + e)) if self.hi - self.lo > 2 * e else (self.lo, self.hi)

    def step(self, inp, dt):
        s, p = self.s, self.p
        kp, kR = inp["keyway"]
        ax = kR[:, 2]
        best, bd, who = None, -1.0, ""
        for name, (tp, tR) in (inp.get("keys") or {}).items():
            v = tp - kp
            d = float(v @ ax)
            lat = float(np.linalg.norm(v - d * ax))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(tR[:, 2] @ ax)))))
            if lat < 0.01 and d > bd:
                bd, who = d, name
                best = (d, lat, ang)
        s["depth_mm"] = max(bd, 0.0) * 1000.0 if best else 0.0
        if s["_held"]:  # key held by the plug: counts as fully in
            best, who = (p["depth"], 0.0, 0.0), s["_held"]
        full = best is not None and best[0] >= p["depth_ok"] and best[1] <= p["lateral_ok"] and best[2] <= p["angle_ok"]
        key_in = who if full else ""
        if key_in and key_in != s["key_in"] and key_in != p["right"]:
            s["wrong_key_tries"] += 1
        s["key_in"] = key_in
        ok = key_in == p["right"] or (s["_held"] == p["right"])
        s["inserted"] = ok
        q = inp["cyl"]
        out = None
        if ok and not s["_free"]:
            s["_free"] = True
            out = dict(limit=(self.lo, self.hi))
        elif not ok and s["_free"]:
            s["_free"] = False
            s["_hold"] = float(q)
            out = dict(limit=self._pin(q))
        deg = math.degrees(q)
        # turned off the locked position (> hold_deg) the key cannot be pulled (the real thing: the turned plug traps the key's
        # bitting under the pins); released once turned back within half of it
        if "hold" in self._bind:
            if not s["_held"] and key_in == p["right"] and deg > p["hold_deg"]:
                s["_held"] = key_in
                out = dict(
                    out or {},
                    hold_set={k: k == key_in for k in self._bind["hold"]},
                    hold={k: k == key_in for k in self._bind["hold"]},
                )
            elif s["_held"] and deg < p["hold_deg"] * 0.5:
                s["_held"] = ""
                # This pass still observed a captive key. Recheck its actual
                # insertion on the next tick even if no pose changes.
                if self._ready is not None:
                    self._ready.invalidate()
                out = dict(out or {}, hold={k: False for k in self._bind["hold"]})
        s["turn_deg"] = deg
        lk = deg < p["locked_deg"]
        if lk != s["locked"]:
            s["locked"] = lk
            s["lock_count" if lk else "unlock_count"] += 1
        if "door" in inp:
            dd = math.degrees(inp["door"])
            s["door_deg"] = dd
            s["door_open"] = dd > p["open_deg"]
        return out


# ====================================================================== automatic stick umbrella
@register
class UmbrellaState(Behavior):
    """State of an automatic stick umbrella: how far open, latched or not, the strap; switches the canopy collision panels on when
    open, and the strap ring's collision when the strap is fastened around the closed umbrella. After rain (commands rain / soak)
    it holds water and every drip_every seconds drips once from its lowest drip point (into the container right below, e.g. an
    umbrella stand's drip tray, otherwise a wet patch on the surface); drying is fast when open, slow when closed."""

    every_s = 0.01
    fields = ("liquid",)
    contract = (
        "Runner slide joint `runner` (0 = closed); one rib's joint `rib`; strap joint `strap` (0 = fastened); canopy collision "
        "panel bodies `panels` (list); strap ring body `strap_body`; drip point frames `drips` (list: ferrule, rib tips)."
    )
    inputs = dict(
        runner=In("joint_pos", "runner"),
        rib=In("joint_pos", "any one rib"),
        strap=In("joint_pos", "strap", required=False),
        drips=In("frame_pose", "drip points (list)", many=True, required=False),
        t=In("time"),
    )
    outputs = dict(
        panels=Out("body_collide", "canopy collision panels (list)", many=True, required=False),
        strap_body=Out("body_collide", "the strap's ring", required=False),
    )
    params = dict(
        travel=(0.2122, "m", "runner full travel"),
        open_frac=(0.97, "", "above this: open"),
        closed_mm=(1.5, "mm", "runner this close to the bottom: closed (latched)"),
        panel_frac=(0.9, "", "canopy panels collide above this opening fraction"),
        strap_deg=(4.0, "deg", "strap angle below this: fastened"),
        rib_closed_deg=(1.5, "deg", "ribs must be closed to within this for the strap to fasten"),
        wet_l=(0.045, "L", "water held by a soaked canopy"),
        drip_tau_closed=(240.0, "s", "drip time constant when closed"),
        drip_tau_open=(90.0, "s", "drip time constant when open"),
        dry_tau_closed=(5400.0, "s", "drying time constant when closed"),
        dry_tau_open=(1200.0, "s", "drying time constant when open"),
        drip_every=(1.0, "s", "drip interval"),
        wet_min_l=(0.002, "L", "less water than this: dry"),
    )
    observables = dict(
        open_frac=Obs("float", "", "opening 0-1 (runner position)"),
        opened=Obs("bool", "", "open"),
        closed=Obs("bool", "", "closed and latched"),
        strap_fastened=Obs("bool", "", "strap fastened (umbrella closed)"),
        wet=Obs("bool", "", "wet"),
        water_l=Obs("float", "L", "water still held by the canopy"),
        dripped_l=Obs("float", "L", "water dripped so far"),
        drip_targets=Obs("dict", "L", "{catching container or surface: litres}"),
        open_count=Obs("int", "", "times opened"),
        close_count=Obs("int", "", "times closed and latched"),
        last_open_time=Obs("float", "s", "time of the last opening, -1 before"),
    )

    watch = ("runner", "rib", "strap", "drips")

    def _active(self):
        return self.s["water_l"] > 0

    def hidden_collision_channels(self, assets):
        """The collision panels have visual=false. The actual canopy and strap are driven by joints."""
        from robocare.physics.asset import description

        bind = self._bind
        pre = bind.get("runner", "").removesuffix("runner")
        if not pre or bind.get("strap") != pre + "strap":
            return
        if assets.get(pre + "shaft") != "stick_umbrella_tartan":
            return
        meta = description("stick_umbrella_tartan")
        for part, joint, length in [("shaft", "runner", 8), ("strap", "strap", 2)]:
            if assets.get(pre + part) != "stick_umbrella_tartan":
                return
            if not any(
                t["body"] == part and t["joint"] == joint and len(t["values"]) == len(t["collections"]) == length
                for t in meta.get("states", ())
            ):
                return
        names = [pre + "panel" + str(i) for i in range(8)]
        if list(bind.get("panels", ())) != names or bind.get("strap_body") != pre + "strap_ring":
            return
        for body in [*names, pre + "strap_ring"]:
            if body in assets or meta["bodies"][body[len(pre) :]]["visual"] is not False:
                return
            signal = "_ring" if body == bind["strap_body"] else "_pan"
            yield "visible:" + body, signal, "collision twin; joint-driven canopy and strap"

    def setup(self, info):
        q = info["runner"]["pos"]
        f = q / self.p["travel"]
        self.npan = len(self._bind.get("panels", ())) if "panels" in self._bind else 0
        self.s.update(
            open_frac=f,
            opened=f >= self.p["open_frac"],
            closed=q * 1000 < self.p["closed_mm"],
            strap_fastened=False,
            wet=False,
            water_l=0.0,
            dripped_l=0.0,
            drip_targets={},
            open_count=0,
            close_count=0,
            last_open_time=-1.0,
            _pan=None,
            _ring=None,
            _tdrip=0.0,
        )
        out = {}
        pan = f >= self.p["panel_frac"]
        if self.npan:
            out["panels"] = [pan] * self.npan
        self.s["_pan"] = pan
        if "strap_body" in self._bind:
            ring = (
                "strap" in info
                and abs(math.degrees(info["strap"]["pos"])) < self.p["strap_deg"]
                and abs(math.degrees(info["rib"]["pos"])) < self.p["rib_closed_deg"]
            )
            out["strap_body"] = bool(ring)
            self.s["_ring"] = bool(ring)
            self.s["strap_fastened"] = bool(ring)
        return out

    def command(self, verb, inp, seconds=None, level=None, **kw):
        s, p = self.s, self.p
        if verb == "rain":  # seconds in the rain: open, soaked in 2 minutes; closed, only the outer layer (a quarter)
            sec = float(seconds or 60.0)
            cap = p["wet_l"] * (1.0 if s["opened"] else 0.25)
            s["water_l"] = max(s["water_l"], min(cap, s["water_l"] + cap * sec / 120.0))
        elif verb == "soak":
            s["water_l"] = p["wet_l"] * float(1.0 if level is None else level)
        elif verb == "dry":
            s["water_l"] = 0.0
        else:
            return super().command(verb, inp, **kw)
        s["wet"] = s["water_l"] > p["wet_min_l"]
        return dict(ok=True, water_l=s["water_l"])

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        out = {}
        q = inp["runner"]
        f = q / p["travel"]
        s["open_frac"] = f
        op = f >= p["open_frac"]
        if op and not s["opened"]:
            s["open_count"] += 1
            s["last_open_time"] = t
        s["opened"] = op
        cl = q * 1000 < p["closed_mm"]
        if cl and not s["closed"]:
            s["close_count"] += 1
        s["closed"] = cl
        pan = f >= p["panel_frac"]
        if pan != s["_pan"] and self.npan:
            s["_pan"] = pan
            out["panels"] = [pan] * self.npan
        if "strap_body" in self._bind:
            sd = abs(math.degrees(inp["strap"])) if "strap" in inp else 99.0
            rd = abs(math.degrees(inp["rib"]))
            ring = s["_ring"]
            if ring and sd >= p["strap_deg"]:
                ring = False
            elif not ring and sd < p["strap_deg"] and rd < p["rib_closed_deg"]:
                ring = True
            if ring != s["_ring"]:
                s["_ring"] = ring
                out["strap_body"] = ring
            s["strap_fastened"] = bool(ring)
        # held water, dripping, drying
        if s["water_l"] > 0:
            tau_d = p["drip_tau_open"] if f > 0.5 else p["drip_tau_closed"]
            tau_e = p["dry_tau_open"] if f > 0.5 else p["dry_tau_closed"]
            s["water_l"] *= math.exp(-dt / tau_e)
            if t - s["_tdrip"] >= p["drip_every"] and "drips" in inp:
                s["_tdrip"] = t
                amt = s["water_l"] * (1.0 - math.exp(-p["drip_every"] / tau_d))
                if amt > 1e-7:
                    pts = [pp for pp, _ in (inp["drips"].values() if isinstance(inp["drips"], dict) else inp["drips"])]
                    low = min(pts, key=lambda v: v[2])
                    # look for the landing point from 12 mm below the drip point (the ferrule's capsule end has a 5 mm radius;
                    # do not hit the umbrella itself)
                    got = self.f["liquid"].stream(np.asarray(low) - np.array([0, 0, 0.012]), amt, 18.0, kind="water")
                    key = got if got else "surface"
                    s["drip_targets"][key] = s["drip_targets"].get(key, 0.0) + amt
                    s["water_l"] -= amt
                    s["dripped_l"] += amt
            if s["water_l"] < p["wet_min_l"] * 0.5:
                s["water_l"] = 0.0
        s["wet"] = s["water_l"] > p["wet_min_l"]
        return out or None


# ====================================================================== snap fastener (the umbrella strap's press stud)
@register
class StrapSnap(Behavior):
    """Snap fastener on a hinged flap: within snap_deg of the closed position a spring pulls it home (torque rising linearly with
    the angle, `torque` at snap_deg); pulled further it lets go and the spring disappears. Closing, the flap is caught once it
    comes within snap_deg. Reports the state and counts."""

    every_s = 0.0
    contract = "A limited hinge joint for the flap; the closed position is the limit nearest qpos0; the hinge's own friction must hold the flap."
    inputs = dict(lid=In("joint_pos", "flap joint"), t=In("time"))
    outputs = dict(spring=Out("joint_spring", "snap spring, bind the same joint"))
    params = dict(
        snap_deg=(4.0, "deg", "range in which the snap acts"),
        torque=(0.04, "N m", "torque to pull the snap open"),
        closed_deg=(1.5, "deg", "below this: closed"),
    )
    observables = dict(
        closed=Obs("bool", "", "closed (snapped)"),
        open_deg=Obs("float", "deg", "opening angle"),
        open_count=Obs("int", "", "times the snap was pulled open"),
        close_count=Obs("int", "", "times closed"),
        last_change_time=Obs("float", "s", "time of the last opening or closing, -1 before"),
    )

    watch = ("lid",)

    def setup(self, info):
        j, p = info["lid"], self.p
        self.rest, self.end = travel(j, "auto", self.name)
        self.sgn = 1.0 if self.end > self.rest else -1.0
        self.zone = math.radians(p["snap_deg"])
        self.k = p["torque"] / self.zone
        need_stable(f"behaviour {self.name} (StrapSnap)", j, self.k, info["dt"])
        a = (j["pos"] - self.rest) * self.sgn
        self.s.update(
            closed=a < math.radians(p["closed_deg"]),
            open_deg=math.degrees(a),
            open_count=0,
            close_count=0,
            last_change_time=-1.0,
            _in=a < self.zone,
        )
        return dict(spring=(self.k if self.s["_in"] else 0.0, self.rest))

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = (inp["lid"] - self.rest) * self.sgn
        s["open_deg"] = math.degrees(a)
        closed = a < math.radians(p["closed_deg"])
        if closed != s["closed"]:
            s["closed"] = closed
            if closed:
                s["close_count"] += 1
                s["last_change_time"] = inp["t"]
        inz = a < self.zone
        if inz != s["_in"]:
            s["_in"] = inz
            if not inz:
                s["open_count"] += 1
                s["last_change_time"] = inp["t"]
            return dict(spring=(self.k if inz else 0.0, self.rest))


# ====================================================================== binding helpers (defaults: the published names)
PHONE_KEYS = ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8", "d9", "star", "d0", "hash", "p1", "p2", "p3", "p4", "spk"]
PHONE = dict(
    cord_n=10,
    socket=(-0.113, -0.03, 0.016),
    contacts={
        "p1": ("daughter", "13905710618"),
        "p2": ("son", "13858123407"),
        "p3": ("community", "88061234"),
        "p4": ("doctor", "88063120"),
    },
    directory={"120": "ambulance", "110": "police"},
)
KEYBOX = dict(code="1962", hx=0.05, t=0.004, d=0.05, front_z0=0.098)
MAILBOX = dict(key_depth=0.0185, hx=0.13, t=0.003, d=0.125, door_z0=0.02, slot_z1=0.322)
UMBRELLA = dict(n=8, travel=0.21258937394610383)


def phone_equality(H="phone_handset_big_button", B="big_button_phone_corded"):
    """The connect constraint from the coiled cord's last link to the socket in the phone body. Place the handset asset and the
    phone with the same pose (handset in its cradle) so that the constraint holds exactly in the initial state."""
    a = PHONE["socket"]
    return (
        f'<connect name="{H}_cord_pin" body1="{H}_cord{PHONE["cord_n"] - 1}" body2="{B}_base" anchor="{a[0]} {a[1]} {a[2]}" '
        f'solimp="0.95 0.99 0.001 0.5 2"/>'
    )


def bindings_phone(P="big_button_phone_corded", name="phone", contacts=None, directory=None):
    """Telephone (<name>). contacts: {photo key: [name, number]} (default: daughter, son, community, doctor on p1-p4)."""
    c = contacts or {k: list(v) for k, v in PHONE["contacts"].items()}
    return [
        dict(
            name=name,
            type="Telephone",
            bind=dict(
                hook=f"{P}_hook",
                keys={k: f"{P}_key_{k}" for k in PHONE_KEYS},
                vol=f"{P}_vol",
                vol_spring=f"{P}_vol",
                led=f"{P}_led",
                spk_led=f"{P}_spk_led",
                lcd=f"{P}_lcd",
            ),
            params=dict(contacts=c, directory=directory or dict(PHONE["directory"])),
        )
    ]


def bindings_keybox(P="key_lockbox_combination", name="keybox", keys=None, code=None):
    """ComboDials (<name>); keys: {key name: body name} (key bunches counted inside the box by a RegionCount <name>_keys)."""
    out = [
        dict(
            name=name,
            type="ComboDials",
            bind=dict(
                wheels=[f"{P}_wheel{i}" for i in range(4)], slider=f"{P}_slider", door=f"{P}_door", cover=f"{P}_cover"
            ),
            params=dict(code=code or KEYBOX["code"]),
        )
    ]
    if keys:
        B = KEYBOX
        out.append(
            dict(
                name=f"{name}_keys",
                type="RegionCount",
                every_s=0.05,
                bind=dict(frames=dict(box=f"{P}_housing"), items=dict(keys)),
                params=dict(
                    regions={
                        "inside": dict(
                            frame="box",
                            box=[
                                [-B["hx"] + B["t"], -B["d"] + 0.004, B["t"]],
                                [B["hx"] - B["t"], -B["t"], B["front_z0"]],
                            ],
                        )
                    }
                ),
            )
        )
    return out


def bindings_mailbox(P="mailbox_wall_lockable", name="mailbox", keys=None, letters=None, right="mailbox"):
    """KeyCylinder (<name>); keys: {key name: key asset prefix} (the right one is named `right`); letters: {letter name: body name}
    (counted inside by a RegionCount <name>_mail). Add mailbox_equality(P, keys) to the scene's equality."""
    keys = {"mailbox": "key_tagged_mailbox"} if keys is None else keys
    bind = dict(cyl=f"{P}_cyl", keyway=f"{P}_keyway", door=f"{P}_door", limit=f"{P}_cyl")
    if keys:
        bind["keys"] = {k: f"{pre}_tip" for k, pre in keys.items()}
        bind["hold"] = {k: f"{P}_hold_{k}" for k in keys}
        bind["hold_set"] = {k: f"{P}_hold_{k}" for k in keys}
    out = [
        dict(
            name=name,
            type="KeyCylinder",
            bind=bind,
            params=dict(right=right, depth=MAILBOX["key_depth"], depth_ok=MAILBOX["key_depth"] - 0.002),
        )
    ]
    if letters:
        B = MAILBOX
        out.append(
            dict(
                name=f"{name}_mail",
                type="RegionCount",
                every_s=0.05,
                bind=dict(frames=dict(box=f"{P}_box"), items=dict(letters)),
                params=dict(
                    regions={
                        "inside": dict(
                            frame="box",
                            box=[
                                [-B["hx"] + B["t"], -B["d"] + B["t"], B["door_z0"] - 0.002],
                                [B["hx"] - B["t"], -B["t"], B["slot_z1"]],
                            ],
                        )
                    }
                ),
            )
        )
    return out


def mailbox_equality(P="mailbox_wall_lockable", keys=None):
    """One weld per key between the key and the plug (inactive at the start; KeyCylinder switches it). keys: {key name: key asset prefix}."""
    keys = {"mailbox": "key_tagged_mailbox"} if keys is None else keys
    return "".join(
        f'<weld name="{P}_hold_{k}" body1="{P}_cyl" body2="{pre}_key" active="false" solimp="0.95 0.99 0.001 0.5 2"/>'
        for k, pre in keys.items()
    )


def bindings_umbrella(P="stick_umbrella_tartan", name="umbrella"):
    """UmbrellaState (<name>) and the strap's StrapSnap (<name>_strap). The scene's fields need liquid."""
    N = UMBRELLA["n"]
    return [
        dict(
            name=name,
            type="UmbrellaState",
            bind=dict(
                runner=f"{P}_runner",
                rib=f"{P}_rib0",
                strap=f"{P}_strap",
                panels=[f"{P}_panel{i}" for i in range(N)],
                strap_body=f"{P}_strap_ring",
                drips=[f"{P}_tip"] + [f"{P}_rib{i}_tip" for i in range(N)],
            ),
            params=dict(travel=UMBRELLA["travel"]),
        ),
        dict(
            name=f"{name}_strap",
            type="StrapSnap",
            bind=dict(lid=f"{P}_strap", spring=f"{P}_strap"),
            params=dict(snap_deg=6.0, torque=0.004, closed_deg=2.0),
        ),
    ]
