"""Living room: tabletop instant water dispenser with tank and drip tray, bamboo book stand
with a large-print book, mahjong set. (The group's meal cart and meal boxes are not included.)

What is real physics and what is computed here:
    WaterDispenser  real: the three keys, the child-lock slider's travel and spring; whether the tank sits in its dock (SeatedLid);
                    the drip tray's full float (a real joint driven by FollowValue, read here).
                    computed: water while a key is held (pump delay, flow), the outlet temperature of the instant heater (power cap;
                    the water standing in heater and pipe comes out first: _HotLine), hot water only within 3 s of pushing the
                    child lock, no-water when the tank is empty, the float stopping the water; the water lands in a cup or the
                    drip tray (liquid field); water on the grille drains into the tray.
    MahjongTable    read-only: where each tile is (which tray tier, which rack, the table), face up or down, stacks built on a rack,
                    whether each tray tier holds one suit, the case's latches and lid.
    ReadingStand    read-only: back angle and notch (which slot the prop's cross bar sits in), the two page clips, the book on the
                    stand, which page is open.

Display texts are English (module table TEXT).
"""

import math
import re

import numpy as np

from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, register, travel

WATER_C = 4186.0
# display texts (a test may switch them to its own strings); `temp` is formatted with the outlet temperature
TEXT = dict(lock="LOCK", no_water="NO WATER", full="FULL", room="ROOM", temp="{:.0f}C", hot="95C", warm="45C")


class _HotLine:
    """Water standing in a hot line (heater to outlet): while water runs it moves towards the heater temperature by the share of
    the standing water flushed out; idle it cools to room temperature with time constant cool_s. State in s['hot_line_c'].
    (The same model as bathroom_water's shower and basin.)"""

    @staticmethod
    def step(s, p, q_hot, dt):
        if q_hot > 0:
            k = 1.0 - math.exp(-q_hot * dt / max(p["dead_l"], 1e-6))
            s["hot_line_c"] += (p["hot_c"] - s["hot_line_c"]) * k
        else:
            s["hot_line_c"] += (p["room_c"] - s["hot_line_c"]) * (1.0 - math.exp(-dt / p["cool_s"]))


# ====================================================================== three-key instant water dispenser
@register
class WaterDispenser(Behavior):
    """Tabletop instant water dispenser: hot, warm and room keys; water while held, stops on release. The hot key needs the
    child-lock slider pushed to its end first and pressed within 3 s (then it runs while held; after release unlock again); pressed
    locked it only beeps (lock_denied + 1, the display shows the lock text). Delays before water (preheat / pump): hot 1.5 s, warm
    0.8 s, room 0.3 s. Outlet temperature: the heater's power caps the rise (2100 W at 0.41 L/min: at most 74 C); dead_l of water
    stands in heater and pipe, and the first of it comes out at the last temperature (room right after hot: the first tens of mL
    are hot; long idle: room temperature) - _HotLine. The water comes from the tank (LiquidContainer) and falls straight down from
    the outlet: into a cup or the drip tray, otherwise onto the table. The drip tray's float (a real joint that FollowValue moves
    with the tray's water) above float_trip stops the water and shows the full text. Tank not seated or empty: no water. Water on
    the drip tray's grille (cup overflowing, missed) drains into the tray."""

    every_s = 0.01
    fields = ("liquid", "heat")
    contract = (
        "Three keys and the child-lock slider: limited slide joints at rest at qpos0; outlet frame `outlet` (z down); the tank is the "
        "LiquidContainer named in parameter tank (listed before this behaviour); optional: the drip tray's LiquidContainer (parameter "
        "tray), the float joint, the tank's and tray's SeatedLid.seated."
    )
    inputs = dict(
        btn_hot=In("joint_pos", "hot key"),
        btn_warm=In("joint_pos", "warm key"),
        btn_room=In("joint_pos", "room key"),
        lock=In("joint_pos", "child-lock slider"),
        outlet=In("frame_pose", "outlet"),
        tank_ok=In("observable", "tank seated (SeatedLid.seated)", required=False),
        float=In("joint_pos", "drip tray full float", required=False),
        t=In("time"),
    )
    outputs = dict(
        stream=Out("visible", "water stream"),
        steam=Out("visible", "steam over hot water"),
        display=Out("text", "display text"),
        lock_led=Out("emission", "child-lock lamp"),
    )
    name_params = ("tank", "tray", "tray_body")
    params = dict(
        tank=(None, "", "the tank's LiquidContainer name"),
        tray=("", "", "the drip tray's LiquidContainer name (water on the grille drains into it)"),
        tray_body=("", "", "the drip tray's body name"),
        hot_c=(95.0, "C", "hot set temperature"),
        warm_c=(45.0, "C", "warm set temperature"),
        power_w=(2100.0, "W", "heater power (caps the outlet temperature)"),
        hot_lps=(0.0068, "L/s", "hot flow (0.41 L/min)"),
        warm_lps=(0.015, "L/s", "warm flow (0.9 L/min)"),
        room_lps=(0.020, "L/s", "room flow (1.2 L/min)"),
        hot_delay=(1.5, "s", "hot key to water (preheat)"),
        warm_delay=(0.8, "s", "warm"),
        room_delay=(0.3, "s", "room (pump start)"),
        lock_window=(3.0, "s", "the hot key works this long after pushing the child lock"),
        lock_frac=(0.75, "", "slider past this fraction of travel: unlocked"),
        press_frac=(0.6, "", "key past this fraction of travel: pressed"),
        release_frac=(0.3, "", "back within this: released"),
        float_trip=(0.8, "", "float past this fraction of travel: tray full"),
        dead_l=(0.010, "L", "water standing in heater and pipe (thick-film heater about 10 mL)"),
        cool_s=(240.0, "s", "cooling time constant of heater and pipe when idle"),
        room_c=(22.0, "C", "room temperature"),
        preheat_s=(0.8, "s", "preheat time constant after pressing hot or warm, before water"),
        min_tank_l=(0.10, "L", "less water in the tank cannot be pumped (no water)"),
        msg_s=(1.5, "s", "lock / no water / full messages stay this long"),
        steam_c=(70.0, "C", "steam above this outlet temperature"),
    )
    observables = dict(
        dispensing=Obs("bool", "", "water running"),
        mode=Obs("str", "", "key held: hot / warm / room / empty"),
        temp_c=Obs("float", "C", "outlet temperature now (0 when not running)"),
        flow_lps=Obs("float", "L/s", "flow now"),
        child_lock_open=Obs("bool", "", "child lock pushed, the hot key works now"),
        lock_pushed=Obs("bool", "", "the child-lock slider is being pushed"),
        lock_denied=Obs("int", "", "hot key pressed without unlocking (no water)"),
        tray_full=Obs("bool", "", "drip tray full (float up)"),
        full_stops=Obs("int", "", "times the water stopped or did not start because the tray was full"),
        tank_ok=Obs("bool", "", "tank seated"),
        tank_l=Obs("float", "L", "water in the tank"),
        no_water=Obs("bool", "", "the display shows no water"),
        dry_count=Obs("int", "", "presses without water"),
        dispensed_l=Obs("float", "L", "water dispensed so far"),
        by_mode=Obs("dict", "L", "{hot/warm/room: dispensed}"),
        hot_l=Obs("float", "L", "hot water dispensed so far"),
        into=Obs("str", "", "container the last water fell into (empty: missed)"),
        missed_l=Obs("float", "L", "water missed onto the table so far"),
        drained_to_tray_l=Obs("float", "L", "water drained from the grille into the tray so far"),
        line_c=Obs("float", "C", "temperature of the water in heater and pipe"),
        presses=Obs("dict", "", "{hot/warm/room: presses}"),
        display_text=Obs("str", "", "display text"),
        last_dose_l=Obs("float", "L", "water of the last press (press to release)"),
        last_dose_c=Obs("float", "C", "mean temperature of the last dose"),
        log=Obs("list", "", "[time s, event, value]"),
    )
    MODES = ("hot", "warm", "room")

    def setup(self, info):
        p = self.p
        if not p["tank"]:
            raise BindingError(
                f"behaviour {self.name} (WaterDispenser): give parameter tank (the tank's LiquidContainer name)"
            )
        self.tr = {m: travel(info["btn_" + m], "auto", self.name) for m in self.MODES}
        self.lk = travel(info["lock"], "auto", self.name)
        self.fl = travel(info["float"], "lo", self.name) if "float" in info else None
        self.s.update(
            dispensing=False,
            mode="",
            temp_c=0.0,
            flow_lps=0.0,
            child_lock_open=False,
            lock_pushed=False,
            lock_denied=0,
            tray_full=False,
            full_stops=0,
            tank_ok=True,
            tank_l=0.0,
            no_water=False,
            dry_count=0,
            dispensed_l=0.0,
            by_mode={m: 0.0 for m in self.MODES},
            hot_l=0.0,
            into="",
            missed_l=0.0,
            drained_to_tray_l=0.0,
            line_c=p["room_c"],
            presses={m: 0 for m in self.MODES},
            display_text="--",
            last_dose_l=0.0,
            last_dose_c=0.0,
            log=[],
            hot_line_c=p["room_c"],
            _down={m: False for m in self.MODES},
            _armed=-1.0,
            _t0=0.0,
            _msg="",
            _msg_until=-1.0,
            _flags=[],
            _dose=[0.0, 0.0],
            _disp="",
            _stream=False,
            _steam=False,
            _led=-1.0,
        )
        return dict(stream=False, steam=False, display="--", lock_led=0.0)

    def _say(self, msg, t):
        self.s["_msg"], self.s["_msg_until"] = msg, t + self.p["msg_s"]

    def _target(self, mode, q, t_in):
        p = self.p
        if mode == "room":
            return t_in
        want = p["hot_c"] if mode == "hot" else p["warm_c"]
        return min(want, t_in + p["power_w"] / (WATER_C * max(q, 1e-6)))

    def step(self, inp, dt):
        s, p = self.s, self.p
        lq = self.f["liquid"]
        t = float(inp["t"])
        out = {}
        # ---- child lock
        lf = _frac(inp["lock"], *self.lk) if self.lk[1] > self.lk[0] else _frac(inp["lock"], self.lk[1], self.lk[0])
        s["lock_pushed"] = lf > p["lock_frac"]
        if s["lock_pushed"]:
            if s["_armed"] < t:
                s["log"].append([round(t, 3), "unlock", 0])
            s["_armed"] = t + p["lock_window"]
        s["child_lock_open"] = t <= s["_armed"]
        # ---- tank, drip tray
        s["tank_ok"] = bool(inp["tank_ok"]) if "tank_ok" in inp else True
        s["tank_l"] = lq.volume(p["tank"])
        if self.fl is not None:
            ff = (
                _frac(inp["float"], self.fl[0], self.fl[1])
                if self.fl[1] > self.fl[0]
                else _frac(inp["float"], self.fl[1], self.fl[0])
            )
            s["tray_full"] = ff > p["float_trip"]
        # ---- keys
        for m in self.MODES:
            lo, hi = self.tr[m]
            f = _frac(inp["btn_" + m], lo, hi) if hi > lo else _frac(inp["btn_" + m], hi, lo)
            if not s["_down"][m] and f > p["press_frac"]:
                s["_down"][m] = True
                s["presses"][m] += 1
                if not s["mode"]:
                    if m == "hot" and not s["child_lock_open"]:
                        s["lock_denied"] += 1
                        s["log"].append([round(t, 3), "lock_denied", 0])
                        self._say(TEXT["lock"], t)
                    else:
                        s["mode"], s["_t0"], s["_flags"], s["_dose"] = m, t, [], [0.0, 0.0]
                        s["log"].append([round(t, 3), "press", m])
                        if m == "hot":
                            s["_armed"] = -1.0  # one unlock serves one press
            elif s["_down"][m] and f < p["release_frac"]:
                s["_down"][m] = False
                if s["mode"] == m:
                    if s["_dose"][0] > 0:
                        s["last_dose_l"], s["last_dose_c"] = s["_dose"][0], s["_dose"][1] / s["_dose"][0]
                    s["log"].append([round(t, 3), "release", round(s["_dose"][0], 4)])
                    s["mode"] = ""
        # ---- water
        mode, q = s["mode"], 0.0
        if mode:
            ok = True
            if not s["tank_ok"] or s["tank_l"] < p["min_tank_l"]:
                ok = False
                if "dry" not in s["_flags"]:
                    s["_flags"].append("dry")
                    s["dry_count"] += 1
                    s["log"].append([round(t, 3), "no_water", round(s["tank_l"], 3)])
                self._say(TEXT["no_water"], t)
            if s["tray_full"]:
                ok = False
                if "full" not in s["_flags"]:
                    s["_flags"].append("full")
                    s["full_stops"] += 1
                    s["log"].append([round(t, 3), "tray_full", 0])
                self._say(TEXT["full"], t)
            if ok and t - s["_t0"] >= p[mode + "_delay"]:
                q = p[mode + "_lps"]
        t_in = lq.temp(p["tank"]) if s["tank_l"] > 0 else p["room_c"]
        if (
            mode in ("hot", "warm") and q == 0 and "dry" not in s["_flags"] and "full" not in s["_flags"]
        ):  # preheat: the heater brings its standing water near the set point
            tgt = self._target(mode, p[mode + "_lps"], t_in)
            s["hot_line_c"] += (tgt - s["hot_line_c"]) * (1.0 - math.exp(-dt / p["preheat_s"]))
            s["line_c"] = s["hot_line_c"]
        elif q > 0:
            tgt = self._target(mode, q, t_in)
            _HotLine.step(s, dict(hot_c=tgt, dead_l=p["dead_l"], room_c=p["room_c"], cool_s=p["cool_s"]), q, dt)
            temp = s["hot_line_c"]
            liters = lq.remove(p["tank"], q * dt)
            if liters > 0:
                pos = np.asarray(inp["outlet"][0], float)
                into, accepted = lq.transfer(pos, liters, temp, source=p["tank"])
                s["into"] = into or ""
                s["tank_l"] = lq.volume(p["tank"])
                s["missed_l"] += liters - accepted
                s["dispensed_l"] += liters
                s["by_mode"][mode] += liters
                if mode == "hot":
                    s["hot_l"] += liters
                s["_dose"][0] += liters
                s["_dose"][1] += liters * temp
            s.update(dispensing=liters > 0, temp_c=temp, flow_lps=q)
        else:
            _HotLine.step(
                s, dict(hot_c=p["room_c"], dead_l=p["dead_l"], room_c=p["room_c"], cool_s=p["cool_s"]), 0.0, dt
            )
        if q <= 0:
            s.update(dispensing=False, temp_c=0.0, flow_lps=0.0)
        s["line_c"] = s["hot_line_c"]
        # ---- water on the grille drains into the tray
        if p["tray"] and p["tray_body"]:
            got_all = 0.0
            for qd in list(lq.s["patches"]):
                if qd["surface"] == p["tray_body"]:
                    got_all += lq.collect_patch(p["tray"], qd, p["room_c"])
            if got_all > 0:
                lq.prune_patches()
                s["drained_to_tray_l"] += got_all
        # ---- display
        if t < s["_msg_until"]:
            txt = s["_msg"]
        elif s["dispensing"]:
            txt = TEXT["room"] if mode == "room" else TEXT["temp"].format(s["temp_c"])
        elif mode:
            txt = {"hot": TEXT["hot"], "warm": TEXT["warm"], "room": TEXT["room"]}[mode]
        elif s["tray_full"]:
            txt = TEXT["full"]
        elif s["tank_l"] < p["min_tank_l"] or not s["tank_ok"]:
            txt = TEXT["no_water"]
        else:
            txt = "--"
        s["no_water"] = txt == TEXT["no_water"]
        s["display_text"] = txt
        if txt != s["_disp"]:
            s["_disp"] = out["display"] = txt
        if s["dispensing"] != s["_stream"]:
            s["_stream"] = out["stream"] = s["dispensing"]
        st = s["dispensing"] and s["temp_c"] > p["steam_c"]
        if st != s["_steam"]:
            s["_steam"] = out["steam"] = st
        led = 1.0 if s["child_lock_open"] else 0.0
        if led != s["_led"]:
            s["_led"] = out["lock_led"] = led
        return out or None


# ====================================================================== mahjong
SUITS = ("characters", "bamboo", "dots")
HONORS = ("east", "south", "west", "north", "red_dragon", "green_dragon", "white_dragon")


def tile_kind(name):
    """'mj_characters3_2_tile' -> ('characters', 3); 'mj_red_dragon_1_tile' -> ('honors', 5)."""
    for su in SUITS:
        m = re.search(rf"{su}(\d)", name)
        if m:
            return su, int(m.group(1))
    for i, h in enumerate(HONORS):
        if h in name:
            return "honors", i + 1
    raise BindingError(
        f"cannot tell which tile {name!r} is (the name must contain characters1 ... dots9 or east/south/west/north/red_dragon/green_dragon/white_dragon)"
    )


@register
class MahjongTable(Behavior):
    """Mahjong readings (read-only): each tile placed by position in a tray tier, on a rack, on the table or on the floor; face up /
    face down / on edge; stacks on a rack (two tiles on top of each other, both face down, count one stack); which suit each tray
    tier holds (one suit: sorted; several: mixed); the case's two latches fastened, the lid closed. A tile's identity comes from
    its name (each tile kind is one asset)."""

    every_s = 0.05
    contract = "One free body per tile (origin at the tile's bottom centre, +z the face); trays' frame `inside` (inner floor centre); racks' frame `bed` (centre line of the rack's top)."
    inputs = dict(
        tiles=In("body_pose", "{tile name: body}", many=True),
        trays=In("frame_pose", "{tray: inside frame}", required=False, many=True),
        racks=In("frame_pose", "{rack: bed frame}", required=False, many=True),
        latches=In("joint_pos", "{latch: lever joint}", required=False, many=True),
        lid=In("joint_pos", "case lid", required=False),
        t=In("time"),
    )
    params = dict(
        tray_box=([[-0.116, -0.072, -0.004], [0.116, 0.072, 0.024]], "m", "tray cavity (inside frame)"),
        rack_box=([[-0.225, -0.025, -0.004], [0.225, 0.022, 0.045]], "m", "region on a rack (bed frame)"),
        tile_t=(0.018, "m", "tile thickness"),
        floor_z=(0.05, "m", "below this: on the floor"),
        latch_deg=(5.0, "deg", "lever below this: fastened"),
        lid_deg=(3.0, "deg", "lid below this: closed"),
    )
    observables = dict(
        where=Obs("dict", "", "{tile: tray / rack / table / floor}"),
        tiles_in_tray=Obs("dict", "", "{tray: {characters/bamboo/dots/honors: tiles}}"),
        tray_suit=Obs("dict", "", "{tray: its suit ('' empty, mixed)}"),
        sorted_ok=Obs("bool", "", "every tray tier one suit, four suits on four tiers"),
        tiles_on_rack=Obs("dict", "", "{rack: tiles}"),
        stacks_on_rack=Obs("dict", "", "{rack: stacks of two, both face down}"),
        face_up=Obs("int", "", "face up"),
        face_down=Obs("int", "", "face down"),
        on_edge=Obs("int", "", "on edge or side"),
        on_table=Obs("int", "", "on the table (not in a tray or on a rack)"),
        on_floor=Obs("list", "", "tiles on the floor"),
        in_trays=Obs("int", "", "in trays"),
        latched=Obs("bool", "", "both latches fastened"),
        lid_closed=Obs("bool", "", "case lid closed"),
        total=Obs("int", "", "number of tiles"),
    )

    def setup(self, info):
        self.names = list(self._bind.get("tiles", {}))
        self.kind = {n: tile_kind(n) for n in self.names}
        self.s.update(
            where={},
            tiles_in_tray={},
            tray_suit={},
            sorted_ok=False,
            tiles_on_rack={},
            stacks_on_rack={},
            face_up=0,
            face_down=0,
            on_edge=0,
            on_table=0,
            on_floor=[],
            in_trays=0,
            latched=False,
            lid_closed=False,
            total=len(self.names),
        )

    @staticmethod
    def _inbox(v, box):
        return all(box[0][i] < v[i] < box[1][i] for i in range(3))

    def step(self, inp, dt):
        s, p = self.s, self.p
        tiles = inp["tiles"]
        trays, racks = inp.get("trays") or {}, inp.get("racks") or {}
        where, up, down, edge = {}, 0, 0, 0
        tray_cnt = {k: {"characters": 0, "bamboo": 0, "dots": 0, "honors": 0} for k in trays}
        rack_tiles = {k: [] for k in racks}
        floor = []
        for n in self.names:
            pos, R = tiles[n]
            pos, R = np.asarray(pos), np.asarray(R)
            zz = R[2, 2]
            if zz > 0.8:
                up += 1
            elif zz < -0.8:
                down += 1
            else:
                edge += 1
            c = pos + R @ np.array([0, 0, p["tile_t"] / 2])  # tile centre
            w = "table"
            for k, (fp, fR) in trays.items():
                if self._inbox(np.asarray(fR).T @ (c - np.asarray(fp)), p["tray_box"]):
                    w = k
                    tray_cnt[k][self.kind[n][0]] += 1
                    break
            else:
                for k, (fp, fR) in racks.items():
                    v = np.asarray(fR).T @ (c - np.asarray(fp))
                    if self._inbox(v, p["rack_box"]):
                        w = k
                        rack_tiles[k].append((v, zz))
                        break
            if w == "table" and c[2] < p["floor_z"]:
                w = "floor"
                floor.append(n)
            where[n] = w
        suit = {}
        for k, cnt in tray_cnt.items():
            nz = [x for x, v in cnt.items() if v > 0]
            suit[k] = "" if not nz else nz[0] if len(nz) == 1 else "mixed"
        filled = [v for v in suit.values() if v]
        s["sorted_ok"] = bool(trays) and "mixed" not in filled and len(set(filled)) == len(filled) == 4
        stacks = {}
        for k, lst in rack_tiles.items():
            lows = [v for v, zz in lst if v[2] < p["tile_t"] and zz < -0.8]
            highs = [v for v, zz in lst if v[2] >= p["tile_t"] and zz < -0.8]
            n_st = 0
            used = set()
            for a in lows:
                for j, b in enumerate(highs):
                    if j not in used and abs(a[0] - b[0]) < 0.009 and abs(a[1] - b[1]) < 0.009:
                        used.add(j)
                        n_st += 1
                        break
            stacks[k] = n_st
        lat = inp.get("latches") or {}
        s.update(
            where=where,
            tiles_in_tray=tray_cnt,
            tray_suit=suit,
            tiles_on_rack={k: len(v) for k, v in rack_tiles.items()},
            stacks_on_rack=stacks,
            face_up=up,
            face_down=down,
            on_edge=edge,
            on_table=sum(1 for w in where.values() if w == "table"),
            on_floor=sorted(floor),
            in_trays=sum(sum(c.values()) for c in tray_cnt.values()),
            latched=bool(lat) and all(abs(math.degrees(q)) < p["latch_deg"] for q in lat.values()),
            lid_closed=("lid" in inp) and abs(math.degrees(inp["lid"])) < p["lid_deg"],
        )


# ====================================================================== book stand
@register
class ReadingStand(Behavior):
    """Book stand readings (read-only): the back's angle, which slot the prop's cross bar sits in (notch; -1 when not in a slot),
    the two page clips, the book on the stand (foot on the ledge, back against the board), the open page (front cover and each
    bundle of leaves are real hinges; counts the bundles turned to the left). Contact holds the angle; no force is applied."""

    every_s = 0.05
    contract = (
        "The book stand asset: joints back, prop, clip_l, clip_r; frames prop_tip, ledge, board; the base's slot positions in the "
        "meta's reading_stand.slots. The large-print book (optional)."
    )
    inputs = dict(
        back=In("joint_pos", "back board"),
        prop_tip=In("frame_pose", "the prop's cross bar"),
        base=In("body_pose", "base body"),
        clips=In("joint_pos", "{clip: joint}", many=True),
        ledge=In("frame_pose", "ledge"),
        book_tail=In("frame_pose", "middle of the book's foot", required=False),
        book_spine=In("frame_pose", "middle of the spine", required=False),
        leaves=In("joint_pos", "{bundle: joint} (bundle 1 at the front)", required=False, many=True),
        front=In("joint_pos", "front cover", required=False),
        t=In("time"),
    )
    params = dict(
        slots=([], "m", "y of the six slots in base coordinates"),
        angles=([], "deg", "back angle for each slot"),
        slot_z=(0.0165, "m", "centre height of the cross bar in a slot (base coordinates)"),
        slot_tol=(0.004, "m", "cross bar this close to a slot: seated"),
        clip_deg=(30.0, "deg", "clip below this: holding the pages"),
        pages_per_leaf=(50, "pages", "pages per bundle"),
        dog_leaf=(3, "bundles", "the dog-eared page shows after this many bundles"),
        seat_tol=(0.035, "m", "book foot this close to the ledge: on the stand"),
    )
    observables = dict(
        angle_deg=Obs("float", "deg", "angle between back and base"),
        angle_idx=Obs("int", "", "notch 0-5 (30 ... 75 deg), -1 when the prop is not in a slot"),
        prop_seated=Obs("bool", "", "prop in a slot"),
        clips_closed=Obs("bool", "", "both clips holding"),
        clips_deg=Obs("dict", "deg", "{clip: angle}"),
        book_seated=Obs("bool", "", "book on the stand (foot on the ledge, back against the board)"),
        front_open=Obs("bool", "", "front cover open"),
        leaves_turned=Obs("int", "bundles", "bundles turned to the left"),
        page=Obs("int", "", "right-hand page number (0 when closed)"),
        dog_ear_open=Obs("bool", "", "open at the dog-eared page"),
        stable_s=Obs("float", "s", "time at the current notch"),
    )

    def setup(self, info):
        if not self.p["slots"]:
            raise BindingError(
                f"behaviour {self.name} (ReadingStand): give parameter slots (reading_stand.slots in the book stand's description)"
            )
        self.s.update(
            angle_deg=0.0,
            angle_idx=-1,
            prop_seated=False,
            clips_closed=False,
            clips_deg={},
            book_seated=False,
            front_open=False,
            leaves_turned=0,
            page=0,
            dog_ear_open=False,
            stable_s=0.0,
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["angle_deg"] = math.degrees(inp["back"])
        bp, bR = inp["base"]
        v = np.asarray(bR).T @ (np.asarray(inp["prop_tip"][0]) - np.asarray(bp))
        idx = -1
        for i, y in enumerate(p["slots"]):
            if abs(v[1] - y) < p["slot_tol"] and abs(v[2] - p["slot_z"]) < p["slot_tol"]:
                idx = i
        s["stable_s"] = s["stable_s"] + dt if idx == s["angle_idx"] else 0.0
        s["angle_idx"], s["prop_seated"] = idx, idx >= 0
        cd = {k: round(math.degrees(q), 1) for k, q in inp["clips"].items()}
        s["clips_deg"] = cd
        s["clips_closed"] = all(abs(a) < p["clip_deg"] for a in cd.values())
        if "book_tail" in inp and "book_spine" in inp:
            lp, lR = inp["ledge"]
            tp, tR = inp["book_tail"]
            d = float(np.linalg.norm(np.asarray(tp) - np.asarray(lp)))
            n_board = np.asarray(lR)[:, 2]
            sp, sR = inp["book_spine"]
            book_n = np.asarray(sR)[:, 1]  # spine frame: y is the book's thickness direction (up when closed)
            s["book_seated"] = d < p["seat_tol"] and abs(float(book_n @ n_board)) > 0.85
        lv = inp.get("leaves") or {}
        k = sum(1 for q in lv.values() if math.degrees(q) > 90.0)
        fo = "front" in inp and math.degrees(inp["front"]) > 90.0
        s["front_open"], s["leaves_turned"] = fo, k
        s["page"] = (k * p["pages_per_leaf"] + 1) if fo else 0
        s["dog_ear_open"] = fo and k == p["dog_leaf"]


# ====================================================================== binding helpers (defaults: the published names)
# spec numbers copied from the assets' specs (no imports from the asset builders)
DISPENSER = dict(tk_cap=3.0, tk_r=0.0891, tk_hh=0.215, tr_cap=0.3, tr_r=0.0637, tr_hh=0.024)
STAND_GEOM = (
    (0.09845311859419763, 30.0),
    (0.08324551253298668, 39.0),
    (0.0651447573075761, 48.0),
    (0.04495937675245308, 57.0),
    (0.02370780895603289, 66.0),
    (0.0025968442486018345, 75.0),
)  # (slot y in the base, back angle)
STAND = dict(bt=0.012, sr=0.004)
BOOK = dict(n=6, pages=50, dog=3)


def bindings_dispenser(
    P="water_dispenser_tabletop",
    T="water_tank_dispenser",
    R="drip_tray_dispenser",
    name="dispenser",
    tank_l=2.5,
    tank_c=22.0,
    tray_l=0.0,
    **params,
):
    """Dispenser (body, tank, drip tray). Observables: <name>.dispensing / mode / temp_c / child_lock_open / lock_denied / tray_full /
    tank_l / hot_l / into ..., <name>_tank.volume_l, <name>_tray.volume_l, <name>_tank_seat.seated. The scene's fields need liquid and heat."""
    C = DISPENSER
    return [
        dict(
            name=f"{name}_tank_seat",
            type="SeatedLid",
            bind=dict(lid=f"{T}_seat", seat=f"{P}_tank_dock"),
            params=dict(tol=0.008, tol_deg=8.0, off=0.02),
        ),
        dict(
            name=f"{name}_tank",
            type="LiquidContainer",
            bind=dict(opening=f"{T}_opening", lid=f"{T}_lid"),
            params=dict(
                capacity_l=C["tk_cap"],
                radius=C["tk_r"],
                height=C["tk_hh"],
                volume_l=tank_l,
                temp_c=tank_c,
                c_dry=600.0,
                loss_w_per_k=0.8,
                closed_loss_w_per_k=0.6,
                q_max=0.20,
            ),
        ),
        dict(
            name=f"{name}_tray",
            type="LiquidContainer",
            bind=dict(opening=f"{R}_opening"),
            params=dict(
                capacity_l=C["tr_cap"],
                radius=C["tr_r"],
                height=C["tr_hh"],
                volume_l=tray_l,
                c_dry=300.0,
                loss_w_per_k=0.6,
                q_max=0.15,
            ),
        ),
        dict(
            name=f"{name}_float",
            type="FollowValue",
            bind=dict(value=f"{name}_tray.volume_l", joint=f"{R}_float", spring=f"{R}_float"),
            params=dict(lo=0.0, hi=C["tr_cap"], stiffness=200.0),
        ),
        dict(
            name=name,
            type="WaterDispenser",
            bind=dict(
                btn_hot=f"{P}_btn_hot",
                btn_warm=f"{P}_btn_warm",
                btn_room=f"{P}_btn_room",
                lock=f"{P}_lock",
                outlet=f"{P}_outlet",
                tank_ok=f"{name}_tank_seat.seated",
                float=f"{R}_float",
                stream=f"{P}_stream",
                steam=f"{P}_steam",
                display=f"{P}_display",
                lock_led=f"{P}_lock_led",
            ),
            params=dict(dict(tank=f"{name}_tank", tray=f"{name}_tray", tray_body=f"{R}_tray"), **params),
        ),
    ]


def bindings_mahjong(tiles, trays=None, racks=None, case="mahjong_case_leather", name="mahjong"):
    """tiles: {tile name: body} (tile names contain characters3 / bamboo7 / red_dragon ...); trays: {tray: tray prefix}; racks: {rack: rack prefix}."""
    b = dict(tiles=dict(tiles))
    if trays:
        b["trays"] = {k: f"{v}_inside" for k, v in trays.items()}
    if racks:
        b["racks"] = {k: f"{v}_bed" for k, v in racks.items()}
    if case:
        b["latches"] = {s_: f"{case}_latch_{s_}_lever" for s_ in "lr"}
        b["lid"] = f"{case}_lid"
    return [dict(name=name, type="MahjongTable", bind=b, params={})]


def bindings_reading_stand(P="book_stand_bamboo", book="book_large_print_poems", name="stand", meta=None):
    """ReadingStand (<name>); book=None: the stand alone."""
    b = dict(
        back=f"{P}_back",
        prop_tip=f"{P}_prop_tip",
        base=f"{P}_base",
        clips={"l": f"{P}_clip_l", "r": f"{P}_clip_r"},
        ledge=f"{P}_ledge",
    )
    par = dict(
        slots=[g[0] for g in STAND_GEOM], angles=[g[1] for g in STAND_GEOM], slot_z=STAND["bt"] + STAND["sr"] + 0.0005
    )
    if book:
        b.update(
            book_tail=f"{book}_tail",
            book_spine=f"{book}_spine_mid",
            front=f"{book}_front",
            leaves={f"leaf{i}": f"{book}_leaf{i}" for i in range(1, BOOK["n"] + 1)},
        )
        par.update(pages_per_leaf=BOOK["pages"], dog_leaf=BOOK["dog"])
    return [dict(name=name, type="ReadingStand", bind=b, params=par)]
