"""Bathroom water: linear floor drain, toilet with dual flush and soft-close seat, pedal sorting bin.

What is real physics and what is computed:
    ToiletFlush  real: both buttons' travel and springs, the cistern lid seated or not (SeatedLid), the angle valve. Computed: the flush
                 (cistern -> bowl -> sewer), the trap seal, the refill, how dirty the bowl water is, overflow when blocked.
    FloorDrain   computed: wet patches in the shower area run to the drain (falls), leaving a film; a blocked drain (command block, or a
                 hair clump lying on the grate: the clump is a real body) drains at most clog_lps and the water spills out of the area.
    SoftClose    computed: a rotary damper that damps only the closing direction (soft-close seat, cover, bin lids). The damping is the
                 joint's own MuJoCo damping (real); the behaviour switches its value.
    (The sorting bin's pedal -> lever -> push rod -> lid is real bodies and contact; there is no push-rod behaviour.)

Ported from an earlier implementation, logic unchanged; text in English. The binding helpers carry the
spec numbers of the original object builder (P_SPEC).
"""

import math

import numpy as np

from robocare.behaviors import devices  # noqa: F401  RegionCount; FollowValue; TwistLock; SeatedLid
from robocare.behaviors.core import Behavior, BindingError, In, Obs, Out, _frac, register, travel

# spec numbers the binding helpers need (as the assets were built)
P_SPEC = dict(
    drain=dict(ZX=0.7, ZY=-1.4, GX=0.35, GY0=-0.115, GY1=-0.045),
    basin=dict(
        Z0=0.672,
        Z1=0.788,
        A0=0.105,
        B0=0.075,
        A1=0.205,
        B1=0.145,
        R_EQ=0.16,
        Z_OVF=0.758,
        rim_l=6.4260007230808736,
        overflow_l=3.9613897854187536,
        levels=(0.01, 0.025, 0.045, 0.065, 0.086, 0.116),
    ),
    toilet=dict(T_AREA=0.048416, TZ1=0.78, T_FLOOR=0.45, SEAL_L=1.6, TANK_L=6.0, RESID_L=0.8),
    sortbin=dict(BX=0.096, BY=0.112, BH=0.36),
)


def _level(V, fn):
    """fn = [floor height, rim height, a0, b0, a1, b1]: water depth (m) for V (L) in an elliptic frustum, by bisection."""
    if not fn or V <= 0:
        return 0.0
    z0, z1, a0, b0, a1, b1 = fn
    H = z1 - z0

    def vol(h):
        f = h / H
        A0, A = math.pi * a0 * b0, math.pi * (a0 + (a1 - a0) * f) * (b0 + (b1 - b0) * f)
        return h / 3 * (A0 + A + math.sqrt(A0 * A)) * 1000

    lo, hi = 0.0, H
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if vol(mid) < V else (lo, mid)
    return (lo + hi) / 2


# ====================================================================== toilet
@register
class ToiletFlush(Behavior):
    """Toilet flush: pressing a button (the cistern lid must be seated so the button reaches the flush valve) lets the cistern's water
    into the bowl by the chosen amount; during the flush the siphon draws the bowl water away; afterwards the fill valve refills the
    cistern and a share of the refill goes through the refill tube to the bowl to restore the trap seal. Bowl water above the seal
    volume overflows the trap to the sewer (that is how what was put in gets replaced), so one flush does not always clear it (the
    replaced share assumes full mixing). Blocked (command clog), the trap only seeps; a flush raises the bowl and it spills over the rim."""

    every_s = 0.01
    fields = ("liquid",)
    contract = "Two buttons (limited slide joints, resting at qpos0); cistern and bowl are two LiquidContainers (params tank, bowl, listed before this behaviour); optional cistern lid seated, angle valve joint (hinge, 0 = open)."
    inputs = dict(
        btn_full=In("joint_pos", "full-flush button"),
        btn_half=In("joint_pos", "half-flush button"),
        lid=In("observable", "cistern lid seated (SeatedLid.seated)", required=False),
        valve=In("joint_pos", "fill angle valve", required=False),
        t=In("time"),
    )
    outputs = dict(
        flush=Out("visible", "churning water in the bowl during a flush"),
        bowl_c0=Out("visible", "bowl water: clear"),
        bowl_c1=Out("visible", "bowl water: yellowish"),
        bowl_c2=Out("visible", "bowl water: murky"),
    )
    name_params = ("tank", "bowl")
    params = dict(
        tank=(None, "", "the cistern's LiquidContainer name"),
        bowl=(None, "", "the bowl's LiquidContainer name"),
        full_l=(4.5, "L", "full flush"),
        half_l=(3.0, "L", "half flush"),
        flush_lps=(1.6, "L/s", "flush valve flow"),
        tank_full_l=(6.0, "L", "cistern full level"),
        resid_l=(0.8, "L", "water below the flush valve that never leaves"),
        seal_l=(1.6, "L", "trap seal (the bowl's standing water)"),
        siphon_lps=(2.5, "L/s", "siphon capacity to the sewer during a flush"),
        siphon_floor=(0.25, "", "the siphon draws the bowl down to this share of the seal"),
        trap_lps=(1.0, "L/s", "trap overflow capacity at other times"),
        clog_lps=(0.004, "L/s", "the same when blocked"),
        refill_lps=(0.12, "L/s", "fill valve flow"),
        cold_c=(15.0, "C", "supply temperature"),
        press_frac=(0.7, "", "button past this fraction of its travel is pressed"),
        release_frac=(0.3, "", "back within this is released"),
        clean_frac=(0.03, "", "other matter (urine, dirty water) below this share is clean"),
    )
    observables = dict(
        tank_l=Obs("float", "L", "water in the cistern"),
        bowl_l=Obs("float", "L", "water in the bowl"),
        flushing=Obs("bool", "", "flushing"),
        flush_count=Obs("int", "", "flushes (with water)"),
        full_count=Obs("int", "", "full flushes"),
        half_count=Obs("int", "", "half flushes"),
        dry_count=Obs("int", "", "presses with no flush (cistern empty, lid not seated)"),
        last_flush_l=Obs("float", "L", "water of the last flush"),
        flushed_l=Obs("float", "L", "flush water so far"),
        refilling=Obs("bool", "", "refilling"),
        supply_open=Obs("bool", "", "angle valve open"),
        lid_ok=Obs("bool", "", "cistern lid seated (the buttons reach the flush valve)"),
        bowl_kind=Obs("str", "", "main content of the bowl water"),
        bowl_dirty_frac=Obs("float", "", "share of the bowl water that is not clean water"),
        bowl_clean=Obs("bool", "", "bowl water clean"),
        seal_ok=Obs("bool", "", "trap seal full (no smell)"),
        sewer_l=Obs("float", "L", "to the sewer so far"),
        sewer_mix=Obs("dict", "L", "what went to the sewer (L by kind)"),
        overflowed_l=Obs("float", "L", "spilt over the bowl so far"),
        clogged=Obs("bool", "", "blocked"),
        log=Obs("list", "", "[time s, event, value]"),
    )

    def setup(self, info):
        p = self.p
        if not p["tank"] or not p["bowl"]:
            raise BindingError(
                f"behaviour {self.name} (ToiletFlush): params tank and bowl (the two LiquidContainer names) are required"
            )
        lq = self.f["liquid"]
        for k in ("tank", "bowl"):
            if p[k] not in lq.s["c"]:
                raise BindingError(
                    f"behaviour {self.name} (ToiletFlush): parameter {k}={p[k]!r} is not a container of the liquid field; "
                    f"its LiquidContainer must come before this behaviour. Present: {sorted(lq.s['c'])}"
                )
        self.bf = travel(info["btn_full"], "auto", self.name)
        self.bh = travel(info["btn_half"], "auto", self.name)
        self.v = travel(info["valve"], "auto", self.name) if "valve" in info else None
        self.s.update(
            tank_l=0.0,
            bowl_l=0.0,
            flushing=False,
            flush_count=0,
            full_count=0,
            half_count=0,
            dry_count=0,
            last_flush_l=0.0,
            flushed_l=0.0,
            refilling=False,
            supply_open=True,
            lid_ok=True,
            bowl_kind="water",
            bowl_dirty_frac=0.0,
            bowl_clean=True,
            seal_ok=True,
            sewer_l=0.0,
            sewer_mix={},
            overflowed_l=0.0,
            clogged=False,
            log=[],
            _down_f=False,
            _down_h=False,
            _left=0.0,
            _shade=-1,
        )

    def command(self, verb, inp, on=True, **kw):
        if verb != "clog":
            return super().command(verb, inp)
        self.s["clogged"] = bool(on)
        self.s["log"].append([round(float(inp.get("t", 0.0)), 3), "clog" if on else "unclog", 0])
        return dict(ok=True, clogged=self.s["clogged"])

    def _to_sewer(self, lq, b, liters):
        mix, _ = lq.contents(b)
        V = lq.volume(b)
        got = lq.remove(b, liters)
        if got > 0 and V > 0:
            for k, v in mix.items():
                self.s["sewer_mix"][k] = self.s["sewer_mix"].get(k, 0.0) + got * v / V
        self.s["sewer_l"] += got
        return got

    def _bowl_add(self, lq, liters, temp, mix):
        b = self.p["bowl"]
        over = lq.add(b, liters, temp, mix=mix)
        if over > 1e-9:
            self.s["overflowed_l"] += over
            c = lq.s["c"][b]
            lq.spill([c["pos"][0], c["pos"][1] - 0.15, c["pos"][2]], over, source=b, mix=mix)

    def step(self, inp, dt):
        s, p = self.s, self.p
        lq = self.f["liquid"]
        tk, b, t = p["tank"], p["bowl"], inp["t"]
        s["lid_ok"] = bool(inp["lid"]) if "lid" in inp else True
        s["supply_open"] = (1.0 - _frac(inp["valve"], *self.v)) > 0.5 if self.v else True
        press = []
        for key, tr, kind in (("_down_f", self.bf, "full"), ("_down_h", self.bh, "half")):
            f = _frac(inp["btn_" + kind], *tr)
            if not s[key] and f > p["press_frac"]:
                s[key] = True
                press.append(kind)
            elif s[key] and f < p["release_frac"]:
                s[key] = False
        for kind in press:
            if s["flushing"]:
                continue
            avail = lq.volume(tk) - p["resid_l"]
            if not s["lid_ok"] or avail < 0.05:
                s["dry_count"] += 1
                s["log"].append([round(t, 3), f"dry_{kind}", "lid" if not s["lid_ok"] else "empty"])
                continue
            dose = min(p["full_l"] if kind == "full" else p["half_l"], avail)
            s["flushing"], s["_left"] = True, dose
            s["flush_count"] += 1
            s[kind + "_count"] += 1
            s["last_flush_l"] = dose
            s["log"].append([round(t, 3), kind, round(dose, 3)])
        if s["flushing"]:
            x = min(p["flush_lps"] * dt, s["_left"])
            mix, _ = lq.contents(tk)
            temp = lq.temp(tk)
            got = lq.remove(tk, x)
            s["_left"] -= x
            s["flushed_l"] += got
            if got > 0:
                self._bowl_add(lq, got, temp, mix or {"water": 1.0})
            if s["_left"] <= 1e-9:
                s["flushing"] = False
        # ---- trap: water above the seal goes to the sewer (the siphon draws the level down during a flush)
        V = lq.volume(b)
        floor = p["seal_l"] * (p["siphon_floor"] if s["flushing"] else 1.0)
        cap = p["clog_lps"] if s["clogged"] else (p["siphon_lps"] if s["flushing"] else p["trap_lps"])
        if V > floor:
            self._to_sewer(lq, b, min(V - floor, cap * dt))
        # ---- refill
        need = p["tank_full_l"] - lq.volume(tk)
        refill = s["supply_open"] and (need > 1e-6 or lq.volume(b) < p["seal_l"] - 1e-6) and not s["flushing"]
        s["refilling"] = refill
        if refill:
            q = p["refill_lps"] * dt
            dt_need, db_need = max(need, 0.0), max(p["seal_l"] - lq.volume(b), 0.0)
            # the fill valve feeds the cistern and, through the refill tube, the bowl; split by what each still lacks so both fill at about the same time (as the real refill tube is sized)
            to_bowl = q * db_need / (dt_need + db_need) if db_need > 0 else 0.0
            to_tank = min(q - to_bowl, dt_need)
            if to_tank > 0:
                lq.add(tk, to_tank, p["cold_c"])
            if to_bowl > 0:
                self._bowl_add(lq, to_bowl, p["cold_c"], {"water": 1.0})
        # ---- published
        mix, _ = lq.contents(b)
        Vb = lq.volume(b)
        dirty = (1.0 - mix.get("water", 0.0) / Vb) if Vb > 0 else 0.0
        s.update(
            tank_l=lq.volume(tk),
            bowl_l=Vb,
            bowl_kind=lq.kind(b) if Vb > 0 else "",
            bowl_dirty_frac=dirty,
            bowl_clean=dirty < p["clean_frac"],
            seal_ok=Vb >= p["seal_l"] * 0.9,
        )
        shade = 0 if dirty < p["clean_frac"] else (1 if dirty < 0.3 else 2)
        out = dict(flush=s["flushing"])
        if shade != s["_shade"]:
            s["_shade"] = shade
            out.update(bowl_c0=shade == 0, bowl_c1=shade == 1, bowl_c2=shade == 2)
        return out


# ====================================================================== shower floor drain
@register
class FloorDrain(Behavior):
    """The shower floor falls to the drain: wet patches whose centre lies in the shower area drain with time constant tau_s, each
    leaving a film film_l (the floor stays wet and slippery: mop it or let it dry). A blocked drain takes at most clog_lps: by command
    block (the scenario sets it) or a hair clump on the grate (a real body bound as hair; centre within 2 cm above the grate rectangle
    blocks it, lifting it off clears it). While blocked, water in the area beyond what the falls hold (hold_l) runs out over the area's
    open side (-y) and forms patches outside.
    Patches are in or out by their centre: once a large spill outside exists, nearby water inside merges into it (the liquid field's
    merge rule), so while blocked zone_l reads low and outside_l high."""

    every_s = 0.05
    fields = ("liquid",)
    contract = "Frame zone (centre of the shower area, z up); the area is x +-half_x, y +-half_y; spilled water leaves over the -y side. Optional: grate (grate centre) and hair (hair clump bodies)."
    inputs = dict(
        zone=In("frame_pose", "centre of the shower area"),
        grate=In("frame_pose", "drain grate centre (is the hair clump on it)", required=False),
        hair=In("body_pose", "{name: body}: hair clumps", required=False, many=True),
        t=In("time"),
    )
    params = dict(
        half_x=(0.5, "m", "half width of the shower area"),
        half_y=(0.45, "m", "half depth of the shower area"),
        tau_s=(6.0, "s", "time constant of the floor water draining"),
        film_l=(0.05, "L", "film left of each patch after draining"),
        hold_l=(3.0, "L", "water the falls hold when the drain is blocked (no water bar)"),
        blocked=(False, "", "the drain starts blocked (as command block)"),
        clog_lps=(0.01, "L/s", "what still drains when blocked (0.6 L/min against 9 L/min of shower)"),
        grate_hx=(0.35, "m", "grate half length (along frame x)"),
        grate_hy=(0.035, "m", "grate half width (along y)"),
        hair_dz=(0.02, "m", "hair clump centre within this above the grate top lies on it"),
    )
    observables = dict(
        zone_l=Obs("float", "L", "water on the shower floor (patches centred in the area)"),
        zone_wet=Obs("bool", "", "shower floor wet"),
        drained_l=Obs("float", "L", "drained so far"),
        outside_l=Obs(
            "float",
            "L",
            "water on the floor within 1 m outside the area (patches centred outside; spilt water is here)",
        ),
        blocked=Obs("bool", "", "drain blocked (command or hair clump)"),
        hair_on=Obs("bool", "", "hair clump on the grate"),
        cmd_blocked=Obs("bool", "", "blocked by command"),
        drain_lps=Obs("float", "L/s", "flow into the drain now"),
        log=Obs("list", "", "[time, event, value]"),
    )

    def setup(self, info):
        self.s.update(
            zone_l=0.0,
            zone_wet=False,
            drained_l=0.0,
            outside_l=0.0,
            blocked=bool(self.p["blocked"]),
            cmd_blocked=bool(self.p["blocked"]),
            hair_on=False,
            drain_lps=0.0,
            log=[],
        )

    def command(self, verb, inp, on=True, **kw):
        if verb != "block":
            return super().command(verb, inp)
        self.s["cmd_blocked"] = bool(on)
        self.s["blocked"] = self.s["cmd_blocked"] or self.s["hair_on"]
        self.s["log"].append([round(float(inp.get("t", 0.0)), 3), "block" if on else "unblock", 0])
        return dict(ok=True, blocked=self.s["blocked"])

    def _hair(self, inp):
        if "grate" not in inp or not inp.get("hair"):
            return False
        c, R = inp["grate"]
        for pos, _ in inp["hair"].values():
            v = np.asarray(R).T @ (np.asarray(pos, float) - np.asarray(c, float))
            if (
                abs(v[0]) <= self.p["grate_hx"]
                and abs(v[1]) <= self.p["grate_hy"]
                and -0.005 < v[2] < self.p["hair_dz"]
            ):
                return True
        return False

    def _patches(self, c, R):
        p = self.p
        inside, outside = [], 0.0
        # A vessel carried in from another room still owns its spill grid.
        for owner, q in self.f["liquid"].connected_patches():
            v = R.T @ (np.array([q["x"], q["y"], q["z"]]) - c)
            if abs(v[2]) >= 0.05:
                continue
            if abs(v[0]) <= p["half_x"] and abs(v[1]) <= p["half_y"]:
                inside.append((owner, q))
            elif abs(v[0]) <= p["half_x"] + 1.0 and abs(v[1]) <= p["half_y"] + 1.0:
                outside += q["l"]
        return inside, outside

    def step(self, inp, dt):
        s, p = self.s, self.p
        hair = self._hair(inp)
        if hair != s["hair_on"]:
            s["log"].append([round(float(inp["t"]), 3), "hair_on" if hair else "hair_off", 0])
        s["hair_on"] = hair
        s["blocked"] = s["cmd_blocked"] or hair
        c, R = inp["zone"]
        c = np.asarray(c, float)
        inside, outside = self._patches(c, R)
        k = 1.0 - math.exp(-dt / p["tau_s"])
        want = [(owner, q, (q["l"] - p["film_l"]) * k) for owner, q in inside if q["l"] > p["film_l"]]
        tot_want = sum(w for _, _, w in want)
        cap = p["clog_lps"] * dt if s["blocked"] else tot_want
        f = min(1.0, cap / tot_want) if tot_want > 0 else 0.0
        got_all = 0.0
        for owner, q, w in want:
            got, _, _ = owner.absorb_patch(q, w * f)
            got_all += got
        s["drained_l"] += got_all
        s["drain_lps"] = got_all / dt if dt > 0 else 0.0
        owners = {field for field, _ in inside}
        for owner in owners:
            owner.prune_patches()
        inside = [(owner, q) for owner, q in inside if q["l"] > 1e-6]
        total = sum(q["l"] for _, q in inside)
        if s["blocked"] and total > p["hold_l"]:
            over = total - p["hold_l"]
            mix, n = {}, 0.0
            for owner, q in inside:
                got, m_, _ = owner.absorb_patch(q, over * q["l"] / total)
                for kk, vv in m_.items():
                    mix[kk] = mix.get(kk, 0.0) + vv
                n += got
            for owner in owners:
                owner.prune_patches()
            if n > 0:
                edge = c + R @ np.array([0.0, -p["half_y"] - 0.12, 0.02])
                self.f["liquid"].spill(edge, n, mix=mix or None)
                # Runoff can merge with an existing patch on either side of the screen.
                inside, outside = self._patches(c, R)
                total = sum(q["l"] for _, q in inside)
        s["zone_l"], s["zone_wet"], s["outside_l"] = total, total > 1e-6, outside


# ====================================================================== soft close
@register
class SoftClose(Behavior):
    """Soft-close hinge (rotary damper with a one-way clutch): joint damping close_damping turning shut, open_damping turning open."""

    every_s = 0.0
    contract = "One limited hinge, resting (closed) at its qpos0 end."
    inputs = dict(joint=In("joint_pos", "hinge"), vel=In("joint_vel", "speed of the same joint"))
    outputs = dict(damping=Out("joint_damping", "damping of the same joint"))
    params = dict(
        close_damping=(3.0, "N m s/rad", "damping while closing"),
        open_damping=(0.05, "N m s/rad", "while opening"),
        deadband=(0.02, "rad/s", "no switching below this speed"),
    )
    observables = dict(
        closing=Obs("bool", "", "closing (damper acting)"),
        angle_deg=Obs("float", "deg", "opening angle"),
        close_count=Obs("int", "", "times closed"),
    )

    def setup(self, info):
        r, e = travel(info["joint"], "auto", self.name)
        self.r, self.sg = r, (1.0 if e > r else -1.0)
        self.s.update(closing=False, angle_deg=0.0, close_count=0, _open=False)
        return dict(damping=self.p["open_damping"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = (inp["joint"] - self.r) * self.sg
        s["angle_deg"] = math.degrees(a)
        if a > math.radians(10):
            s["_open"] = True
        elif a < math.radians(2) and s["_open"]:
            s["_open"] = False
            s["close_count"] += 1
        w = inp["vel"] * self.sg
        closing = w < -p["deadband"] or (s["closing"] and w < p["deadband"])
        if closing != s["closing"]:
            s["closing"] = closing
            return dict(damping=p["close_damping"] if closing else p["open_damping"])


def bindings_sortbin(P="sorting_bin_pedal", name="sortbin", items=(), classes=None, class_prefix=None):
    """Sorting bin: soft-close on both lids (SoftClose), counting in both compartments (RegionCount). Pedal ->
    lever -> push rod -> lid is real bodies and contact, no behaviour. The two inner buckets' prefixes are <P>_bk_l / <P>_bk_r.
    items: {item: body}; class_prefix: {name fragment: other / recycle}."""
    C = P_SPEC["sortbin"]
    B = []
    for side in "lr":
        B.append(
            dict(
                name=f"{name}_soft_{side}",
                type="SoftClose",
                bind=dict(joint=f"{P}_lid_{side}", vel=f"{P}_lid_{side}", damping=f"{P}_lid_{side}"),
                params=dict(close_damping=0.35, open_damping=0.12),
            )
        )
    if items:
        hx, hy, h = C["BX"] - 0.004, C["BY"] - 0.004, C["BH"] + 0.02
        B.append(
            dict(
                name=f"{name}_count",
                type="RegionCount",
                bind=dict(frames=dict(l=f"{P}_bk_l_bucket", r=f"{P}_bk_r_bucket"), items=dict(items)),
                params=dict(
                    regions=dict(
                        other=dict(frame="l", box=[[-hx, -hy, 0.0], [hx, hy, h]]),
                        recycle=dict(frame="r", box=[[-hx, -hy, 0.0], [hx, hy, h]]),
                    ),
                    classes=dict(classes or {}),
                    class_prefix=dict(class_prefix or {}),
                ),
            )
        )
    return B
