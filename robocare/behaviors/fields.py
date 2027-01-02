"""Shared "fields": the generic layer that carries cause and effect between behaviours. Behaviours are not hard-wired to each other;
they only read and write fields.

  clock   one clock shared by the whole scene
  signal  one-shot signals such as a remote control (infrared), delivered on the next step
  heat    heat: a network of first-order thermal nodes (water, cups, room air, outdoors)
  liquid  liquid: one scalar volume per container, poured out by tilt; what is spilled becomes a wet patch (on the floor: a spreading
          film on a 1 cm grid, liquid_grid.py; wet floors lower contact friction, physics/wet.py)
  light   light: one illuminance scalar per zone, from lamps and daylight, affected by curtains
  sound   sound events: what a person in the room would hear (a click, a beep, a whistle), kept for a while; no audio is played

All state of a field lives in self.s and can be snapshotted/restored; public state quantities are read as '@field.key'. The models
are small, deterministic and free of random numbers.
"""

import copy
import math

from robocare import acceleration

from .contracts import BindingError, Obs


class Field:
    every_s = 0.0
    defaults = {}

    def __init__(self, cfg, world):
        unknown = set(cfg) - set(self.defaults)
        if unknown:
            raise BindingError(
                f"field {type(self).__name__} has no config items {sorted(unknown)}; available: {sorted(self.defaults)}"
            )
        self.p = {**copy.deepcopy(self.defaults), **cfg}
        self.world, self.s = world, {}

    def step(self, t, dt):
        pass

    def schema(self):
        return {}

    def observables(self):
        return {}

    def observe(self, key):
        return self.observables()[key]

    def capture_state(self):
        return copy.deepcopy(self.s)

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st))


def hhmm(sec):
    sec = int(sec) % 86400
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}"


class ClockField(Field):
    """Clock: seconds of the day = start + simulation time × scale. All clocks and the daylight read it, so they agree."""

    defaults = dict(start="07:12", scale=1.0)

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        st = self.p["start"]
        self.start = (int(st[:2]) * 3600 + int(st[3:5]) * 60) if isinstance(st, str) else float(st)
        self.s["t"] = 0.0

    def step(self, t, dt):
        self.s["t"] = t

    def seconds(self):
        """Seconds of the day (0–86400)."""
        return (self.start + self.s["t"] * self.p["scale"]) % 86400.0

    def schema(self):
        return dict(
            seconds_of_day=Obs("float", "s", "seconds of the day"),
            time_text=Obs("str", "HH:MM", "the current time of day"),
        )

    def observables(self):
        s = self.seconds()
        return dict(seconds_of_day=s, time_text=hhmm(s))


class SignalField(Field):
    """One-shot signals (infrared remote): a signal emitted can be received once on the next physics step and is cleared on the step
    after that. A receiver gets a signal whose emitter is within its range; remote aiming is not checked (room-scale infrared reaches a
    receiver off the walls and ceiling). The same rule holds in room and home mode: range only; walls and occlusion are not modelled."""

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s.update(now=[], prev=[])

    def emit(self, channel, code, pos=None, sender=""):
        self.s["now"].append([channel, code, None if pos is None else [float(x) for x in pos], sender])

    def pending(self, channel):
        """Only a matching pulse needs a pose and a range check."""
        messages = self.s["prev"]
        return bool(messages) and any(row[0] == channel for row in messages)

    def receive(self, channel, pos=None, max_range=8.0):
        """Return the codes delivered this step on the matching channel whose emitter is within max_range of pos. If the emitter or
        the receiver has no pose, the range is not checked."""
        out = []
        for ch, code, p, *_ in self.s["prev"]:
            if ch != channel:
                continue
            if p is not None and pos is not None and math.dist(p, pos) > max_range:
                continue
            out.append(code)
        return out

    def step(self, t, dt):
        s = self.s
        if s["now"] or s["prev"]:
            s["prev"], s["now"] = s["now"], []


WATER_C = 4186.0  # specific heat of water J/(kg·K), with 1 L = 1 kg
BOIL_J_PER_L = 2.26e6  # heat of vaporisation J/kg


class HeatField(Field):
    """Heat: node i has temperature T_i (°C), heat capacity C_i (J/K), input power P_i (W); nodes are linked by conductances G_ij (W/K):
        C_i dT_i/dt = P_i + Σ_j G_ij (T_j − T_i)
    Fixed-temperature nodes (outdoors, building) are not updated. Every `every_s` seconds the update uses the exponential form (stable for
    any step size):
        T_eq = (P_i + Σ G_ij T_j) / Σ G_ij ;  T_i ← T_eq + (T_i − T_eq)·exp(−Δt·ΣG_ij / C_i)
    A node with a maximum temperature t_max (water, 100 °C) puts heat beyond it into boiled_j, which the liquid field converts into
    evaporated water.
    "Heating surfaces" (hot plate, cup warmer): a cylindrical region whose power is shared equally among the nodes whose bottom lies
    inside it."""

    every_s = 0.05
    defaults = dict(
        nodes={
            "building": {"temp": 22.0, "fixed": True},
            "outdoor": {"temp": 8.0, "fixed": True},
            "room_air": {"temp": 22.0, "capacity": 4.0e5},
        },
        links=[["room_air", "building", 100.0]],
        ambient="room_air",
    )

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s.update(T={}, C={}, P={}, G={}, boiled={}, pos={}, surf={})
        self.fixed, self.tmax, self._adj = set(), {}, None
        for n, c in self.p["nodes"].items():
            self.add_node(n, c.get("temp", 22.0), c.get("capacity", 1.0), fixed=c.get("fixed", False))
        for a, b, g in self.p["links"]:
            self.link(a, b, g)

    def add_node(self, name, temp, capacity, fixed=False, t_max=None, ambient_g=None):
        """With ambient_g, also link the node to the ambient node (room_air by default) (W/K)."""
        if name in self.s["T"]:
            raise BindingError(f"the heat field already has a node {name!r}")
        self.s["T"][name], self.s["C"][name] = float(temp), float(capacity)
        if fixed:
            self.fixed.add(name)
        if t_max is not None:
            self.tmax[name] = float(t_max)
            self.s["boiled"][name] = 0.0
        if ambient_g:
            self.link(name, self.p["ambient"], ambient_g)

    def link(self, a, b, g):
        """Set (or change) the conductance between a and b (W/K)."""
        for n in (a, b):
            if n not in self.s["T"]:
                raise BindingError(f"the heat field has no node {n!r}; existing: {sorted(self.s['T'])}")
        self.s["G"]["|".join(sorted((a, b)))] = float(g)
        self._adj = None

    def temp(self, name):
        return self.s["T"][name]

    def set_temp(self, name, t):
        self.s["T"][name] = float(t)

    def set_power(self, name, watts, source=""):
        """Continuous input power, in effect until changed. source separates heat sources (an air conditioner and a heater on the same
        node count separately and their powers add)."""
        if name not in self.s["T"]:
            raise BindingError(f"the heat field has no node {name!r}; existing: {sorted(self.s['T'])}")
        key, value = f"{name}|{source}", float(watts)
        old = self.s["P"].get(key, 0.0)
        if value != old:
            self._edge(name, value - old)
        self.s["P"][key] = value

    def _edge(self, node, delta):
        # The field can be slower than the device. Keep transitions in the
        # checkpoint until the next field tick, with no work for steady inputs.
        t = getattr(getattr(self.world, "data", None), "time", 0.0)
        if t > 0.0:
            self.s.setdefault("_edges", []).append((float(t), node, delta))

    def set_capacity(self, name, c):
        self.s["C"][name] = max(float(c), 1e-3)

    def set_pos(self, name, pos):
        self.s["pos"][name] = [float(pos[0]), float(pos[1]), float(pos[2])]

    def set_surface(self, name, pos, radius, height, watts, *, target=None):
        value = [float(pos[0]), float(pos[1]), float(pos[2]), float(radius), float(height), float(watts)]
        if target is not None:
            value.insert(-1, target)
        old = self.s["surf"].get(name)
        if value != old and (value[-1] or (old and old[-1])):
            self._edge(None, (old, value))
        self.s["surf"][name] = value

    def _share(self, surface):
        """Surface power per vessel, using the opening poses sampled by this heat tick."""
        if not surface or surface[-1] <= 0.0:
            return {}
        # Induction follows the detected magnetic base, including a change
        # between two heat ticks. Ordinary hot plates still share by position.
        if len(surface) == 7:
            return {surface[-2]: surface[-1]} if surface[-2] else {}
        x, y, z, r, h, w = surface
        hits = [
            n for n, p in self.s["pos"].items() if (p[0] - x) ** 2 + (p[1] - y) ** 2 < r * r and -0.02 <= p[2] - z <= h
        ]
        return {n: w / len(hits) for n in hits}

    def _changes(self, t, dt):
        changes = {}
        for at, node, delta in self.s.pop("_edges", ()):
            elapsed = min(max(dt - (t - at), 0.0), dt)
            if node is not None:
                changes.setdefault(node, []).append((elapsed, delta))
            else:
                before, after = map(self._share, delta)
                for n in before.keys() | after.keys():
                    diff = after.get(n, 0.0) - before.get(n, 0.0)
                    if diff:
                        changes.setdefault(n, []).append((elapsed, diff))
        return changes

    def _integrate(self, n, temp, num, g, c, dt):
        if g > 0:
            teq = num / g
            temp = teq + (temp - teq) * math.exp(-dt * g / c)
        else:
            temp += num * dt / c
        limit = self.tmax.get(n)
        if limit is not None and temp > limit:
            self.s["boiled"][n] += (temp - limit) * c
            temp = limit
        return temp

    def take_boiled(self, name):
        j = self.s["boiled"].get(name, 0.0)
        if j:
            self.s["boiled"][name] = 0.0
        return j

    def restore_state(self, st):
        super().restore_state(st)
        self._adj = None

    def step(self, t, dt):
        s = self.s
        T, C = s["T"], s["C"]
        if self._adj is None:
            self._adj = {}
            for k, g in s["G"].items():
                a, b = k.split("|")
                self._adj.setdefault(a, []).append((b, g))
                self._adj.setdefault(b, []).append((a, g))
        extra = {}
        for k, w in s["P"].items():
            if w:
                n = k.split("|", 1)[0]
                extra[n] = extra.get(n, 0.0) + w
        for surface in s["surf"].values():
            for n, w in self._share(surface).items():
                extra[n] = extra.get(n, 0.0) + w
        changes = self._changes(t, dt)
        new = {}
        for n, Tn in T.items():
            if n in self.fixed:
                continue
            num, G = extra.get(n, 0.0), 0.0
            for o, g in self._adj.get(n, ()):
                G += g
                num += g * T[o]
            # Only split nodes whose inputs changed. Neighbour temperatures
            # stay at the start of the interval, as in the steady update.
            start = 0.0
            if n in changes:
                num -= sum(delta for _, delta in changes[n])
                for at, delta in changes[n]:
                    if at > start:
                        Tn = self._integrate(n, Tn, num, G, C[n], at - start)
                    num += delta
                    start = at
            new[n] = self._integrate(n, Tn, num, G, C[n], dt - start) if start < dt else Tn
        T.update(new)

    def schema(self):
        return {f"{n}.temp_c": Obs("float", "°C", "temperature of this heat node") for n in self.s["T"]}

    def observables(self):
        return {f"{n}.temp_c": v for n, v in self.s["T"].items()}


# Liquid densities in kg/m³ (room temperature), looked up by content label; labels not listed count as water. Values marked "estimate"
# were not traced to a source one by one; they are round numbers taken from similar liquids.
DENSITY = {
    # water: convention 1 L = 1 kg (pure water at 20 °C is 998.2, CRC Handbook; hot water is lighter, 965 at 90 °C; no temperature
    # dependence here)
    "water": 1000.0,
    "wash_water": 1000.0,  # water used for washing, estimate
    "tea": 1000.0,  # tea has under 0.5% dissolved solids, estimate
    "coffee": 1000.0,  # estimate
    "milk": 1030.0,  # whole milk at 20 °C 1027–1033 (common food engineering handbook value)
    "soy_milk": 1020.0,  # estimate
    "juice": 1045.0,  # orange juice about 11 °Brix, matching a sucrose solution of 1.044
    "soup": 1010.0,  # clear soup, estimate
    "congee": 1050.0,  # rice porridge, estimate
    "urine": 1015.0,  # normal range of urine specific gravity 1.005–1.030, middle value
    "soap": 1030.0,  # hand soap, specific gravity 1.01–1.05 on common product safety data sheets, estimate
    "lotion": 980.0,  # hand lotion (oil-in-water emulsion), estimate
    "detergent": 1030.0,  # dishwashing liquid, estimate
    "oil": 920.0,  # vegetable cooking oil at 20 °C 910–930
    "vinegar": 1010.0,  # estimate
    "soy_sauce": 1150.0,  # soy sauce 1.1–1.2, estimate
}


def retained(r, h, tilt):
    """Largest volume (m³) a straight cylindrical container of radius r and inner height h still holds at tilt (rad, 0 is opening up):
    the surface passes through the lowest point of the rim.
    While tanθ ≤ h/2r the surface does not reach the bottom: V = πr²(h − r·tanθ); beyond that the liquid is a cylindrical wedge:
    b = h/tanθ, a = √(b(2r−b)), φ = π/2 + atan((b−r)/a), V = h·(a(3r²−a²) + 3r²(b−r)φ) / (3b)."""
    if tilt <= 1e-6:
        return math.pi * r * r * h
    if tilt >= math.pi / 2 - 1e-6:
        return 0.0
    tt = math.tan(tilt)
    if tt * 2 * r <= h:
        return math.pi * r * r * (h - r * tt)
    b = h / tt
    a = math.sqrt(max(b * (2 * r - b), 0.0))
    phi = math.pi / 2 + math.atan2(b - r, a)
    return h * (a * (3 * r * r - a * a) + 3 * r * r * (b - r) * phi) / (3 * b)


class LiquidField(Field):
    """Liquid: no particles; each container has one scalar volume (L) and one temperature (kept in the heat field's node of the same name).
    Pouring: the largest volume a tilted container holds, V_max(θ), comes from retained(); the excess falls vertically from the lowest
    point of the rim at a flow of min((V−V_max)/τ, q_max).
    If an open, upright, uncovered container is right below the falling point (horizontal distance under its opening radius) the liquid
    goes into it; what does not fit or is not caught is spilled.
    Spilled water forms a wet patch on the surface it lands on: a disc of radius √(volume / (π·film)); adjacent patches on the same
    surface merge. Excess beyond the supported film drains to lower surfaces. Patches stay (evap sets the evaporation rate) and can be queried with wet_at.
    Floor grid (grid=True, the default; grid=False uses discs on the floor): water landing on the floor (hit height below
    floor_z) goes into a liquid_grid.SpillGrid created at the first floor spill: it spreads as a thin film (viscous-gravity flow with an
    inertial front cap), stops at the surface's retention film h_s (sealed wood 2.9 mm, R10 tile 2.3 mm, glazed tile 1.85 mm), pools
    against walls and runs around legs, and soaks into rugs and mats (1.5 L/m²). The grid is stepped every grid_update_s and sleeps when
    the water has stopped. Floor patches are then summaries of the grid's connected wet regions: x, y the volume centroid, z the surface
    height, l the litres (film + held in rugs), r = √(wet area / π), plus a (standing-film area, m²), a_wet (wet area incl. rugs), ab_l
    (litres held in rugs) and gid (the region id); mix / attrs follow the water. wet_at, mop, absorb, absorb_patch, prune_patches and
    the observables keep their meaning; floor_wet_m2 is the standing-film area (water held in a rug does not count), floor_wet whether
    there is any. While a film is on the floor, contacts with it get min(μ, μ_wet) (physics/wet.py; wet_friction).
    Contents: every container and patch carries mix ({kind: litres}, summing to the volume) and attrs ({attribute: number}, a volume
    weighted mean, such as steep_s of tea); pouring, stream, overflow and spilling carry the contents along in proportion. kind is the
    largest component of mix (it keeps its last value once the container is empty)."""

    every_s = 0.01
    defaults = dict(
        tau=0.15,
        film=0.0015,
        evap_l_per_m2_h=0.0,
        max_drop=1.2,
        floor_z=0.05,
        mass=True,
        wake_kg=0.05,
        density={},
        grid=True,
        grid_dx=0.01,
        grid_dx_big=0.02,
        grid_big_m2=1.0,
        grid_update_s=0.02,
        grid_dmin_dt=1e-3,
        grid_surfaces={},
        wet_friction=True,
    )

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s.update(c={}, patches=[], spilled_l=0.0, mw={})
        self.heat = None  # connected in make()
        self.static = {}
        self.rho = {**DENSITY, **self.p["density"]}
        self._lids = {}  # closures for bound lids and cap sensors
        self._mouths = {}  # live opening poses of movable containers, read only on an actual stream
        self._mb = {}  # bodies holding liquid: {body name: dict(bid, writer, names, orig, key)}, see _mass_register
        self._g = None  # the floor SpillGrid (grid=True), created at the first floor spill
        self._gacc = 0.0  # s of field time not yet given to the grid
        self._gdirty = False  # patches / cells changed outside the grid's own step: summarise at the next update

    _pour_peers = ()  # connected only for a shared HOME model
    _transfers = None

    # ---------------- weight of the liquid ----------------
    def liquid_kg(self, name):
        """Mass of the liquid in a container (kg): volume of each component × density."""
        c = self.s["c"][name]
        if c["V"] <= 0:
            return 0.0
        if not c["mix"]:
            return c["V"] * self.rho.get(c["kind"], 1000.0) * 1e-3
        rho = self.rho
        mix = c["mix"]
        if len(mix) == 1:
            kind = next(iter(mix))
            return mix[kind] * rho.get(kind, 1000.0) * 1e-3
        return sum(v * rho.get(k, 1000.0) for k, v in mix.items()) * 1e-3

    def _mass_register(self, name, cavity):
        """Called when a container is registered: find the body its opening frame is attached to and the cavity's position in body
        coordinates; from then on the liquid's mass is added to that body.
        Requires the container name to be the behaviour name and the behaviour to bind opening (LiquidContainer and its subclasses do);
        bodies fixed to the world and drains get no mass.
        The cavity geometry comes from the behaviour's liquid_cavity() (body radius, inner height and neck height of a narrow-necked
        bottle); without that method the registered radius / height are used."""
        w = self.world
        if w is None or self.static[name]["drain"]:
            return
        beh = getattr(w, "behaviors", {}).get(name)
        if beh is None or "opening" not in getattr(beh, "_bind", {}):
            return
        lids = [(key, read) for key, read in beh._readers if key in ("lid", "closed")]
        if lids and hasattr(beh, "_closed"):
            self._lids[name] = lambda: beh._closed({key: read() for key, read in lids})
        import numpy as np

        m, d = w.model, w.data
        f, bid = w._frame(beh._bind["opening"], f"liquid field container {name}")
        if bid == 0 or m.body_weldid[bid] == 0:
            return
        self._mouths[name] = f
        if not self.p["mass"]:
            return
        pos, R = f()
        xm = d.xmat[bid].reshape(3, 3)
        cav = beh.liquid_cavity() if hasattr(beh, "liquid_cavity") else {}
        st = self.static[name]
        st["cav"] = dict(
            p=xm.T @ (np.asarray(pos, float) - d.xpos[bid]),
            a=xm.T @ np.asarray(R, float)[:, 2],
            r=float(cav.get("radius", st["r"])),
            h=float(cav.get("height", st["h"])),
            top=float(cav.get("top", 0.0)),
        )
        body = m.body(bid).name
        e = self._mb.get(body)
        if e is None:
            import mujoco

            R0 = np.zeros(9)
            mujoco.mju_quat2Mat(R0, m.body_iquat[bid])
            R0 = R0.reshape(3, 3)
            e = self._mb[body] = dict(
                bid=bid,
                writer=w.writer("body_inertial", body, "liquid field", "mass"),
                names=[],
                key=None,
                simple=w.body_simple(body),
                orig=(float(m.body_mass[bid]), m.body_ipos[bid].copy(), R0 @ np.diag(m.body_inertia[bid]) @ R0.T),
                ifr=(m.body_iquat[bid].copy(), R0),
            )
        e["names"].append(name)
        self._mass_apply(body)
        self.s["mw"][body] = sum(self.liquid_kg(n) for n in e["names"])

    def _mass_apply(self, body):
        """Rewrite the body's mass, CoM and inertia for the current liquid amounts: the empty vessel's original values plus the liquid in
        each container.
        The liquid is taken as a solid cylinder coaxial with the cavity, resting on the cavity bottom, as high as the upright liquid level,
        and fixed to the body (approximation: when tilted the real surface is slanted and the CoM shifts to the low side, not here; real
        water sloshes and does not turn with the container, so its inertia about the axis is almost 0, here it is a rigid cylinder, which
        overestimates it)."""
        import mujoco
        import numpy as np

        e = self._mb[body]
        m0, c0, I0 = e["orig"]
        parts, key = [], []
        for n in e["names"]:
            c, g = self.s["c"][n], self.static[n]["cav"]
            ml = self.liquid_kg(n)
            key.append((c["V"], ml))
            if ml > 0:
                lvl = min(c["V"] * 1e-3 / (math.pi * g["r"] ** 2), g["h"])
                parts.append((ml, g["p"] - g["a"] * (g["top"] + g["h"] - lvl / 2), g["a"], g["r"], lvl))
        e["key"] = tuple(key)
        if not parts:
            e["writer"](None)
            return 0.0
        mt = m0 + sum(q[0] for q in parts)
        com = c0 if e["simple"] else (m0 * c0 + sum(q[0] * q[1] for q in parts)) / mt
        dispatch = acceleration.current()
        if dispatch is not None:
            I = dispatch.liquid_inertia(I0, m0, c0 - com, parts, com)
        else:
            pa = lambda mm, dd: mm * (float(dd @ dd) * np.eye(3) - np.outer(dd, dd))  # parallel axis
            I = I0 + pa(m0, c0 - com)
            for ml, cl, a, r, lvl in parts:
                ia, it = 0.5 * ml * r * r, ml * (3 * r * r + lvl * lvl) / 12.0
                I = I + it * np.eye(3) + (ia - it) * np.outer(a, a) + pa(ml, cl - com)
        if e["simple"]:
            # Simple body (see World's body_inertial port): CoM and principal axes cannot move. The mass is added as usual; inertia is
            # taken about the original CoM (with parallel-axis terms), using its diagonal in the original principal axes. Approximation:
            # the total CoM stays at the empty cup's CoM (really it shifts by liquid mass / total mass × distance from liquid CoM to cup CoM)
            q0, R0 = e["ifr"]
            e["writer"]((mt, c0.copy(), q0.copy(), np.diag(R0.T @ I @ R0).copy()))
            return mt - m0
        ev, vec, quat = np.zeros(3), np.zeros(9), np.zeros(4)
        mujoco.mju_eig3(ev, vec, quat, np.ascontiguousarray((I + I.T).reshape(9) / 2))
        e["writer"]((mt, com, quat, ev))
        return mt - m0

    def sync_mass(self, force=False, wake=True, only=None):
        """For containers whose liquid amount or contents changed, write the mass to the body. Called at the end of each field step and
        after commands that change liquid amounts.
        With sleep on: an awake body needs nothing more; a sleeping one is woken only when its liquid mass differs from that at its last
        awake moment by wake_kg or more (waking wakes the whole room, and pouring changes it every 10 ms, so it cannot wake every time)."""
        w = self.world
        if not force and only is None and type(self) is LiquidField and "liquid_kg" not in vars(self):
            dispatch = acceleration.current()
            if dispatch is not None and dispatch.liquid_mass_current(self._mb, self.s["c"], self.rho):
                return
        for body, e in self._mb.items() if only is None else ((only, self._mb[only]),):
            cs = self.s["c"]
            if not force:
                names = e["names"]
                # The common single-container body needs no generator or tuple.
                # Read the live mass even at fixed volume (mixtures can change).
                key = e["key"]
                if len(names) == 1 and key is not None and len(key) == 1:
                    n = names[0]
                    if cs[n]["V"] == key[0][0] and self.liquid_kg(n) == key[0][1]:
                        continue
                elif key == tuple((cs[n]["V"], self.liquid_kg(n)) for n in names):
                    continue
            ml = self._mass_apply(body)
            if not wake:
                continue
            if w.body_asleep(e["bid"]):
                if abs(ml - self.s["mw"].get(body, 0.0)) >= self.p["wake_kg"]:
                    w.wake()
                    self.s["mw"][body] = ml
            else:
                self.s["mw"][body] = ml

    def add_container(
        self,
        name,
        capacity_l,
        radius,
        height,
        volume_l=0.0,
        temp_c=22.0,
        c_dry=80.0,
        loss_w_per_k=0.5,
        q_max=0.25,
        drain=False,
        body=None,
        kind="water",
        overflow_point=None,
        *,
        basin=False,
        stopper=None,
        level_at_volume=None,
    ):
        """A fixed fixture may specify where excess liquid lands in world coordinates."""
        if name in self.s["c"]:
            raise BindingError(f"the liquid field already has a container {name!r}")
        self.static[name] = dict(
            cap=float(capacity_l),
            r=float(radius),
            h=float(height),
            c_dry=float(c_dry),
            q_max=float(q_max),
            drain=bool(drain),
            body=body,
            basin=basin,
            stopper=stopper,
            level_at_volume=level_at_volume,
        )
        if overflow_point is not None:
            self.static[name]["overflow_point"] = tuple(float(x) for x in overflow_point)
        self.s["c"][name] = dict(
            V=float(volume_l),
            closed=False,
            pos=None,
            axis=None,
            tilt=0.0,
            pouring=False,
            out_l=0.0,
            in_l=0.0,
            kind=kind,
            mix={kind: float(volume_l)} if volume_l > 0 else {},
            attrs={},
            last_mix={},
        )
        self.heat.add_node(name, temp_c, c_dry + WATER_C * volume_l, t_max=100.0, ambient_g=loss_w_per_k)
        self._mass_register(name, None)

    def set_pose(self, name, pos, axis):
        """Centre of the opening and the outward direction of the opening (world coordinates), reported by the container behaviour on each
        step."""
        c = self.s["c"][name]
        c["pos"] = [float(pos[0]), float(pos[1]), float(pos[2])]
        c["axis"] = [float(axis[0]), float(axis[1]), float(axis[2])]
        st = self.static[name]
        self.heat.set_pos(name, [c["pos"][i] - st["h"] * c["axis"][i] for i in range(3)])

    def set_closed(self, name, closed):
        self.s["c"][name]["closed"] = bool(closed)

    def volume(self, name):
        return self.s["c"][name]["V"]

    def temp(self, name):
        return self.heat.temp(name)

    def kind(self, name):
        return self.s["c"][name]["kind"]

    def contents(self, name):
        """The container's current contents: a copy of (mix, attrs). mix is {kind: litres}; an empty container gives ({}, {})."""
        c = self.s["c"][name]
        return dict(c["mix"]), (dict(c["attrs"]) if c["V"] > 0 else {})

    def set_contents(self, name, mix, attrs=None):
        """Rewrite the contents of the liquid in a container; volume and temperature stay: only the proportions of mix count (scaled to the
        current volume); attrs, if given, replaces the whole dict. An empty container is left alone."""
        c = self.s["c"][name]
        tot = sum(v for v in mix.values() if v > 0)
        if c["V"] <= 0 or tot <= 0:
            return
        c["mix"] = {k: c["V"] * v / tot for k, v in mix.items() if v > 0}
        if attrs is not None:
            c["attrs"] = {k: float(v) for k, v in attrs.items()}
        c["kind"] = max(c["mix"], key=c["mix"].get)

    @staticmethod
    def _blend(mix, attrs, v0, liters, kind, in_mix, in_attrs):
        """Merge liters litres into (mix, attrs, v0 litres already there): mix grows in the incoming proportions, attrs are volume
        weighted (a missing attribute counts as 0). In place."""
        tot = sum(v for v in in_mix.values() if v > 0) if in_mix else 0.0
        if tot > 0:
            for k, v in in_mix.items():
                if v > 0:
                    mix[k] = mix.get(k, 0.0) + liters * v / tot
        else:
            mix[kind] = mix.get(kind, 0.0) + liters
        if attrs or in_attrs:
            for k in list(attrs) + [k for k in (in_attrs or ()) if k not in attrs]:
                attrs[k] = (attrs.get(k, 0.0) * v0 + (in_attrs.get(k, 0.0) if in_attrs else 0.0) * liters) / (
                    v0 + liters
                )

    def add(self, name, liters, temp_c=22.0, kind="water", mix=None, attrs=None):
        """Add water to a container, mixing temperature by heat. Returns the overflow that did not fit (L).
        What comes in: mix ({kind: amount}, proportions only) if given, otherwise all kind; attrs ({attribute: number}) are volume averaged
        into the container's attrs."""
        c, st = self.s["c"][name], self.static[name]
        if st["drain"]:
            c["in_l"] += liters
            return 0.0
        take = min(liters, max(st["cap"] - c["V"], 0.0))
        if take > 0:
            c["in_l"] += take
            c0 = st["c_dry"] + WATER_C * c["V"]
            self.heat.set_temp(name, (c0 * self.heat.temp(name) + WATER_C * take * temp_c) / (c0 + WATER_C * take))
            if c["V"] <= 0:  # refilling an empty container: contents and attributes left from last time are dropped
                c["mix"], c["attrs"] = {}, {}
            self._blend(c["mix"], c["attrs"], c["V"], take, kind, mix, attrs)
            c["V"] += take
            c["kind"] = max(c["mix"], key=c["mix"].get)
            self.heat.set_capacity(name, st["c_dry"] + WATER_C * c["V"])
        return liters - take

    def remove(self, name, liters):
        """Take liquid out (drunk, evaporated, pumped). Returns the amount actually taken. Components shrink in proportion, attrs stay."""
        c = self.s["c"][name]
        take = min(liters, c["V"])
        v0 = c["V"]
        c["V"] -= take
        if c["mix"]:
            if c["V"] > 0:
                f = c["V"] / v0
                for k in c["mix"]:
                    c["mix"][k] *= f
            else:  # emptied: keep the proportions of the last portion, the stream(source=) that follows needs them
                c["last_mix"] = {k: v / v0 for k, v in c["mix"].items()}
                c["mix"] = {}
        self.heat.set_capacity(name, self.static[name]["c_dry"] + WATER_C * c["V"])
        return take

    def _emitter(self, source, outlet_body):
        # A nozzle frame can lie slightly inside the emitter's own geometry.
        # Never exclude world geometry merely because an outlet is static.
        if outlet_body and outlet_body != "world":
            return outlet_body
        body = self.static[source]["body"] if source in self.static else None
        return body if body != "world" else None

    def _impact_z(self, name, rim):
        """Water surface or solid bottom. A drain frame is already on the grate."""
        st = self.static[name]
        if st["drain"]:
            return rim
        volume = self.s["c"][name]["V"]
        if st["level_at_volume"] is not None:
            return rim - st["h"] + st["level_at_volume"](volume)
        g = st.get("cav") or {}
        height, radius = g.get("h", st["h"]), g.get("r", st["r"])
        return rim - g.get("top", 0.0) - height + min(height, volume * 1e-3 / (math.pi * radius**2))

    def receivers(self, pos, source=None, outlet_body=None, *, catchment_only=False):
        """Read moving mouths at stream time, independent of the order of the room and device steps."""

        def candidates():
            for n, c in self.s["c"].items():
                if n != source:
                    yield self, n, c
            for other in self._pour_peers:
                for n, c in other.s["c"].items():
                    yield other, n, c

        frame = getattr(acceleration.current(), "FramePose", None)
        hit = None
        for field, n, c in candidates():
            st = field.static[n]
            if catchment_only and not (st["basin"] or st["drain"]):
                continue
            read = field._mouths.get(n)
            if read is None:
                p = c["pos"]
                if p is None or c["axis"][2] < 0.5:
                    continue
            else:
                pose = read.near_stream(pos[0], pos[1], st["r"]) if type(read) is frame else read()
                if pose is None:
                    continue
                p, rotation = pose
                if rotation[2, 2] < 0.5:
                    continue
            if (p[0] - pos[0]) ** 2 + (p[1] - pos[1]) ** 2 >= st["r"] ** 2:
                continue
            # A basin rim surrounds the stream and is not itself an interception.
            z = field._impact_z(n, p[2]) if st["basin"] else p[2]
            if z > pos[2] + 0.01 or pos[2] - p[2] >= self.p["max_drop"]:
                continue
            lid = field._lids.get(n)
            closed = lid() if lid is not None else c["closed"]
            if closed:
                continue
            if self.world is not None:
                if hit is None:
                    hit = self.world.raycast_down(pos, exclude=self._emitter(source, outlet_body))
                if hit[0] > z + 0.002 and (hit[1] == "world" or hit[1] not in (st["body"], st["stopper"])):
                    continue
            yield field, n, z

    def stream(self, pos, liters, temp_c=22.0, source=None, mix=None, attrs=None, kind="water", outlet_body=None):
        """A stream of water falls vertically from pos: into the container right below, otherwise spilled on the surface it lands on.
        Returns the name of the container that caught it, or None.
        source is the container it comes from (it never falls back into it; without mix / attrs the source's contents are used: callers
        always remove before stream, and removing in proportion keeps the proportions)."""
        return self.transfer(pos, liters, temp_c, source, mix, attrs, kind, outlet_body)[0]

    def _publish_transfer(self, name):
        """Publish just the changed vessel, even if its controller already ran this tick."""
        behavior = getattr(self.world, "behaviors", {}).get(name)
        if hasattr(behavior, "_publish_liquid"):
            behavior._publish_liquid()
        body = self.static[name]["body"]
        if body in self._mb:
            self.sync_mass(only=body)

    def _deposit(self, owner, name, liters, temp_c, kind, mix, attrs):
        over = owner.add(name, liters, temp_c, kind=kind, mix=mix, attrs=attrs)
        if over < liters:
            owner._publish_transfer(name)
            if owner is not self and self._transfers is not None and owner.world not in self._transfers:
                self._transfers.append(owner.world)
        return over

    def transfer(self, pos, liters, temp_c=22.0, source=None, mix=None, attrs=None, kind="water", outlet_body=None):
        """Like stream, returning both the target and the volume it actually accepted (L)."""
        src = self.s["c"].get(source) if source is not None else None
        if src is not None:
            self._publish_transfer(source)
            if mix is None:
                mix = src["mix"] or src["last_mix"] or {src["kind"]: 1.0}
            if attrs is None:
                attrs = src["attrs"]
        best, bz = None, -1e9
        for field, n, height in self.receivers(pos, source, outlet_body):
            if height > bz:
                owner, best, bz = field, n, height
        if best is None:
            self.spill(pos, liters, source, mix=mix, attrs=attrs, kind=kind, outlet_body=outlet_body)
            return None, 0.0
        over = self._deposit(owner, best, liters, temp_c, kind, mix, attrs)
        accepted = liters - over
        if over > 1e-9:
            st = owner.static[best]
            point = st.get("overflow_point")
            if point is None:
                point = owner._mouths[best]()[0] if best in owner._mouths else owner.s["c"][best]["pos"]
            # Limit runoff to one surrounding basin or drain. Keep the first
            # receiver's name and amount for metered pours and the visible jet.
            target = best
            if not (st["basin"] or st["drain"]):
                outer = max(
                    owner.receivers(point, source=best, catchment_only=True), key=lambda row: row[2], default=None
                )
                if outer is not None:
                    owner, target, _ = outer
                    over = self._deposit(owner, target, over, temp_c, kind, mix, attrs)
                    point = owner.static[target].get("overflow_point", owner.s["c"][target]["pos"])
            if over > 1e-9:
                owner.spill(point, over, target, mix=mix, attrs=attrs, kind=kind)
        return best, accepted

    def spill(self, pos, liters, source=None, mix=None, attrs=None, kind="water", outlet_body=None):
        """Spill liters litres onto the surface right below pos, forming a wet patch or joining an existing one. source is only used to
        skip that container's own body when finding where it lands; what is spilled is given by mix / attrs / kind (as in add); the source's
        contents are not read."""
        if liters <= 0:
            return
        self.s["spilled_l"] += liters
        self._land(pos, liters, self._emitter(source, outlet_body), mix, attrs, kind, 0)

    def _land(self, pos, liters, body, mix, attrs, kind, depth, upstream=None):
        s = self.s
        if self.world is None or depth >= 8:  # Degenerate stacked meshes must not recurse indefinitely.
            z, surf = 0.0, "world"
        else:
            z, surf = self.world.raycast_down(pos, exclude=body)
        confined = z < self.p["floor_z"] and self.p["grid"] and hasattr(self.world, "model")
        if confined and self._grid_spill(pos, z, surf, liters, mix, attrs, kind):
            return
        for p in s["patches"]:
            if "gid" in p or bool(p.get("confined")) != confined:
                continue
            if (
                p["surface"] == surf
                and abs(p["z"] - z) < 0.03
                and math.hypot(p["x"] - pos[0], p["y"] - pos[1]) < p["r"] + 0.03
            ):
                # Runoff can intersect the underside of its own support within
                # the merge tolerance. Never send it uphill into the same film.
                # Continue below the hit so a lower tray can still catch it.
                if p is upstream and z < p["z"] and depth < 8:
                    below = (pos[0], pos[1], z - 1e-6)
                    return self._land(below, liters, body, mix, attrs, kind, depth + 1, upstream)
                tot = p["l"] + liters
                if z < self.p["floor_z"]:
                    p["x"], p["y"] = (
                        (p["x"] * p["l"] + pos[0] * liters) / tot,
                        (p["y"] * p["l"] + pos[1] * liters) / tot,
                    )
                self._blend(p["mix"], p["attrs"], p["l"], liters, kind, mix, attrs)
                p["l"] = tot
                break
        else:
            p = dict(x=float(pos[0]), y=float(pos[1]), z=z, surface=surf, l=liters, r=0.0, mix={}, attrs={})
            self._blend(p["mix"], p["attrs"], 0.0, liters, kind, mix, attrs)
            s["patches"].append(p)
        p["r"] = math.sqrt(p["l"] * 1e-3 / (math.pi * self.p["film"]))

        if confined:
            # Outside the finite grid, or an entirely blocked footprint.
            # Keep the volume at its impact cell rather than painting through walls.
            p["confined"] = True
            p["r"] = min(p["r"], self.p["grid_dx"] / 2)
        elif z >= self.p["floor_z"]:
            self._drain_edge(p, body, depth)

    def _drain_edge(self, patch, exclude=None, depth=0):
        """Keep an inscribed film on the first supporting surface. Route overflow
        through the first unsupported ring, counting each input litre only once.
        Probe from just above the film so an overhead shelf cannot catch runoff.
        """
        x, y, z = patch["x"], patch["y"], patch["z"]
        # Cache the support radius in the physics snapshot. A moving
        # support invalidates the probe, even with no subsequent influx.
        pose = None
        if hasattr(self.world, "model") and patch["surface"]:
            import mujoco

            bid = mujoco.mj_name2id(self.world.model, mujoco.mjtObj.mjOBJ_BODY, patch["surface"])
            if bid >= 0:
                d = self.world.data
                pose = [round(float(v), 4) for data in (d.xpos[bid], d.xquat[bid]) for v in data]
        saved = patch.get("_edge")
        radius = patch["r"]
        if pose is not None and saved and saved[0] == pose and (saved[2] is not None or radius <= saved[1]):
            _, edge, dx, dy = saved
            if radius <= edge:
                return
        else:
            edge, dx, dy = self._support_limit(patch, exclude)
            if pose is not None:
                patch["_edge"] = [pose, edge, dx, dy]
        if radius <= edge:
            return
        cap = math.pi * edge**2 * self.p["film"] * 1000
        amount, mix, attrs = self.absorb_patch(patch, max(0.0, patch["l"] - cap))
        if patch["l"] <= 0:
            self.s["patches"].remove(patch)
        if amount > 0:
            self._land((x + dx, y + dy, z - 0.004), amount, exclude, mix, attrs, "water", depth + 1, patch)

    def _support_limit(self, patch, exclude):
        x, y, z = patch["x"], patch["y"], patch["z"]

        def supported(dx, dy):
            h, name = self.world.raycast_down((x + dx, y + dy, z + 0.003), exclude=exclude)
            return name == patch["surface"] and abs(h - z) < 0.003

        if not supported(0.0, 0.0):
            return 0.0, 0.0, 0.0
        # For large surfaces probe only as the film grows. A None
        # sentinel marks the last fully supported ring, not a spill edge.
        start = 0.0
        limit = max(0.04, math.ceil(patch["r"] / 0.04) * 0.04)
        while start < limit:
            end = min(start + 0.02, limit)
            n = 8 * max(2, math.ceil(math.pi * end / 0.08))
            closest = None
            for i in range(n):
                angle = i * math.tau / n
                ux, uy = math.cos(angle), math.sin(angle)
                if not supported(end * ux, end * uy):
                    lo, hi = start, end
                    for _ in range(6):
                        mid = (lo + hi) * 0.5
                        if supported(mid * ux, mid * uy):
                            lo = mid
                        else:
                            hi = mid
                    if closest is None or lo < closest[0]:
                        closest = lo, (hi + 0.003) * ux, (hi + 0.003) * uy
            if closest:
                lo, dx, dy = closest
                return max(0.0, lo * math.cos(math.pi / n) - 0.0005), dx, dy
            start = end
        return limit, None, None

    def wet_at(self, p, margin=0.0):
        """Whether point p ([x, y] or [x, y, z]) is on a wet patch. With z, only patches within 15 cm in height count. Returns the patch or
        None. Grid patches are tested cell by cell (the cells within margin of p)."""
        if self._g is not None:
            q = self._grid_wet_at(p, margin)
            if q is not None:
                return q
        for q in self.s["patches"]:
            if "gid" in q:
                continue
            if math.hypot(q["x"] - p[0], q["y"] - p[1]) <= q["r"] + margin and (
                len(p) < 3 or abs(q["z"] - p[2]) < 0.15
            ):
                return q
        return None

    def floor_patches(self):
        return [q for q in self.s["patches"] if q["z"] < self.p["floor_z"]]

    def connected_patches(self):
        """Yield the owning field with each spill in the shared scene. Grid ids are local to each field."""
        for field in (self, *self._pour_peers):
            for patch in field.s["patches"]:
                yield field, patch

    def mop(self, p, radius):
        """Wipe the wet patches within radius of p (a whole patch goes when its centre is inside). Returns the litres wiped."""
        keep, gone = [], 0.0
        for q in self.s["patches"]:
            if math.hypot(q["x"] - p[0], q["y"] - p[1]) <= radius and (len(p) < 3 or abs(q["z"] - p[2]) < 0.15):
                if "gid" in q and self._g is not None:  # grid patch: its cells are emptied
                    self._g.take(self._g.lab == q["gid"], float("inf"))
                    self._gdirty = True
                gone += q["l"]
            else:
                keep.append(q)
        self.s["patches"][:] = keep
        return gone

    def absorb_patch(self, q, liters):
        """Absorb liters litres (at most what it has) from wet patch q (the dict in self.s["patches"]); components shrink in proportion and
        the radius is recomputed. The patch is not deleted; call prune_patches() after a round of absorbing.
        Returns (litres absorbed, absorbed contents {kind: litres}, copy of the patch's attrs). spilled_l is the cumulative spill and does
        not decrease."""
        take = min(liters, q["l"])
        l0 = q["l"]
        if "gid" in q and self._g is not None:  # grid patch: taken from its cells in proportion to what they hold
            self._g.take(self._g.lab == q["gid"], take)
            self._gdirty = True
        q["l"] -= take
        got = {}
        if l0 > 0 and take > 0:
            f = max(q["l"], 0.0) / l0
            for k, v in q["mix"].items():
                got[k] = v - v * f
                q["mix"][k] = v * f
        if "gid" not in q:
            q["r"] = self._remaining_radius(q)
        elif q["l"] <= 1e-9:
            q["r"] = q["a"] = q["a_wet"] = 0.0
        return take, got, dict(q["attrs"])

    def _remaining_radius(self, q):
        radius = math.sqrt(max(q["l"], 0.0) * 1e-3 / (math.pi * self.p["film"]))
        return min(radius, self.p["grid_dx"] / 2) if q.get("confined") else radius

    def collect_patch(self, name, patch, temp_c):
        """Drain a wet patch into a tray up to its remaining capacity, leaving any excess in place."""
        room = self.static[name]["cap"] - self.volume(name)
        if room <= 0:
            return 0.0
        got, mix, attrs = self.absorb_patch(patch, room)
        if got:
            self.add(name, got, temp_c, mix=mix or None, attrs=attrs)
            self._publish_transfer(name)
        return got

    def prune_patches(self):
        """Delete wet patches with less than 0.001 mL left (a grid patch's cells are emptied)."""
        if self._g is not None:
            for q in self.s["patches"]:
                if "gid" in q and q["l"] <= 1e-6:
                    self._g.take(self._g.lab == q["gid"], float("inf"))
                    self._gdirty = True
        self.s["patches"][:] = [q for q in self.s["patches"] if q["l"] > 1e-6]

    def absorb(self, p, radius, max_l):
        """Absorb at most max_l litres in total from the wet patches within radius of p (same test as mop: centre inside; with z in p,
        only patches within 15 cm in height), each patch giving in proportion to its amount; radii are recomputed afterwards and patches
        with less than 0.001 mL are deleted. Returns (litres absorbed, contents {kind: litres}, attrs (weighted by the amount absorbed))."""
        hit = [
            q
            for q in self.s["patches"]
            if math.hypot(q["x"] - p[0], q["y"] - p[1]) <= radius and (len(p) < 3 or abs(q["z"] - p[2]) < 0.15)
        ]
        tot = sum(q["l"] for q in hit)
        if tot <= 0 or max_l <= 0:
            return 0.0, {}, {}
        share = min(max_l / tot, 1.0)
        gone, mix, attrs = 0.0, {}, {}
        for q in hit:
            take, m, a = self.absorb_patch(q, q["l"] if share >= 1.0 else q["l"] * share)
            if take > 0:
                self._blend(mix, attrs, gone, take, "water", m, a)
                gone += take
        self.prune_patches()
        return gone, mix, attrs

    def capture_state(self):
        st = copy.deepcopy(self.s)
        if getattr(self, "jets", None):
            st["jets"] = copy.deepcopy(self.jets)
        if self._mb:
            st["mass_keys"] = {body: e["key"] for body, e in self._mb.items()}
        if self._g is not None:
            st["grid"] = self._g.state()
            st["grid_acc"] = self._gacc
            st["grid_dirty"] = self._gdirty
        return st

    def restore_state(self, st, *, model_restored=False):
        super().restore_state(st)
        self.jets = self.s.pop("jets", {})
        gs, acc = self.s.pop("grid", None), self.s.pop("grid_acc", 0.0)
        self._grid_restore(gs, acc)
        self._gdirty = self.s.pop("grid_dirty", False)
        for c in self.s[
            "c"
        ].values():  # snapshots saved before contents existed: everything counts as the kind of that time
            if "mix" not in c:
                c["mix"] = {c.get("kind", "water"): c["V"]} if c["V"] > 0 else {}
            c.setdefault("kind", "water")
            c.setdefault("attrs", {})
            c.setdefault("last_mix", {})
        for q in self.s["patches"]:
            if "mix" not in q:
                q["mix"] = {"water": q["l"]}
            q.setdefault("attrs", {})
        self.s.setdefault("mw", {})
        # Internal transfers such as filtering can occur between mass samples.
        # Preserve the model and the last sample together on a World restore.
        keys = self.s.pop("mass_keys", None)
        if model_restored and keys is not None:
            for body, e in self._mb.items():
                e["key"] = keys[body]
        else:
            self.sync_mass(force=True, wake=False)  # standalone field or older snapshot

    def _advance_containers(self, dt, tau):
        s = self.s
        dispatch = acceleration.current()
        if (
            dispatch is not None
            and type(self) is LiquidField
            and type(self.heat) is HeatField
            and "take_boiled" not in vars(self.heat)
            and dispatch.containers_at_rest(s["c"], self.static, self.heat.s["boiled"], retained)
        ):
            return
        for n, c in s["c"].items():
            st = self.static[n]
            bj = self.heat.take_boiled(n)
            if bj and c["V"] > 0:
                self.remove(n, bj / BOIL_J_PER_L)
            if c["pos"] is None:
                continue
            ax = c["axis"]
            c["tilt"] = tilt = math.acos(max(-1.0, min(1.0, ax[2])))
            if not st.get("external_pour"):  # the behaviour reports its own pouring (NeckedFlask)
                c["pouring"] = False
            # Fixed fixtures overflow during transfer at their measured capacity.
            # Their catch radius is not a cylindrical model of the bowl.
            if c["V"] <= 0 or c["closed"] or st["drain"] or "overflow_point" in st:
                continue
            excess = c["V"] - retained(st["r"], st["h"], tilt) * 1e3
            if excess <= 1e-7:
                continue
            q = min(excess, max(excess * dt / tau, 1e-5), st["q_max"] * dt)
            hx, hy = (
                ax[0],
                ax[1],
            )  # lowest rim point: towards the opening axis's horizontal projection, 5 mm further out
            hn = math.hypot(hx, hy)
            if hn < 1e-6:
                pp = c["pos"]
            else:
                e = (st["r"] + 0.005) / hn
                pp = [c["pos"][0] + hx * e * ax[2], c["pos"][1] + hy * e * ax[2], c["pos"][2] - (st["r"] + 0.005) * hn]
            temp = self.heat.temp(n)
            self.remove(n, q)
            c["out_l"] += q
            c["pouring"] = True
            self.stream(pp, q, temp, source=n)

    def step(self, t, dt):
        s = self.s
        self._advance_containers(dt, self.p["tau"])
        # Recheck moving supports at 10 Hz even after the stream has stopped.
        if s["patches"] and int((t + 1e-9) * 10) != int((t - dt + 1e-9) * 10):
            for patch in tuple(s["patches"]):
                if "gid" not in patch and patch["z"] >= self.p["floor_z"] and patch["l"] > 0:
                    self._drain_edge(patch)
        ev = self.p["evap_l_per_m2_h"]
        if self._g is not None:
            self._grid_step(dt, ev)
        if ev > 0 and s["patches"]:
            for q in s["patches"]:
                if "gid" in q:
                    continue
                l0 = q["l"]
                q["l"] -= ev * math.pi * q["r"] ** 2 * dt / 3600.0
                q["r"] = self._remaining_radius(q)
                f = max(q["l"], 0.0) / l0 if l0 > 0 else 0.0
                for k in q["mix"]:
                    q["mix"][k] *= f
            s["patches"][:] = [q for q in s["patches"] if "gid" in q or q["l"] > 1e-6]
        if self._mb:
            self.sync_mass()

    def shapes(self):
        """What of the liquid a camera can see, as simple shapes in world coordinates (metres). Read-only: nothing in the field changes,
        and the list follows from the field's state alone, so equal states give equal pictures.
            body    the liquid in a container: a cylinder in its cavity, standing on the cavity's bottom, as high as the upright level
                    (the same simplification as the liquid's mass: a tilted surface is not drawn slanted). `target` is the visual target
                    the container's behaviour sends its level to: an asset that has a water surface of its own there draws it itself
            patch   a supported film, with horizontal grid spans for floor water
            stream  liquid being poured: from the lowest point of the rim straight down to where it lands"""
        out, R = [], lambda v: [round(float(x), 4) for x in v]

        def cavity(n, owner=self):
            st = owner.static[n]
            g = st.get("cav") or {}
            return float(g.get("r", st["r"])), float(g.get("h", st["h"])), float(g.get("top", 0.0))

        def level(n, owner=self):
            r, h, top = cavity(n, owner)
            return min(owner.s["c"][n]["V"] * 1e-3 / (math.pi * r * r), h)

        for n, c in self.s["c"].items():
            st = self.static[n]
            if c["pos"] is None or st["drain"]:
                continue
            p, a = c["pos"], c["axis"]
            r, h, top = cavity(n)
            if c["V"] > 1e-6:
                lvl = level(n)
                # A positive fill can round to zero in a wide sink. Keep the
                # thin surface valid so the visual channel remains bound.
                visible_height = round(lvl, 4) or float(lvl)
                k = top + h - lvl / 2
                beh = getattr(self.world, "behaviors", {}).get(n) if self.world is not None else None
                out.append(
                    dict(
                        shape="body",
                        name=n,
                        kind=c["kind"],
                        center=R([p[i] - a[i] * k for i in range(3)]),
                        axis=R(a),
                        radius=round(r, 4),
                        height=visible_height,
                        target=(getattr(beh, "_bind", {}).get("level") or f"{n}.level") if beh is not None else None,
                    )
                )
            if c["pouring"]:
                hn = math.hypot(a[0], a[1])
                e = (st["r"] + 0.005) / hn if hn >= 1e-6 else 0.0
                pp = (
                    [p[0] + a[0] * e * a[2], p[1] + a[1] * e * a[2], p[2] - (st["r"] + 0.005) * hn]
                    if hn >= 1e-6
                    else list(p)
                )
                target = max(self.receivers(pp, source=n), key=lambda row: row[2], default=None)
                if target is not None:
                    owner, best, bz = target
                    z = bz if owner.static[best]["basin"] else owner._impact_z(best, bz)
                else:
                    z = self.world.raycast_down(pp, exclude=st["body"])[0] if self.world is not None else 0.0
                if pp[2] - z > 0.002:
                    out.append(dict(shape="stream", name=n, kind=c["kind"], top=R(pp), z=round(float(z), 4)))
        for n, j in sorted(
            getattr(self, "jets", {}).items()
        ):  # running taps and showers (Faucet fx=True): drawn by water_fx
            top, into = j["top"], j.get("into")
            owner = next((f for f in (self, *self._pour_peers) if into in f.s["c"]), None)
            if owner is not None and owner.s["c"][into]["pos"] is not None:
                receiver = owner.s["c"][into]
                z = owner._impact_z(into, receiver["pos"][2])
                onto = "water" if receiver["V"] > 1e-5 else "solid"
            else:
                z, onto = (self.world.raycast_down(top)[0] if self.world is not None else 0.0), "solid"
            out.append(
                dict(
                    shape="jet",
                    name=n,
                    kind="water",
                    top=R(top),
                    z=round(float(z), 4),
                    rate_lps=round(float(j["rate_lps"]), 5),
                    onto=onto,
                    pattern=j.get("pattern", "laminar"),
                    radius=round(float(j.get("radius", 0.011)), 4),
                )
            )
        spans = self._floor_spans() if getattr(self, "_g", None) is not None else {}
        for q in self.s["patches"]:
            if q["r"] > 0.002:
                if "gid" in q and q["gid"] not in spans:
                    continue
                out.append(
                    dict(
                        shape="patch",
                        kind=max(q["mix"], key=q["mix"].get) if q["mix"] else "water",
                        center=R([q["x"], q["y"], q["z"]]),
                        radius=round(q["r"], 4),
                    )
                )
                if "gid" in q:
                    out[-1].update(spans=spans[q["gid"]], dx=self._g.dx)
        return out

    def _floor_spans(self):
        """Row runs [left, right, bottom, height] in world metres. Never
        bridge dry cells, barriers, or different support elevations."""
        import numpy as np

        g = self._g
        mask = (g.h > g.wet_eps) & (g.lab > 0)
        if not mask.any():
            return {}
        labels = np.where(mask, g.lab, 0)
        height = np.where(mask, np.round(g.z, 4), 0.0)
        j, i = np.nonzero(
            (np.diff(labels, axis=1, prepend=0, append=0) != 0)
            | (np.diff(height, axis=1, prepend=0.0, append=0.0) != 0)
        )
        spans = {}
        for row, left, right in zip(j, i, i[1:]):
            if left < g.nx and (gid := int(labels[row, left])):
                spans.setdefault(gid, []).append(
                    [
                        round(float(x), 5)
                        for x in (g.x0 + left * g.dx, g.x0 + right * g.dx, g.y0 + row * g.dx, height[row, left])
                    ]
                )
        return spans

    def schema(self):
        return dict(
            spilled_l=Obs("float", "L", "total water spilled so far"),
            n_patches=Obs("int", "", "number of wet patches"),
            floor_wet=Obs("bool", "", "whether the floor has a wet patch (slip risk)"),
            floor_wet_m2=Obs(
                "float",
                "m²",
                "total area of wet patches on the floor (grid: standing-film area; water held in rugs does not count)",
            ),
            patches=Obs(
                "list",
                "",
                "each wet patch: x, y, z (m), surface (body it lies on), l (L), r (m), mix ({kind: L}), "
                "attrs ({attribute: number})",
            ),
        )

    def observables(self):
        fp = self.floor_patches()
        return dict(
            spilled_l=self.s["spilled_l"],
            n_patches=len(self.s["patches"]),
            floor_wet=any(q["a"] > 0 if "gid" in q else True for q in fp),
            floor_wet_m2=sum(q["a"] if "gid" in q else math.pi * q["r"] ** 2 for q in fp),
            patches=copy.deepcopy(self.s["patches"]),
        )

    # ---------------- floor grid (grid=True) ----------------
    def _grid_kw(self):
        p = self.p
        return dict(
            dx_big=p["grid_dx_big"], big_m2=p["grid_big_m2"], dmin_dt=p["grid_dmin_dt"], overrides=p["grid_surfaces"]
        )

    def _grid_attach(self):
        from robocare.physics import wet

        if self.p["wet_friction"]:
            wet.attach(self.world.data, self._g)

    def _grid_spill(self, pos, z, surf, liters, mix, attrs, kind):
        """Put a floor spill into the grid (created / grown as needed) and book it on the grid patch under it. False when the grid
        cannot take it (no open cell within 35 cm, window limit): the caller then keeps a confined patch."""
        from .liquid_grid import SpillGrid

        x, y = float(pos[0]), float(pos[1])
        g = self._g
        half = min(0.75, max(0.25, 1.3 * math.sqrt(liters * 1e-3 / (math.pi * 1.85e-3)) + 0.1))
        if g is None:
            w = self.world
            m, d = w.model, w.data
            import mujoco
            import numpy as np

            # floor level: the highest horizontal collision plane at or below the hit (a spill landing on a rug or mat), else the hit
            planes = [
                float(d.geom_xpos[gg, 2])
                for gg in np.flatnonzero(
                    (m.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE))
                    & ((m.geom_contype != 0) | (m.geom_conaffinity != 0))
                )
                if d.geom_xmat[gg, 8] > 0.999 and z - self.p["floor_z"] < float(d.geom_xpos[gg, 2]) <= z + 1e-6
            ]
            zf = max(planes) if planes else float(z)
            g = self._g = SpillGrid(m, d, x, y, zf, half=half, dx=self.p["grid_dx"], **self._grid_kw())
            self.s.setdefault("gid_n", 0)
            self._grid_attach()
        elif not g.covers(x, y, 0.05):
            if not g.grow(x - half, y - half, x + half, y + half):
                return False
        r = min(
            0.05, max(0.01, math.sqrt(liters * 1e-3 / (math.pi * 0.05)))
        )  # a column at most 5 cm high (a mug's footprint for 200 mL)
        got = g.dump(x, y, liters, r)
        if got is None:
            # A downward ray can finish inside a pedestal's blocked footprint.
            # Route the runoff to the nearest exposed floor cell instead of
            # silently switching to an unlimited disc underneath the furniture.
            if not g.covers(x, y, 0.35):
                g.grow(x - 0.36, y - 0.36, x + 0.36, y + 0.36)
            cell = g.open_near(x, y, reach=0.35)
            if cell is None:
                return False
            j, i = cell
            x, y = g.x0 + (i + 0.5) * g.dx, g.y0 + (j + 0.5) * g.dx
            got = g.dump(x, y, liters, r)
            if got is None:
                return False
        W, msk = got
        lab = g.lab[W]
        old = lab[msk]
        old = old[old > 0]
        q = None
        if len(old):
            import numpy as np

            want = int(np.bincount(old).argmax())
            q = next((p for p in self.s["patches"] if p.get("gid") == want), None)
        if q is None:
            self.s["gid_n"] = self.s.get("gid_n", 0) + 1
            q = dict(
                x=x,
                y=y,
                z=float(g.zf),
                surface=surf,
                l=0.0,
                r=0.0,
                mix={},
                attrs={},
                gid=self.s["gid_n"],
                a=0.0,
                a_wet=0.0,
                ab_l=0.0,
            )
            self.s["patches"].append(q)
        self._blend(q["mix"], q["attrs"], q["l"], liters, kind, mix, attrs)
        q["l"] += liters
        if q["r"] <= 0.0:
            q["a_wet"] = float(msk.sum()) * g.dx**2
            q["r"] = math.sqrt(q["a_wet"] / math.pi)
            q["a"] = q["a_wet"] if g.mat[W][msk].min() != 5 else 0.0
        lab[msk] = q["gid"]
        g._refresh()
        self._gdirty = True
        return True

    def _grid_step(self, dt, ev):
        g = self._g
        self._gacc += dt
        if self._gacc < self.p["grid_update_s"] - 1e-9:
            return
        acc, self._gacc = self._gacc, 0.0
        need = g.edge_need()
        if need is not None:
            g.grow(*need)
        n = g.step(acc)
        if ev > 0:
            n += g.evaporate(ev * 1e-3 / 3600.0, acc) > 0
        if n or self._gdirty:
            self._grid_summarise()
            g._refresh()
            self._gdirty = False

    def _grid_summarise(self):
        """Rebuild the grid patches from the connected wet regions. A region keeps the dict (and gid) of the old patch that gave it most
        of its water; its mix / attrs are the volume-weighted blend of the old patches whose cells it covers."""
        import numpy as np

        g = self._g
        pl = self.s["patches"]
        old = {q["gid"]: q for q in pl if "gid" in q}
        lab, n = g.components()
        if n == 0:
            g.lab[:] = 0
            pl[:] = [q for q in pl if "gid" not in q]
            return
        W = g._w()
        from .liquid_grid import _region_stats

        total, hit, overlap = _region_stats(
            lab, n, g.h, g.ab, g.cap, g.z, g.sg, g.lab, g.x0, g.y0, g.dx, g.min_film, g.wet_eps, tuple(g.bbox)
        )
        vol, cx, cy, cz, film, wet, abl = total
        dx2 = g.dx * g.dx
        m = g.model
        surf = {c: (m.body(int(m.geom_bodyid[int(s)])).name if s >= 0 else "world") for c, s in enumerate(hit) if c}
        pair = {}
        # Preserve the original ascending gid order on equal contributions.
        for (label, gid), weight in sorted(overlap):
            pair.setdefault(label, {})[gid] = weight
        tot_mix, tot_l = {}, 0.0
        for q in old.values():
            for kk, vv in q["mix"].items():
                tot_mix[kk] = tot_mix.get(kk, 0.0) + vv
            tot_l += q["l"]
        claimed, newq, gid_of = set(), {}, np.zeros(n + 1, np.int32)
        for c in sorted(range(1, n + 1), key=lambda c: -vol[c]):
            src = pair.get(c, {})
            ws = sum(src.values())
            mixf, attrs = {}, {}
            if ws > 0:
                for gid, ww in src.items():
                    q = old.get(gid)
                    if q is None or q["l"] <= 0:
                        continue
                    for kk, vv in q["mix"].items():
                        mixf[kk] = mixf.get(kk, 0.0) + ww / ws * vv / q["l"]
                    for kk, vv in q["attrs"].items():
                        attrs[kk] = attrs.get(kk, 0.0) + ww / ws * vv
            if not mixf:
                mixf = {kk: vv / tot_l for kk, vv in tot_mix.items()} if tot_l > 0 else {"water": 1.0}
            own = [gid for gid, _ in sorted(src.items(), key=lambda t: -t[1]) if gid in old and gid not in claimed]
            if own:
                q = old[own[0]]
                claimed.add(own[0])
            else:
                self.s["gid_n"] = self.s.get("gid_n", 0) + 1
                q = dict(gid=self.s["gid_n"])
                newq[c] = q
            l = float(vol[c]) * dx2 * 1e3
            tot = sum(mixf.values())
            q.update(
                x=float(cx[c]),
                y=float(cy[c]),
                z=float(cz[c]),
                surface=surf.get(c, q.get("surface", "world")),
                l=l,
                r=math.sqrt(float(wet[c]) / math.pi),
                mix={kk: l * vv / tot for kk, vv in mixf.items()} if tot > 0 else {"water": l},
                attrs=attrs,
                a=float(film[c]),
                a_wet=float(wet[c]),
                ab_l=float(abl[c]),
            )
            gid_of[c] = q["gid"]
        g.lab[:] = 0
        g.lab[W] = gid_of[lab[W]]
        pl[:] = [q for q in pl if "gid" not in q or q["gid"] in claimed] + [newq[c] for c in sorted(newq)]

    def _grid_wet_at(self, p, margin):
        g = self._g
        if g.bbox is None or (len(p) >= 3 and abs(p[2] - g.zf) >= 0.15):
            return None
        import numpy as np

        j, i = g.cell(p[0], p[1])
        k = int(math.ceil(margin / g.dx))
        j0, j1, i0, i1 = max(0, j - k), min(g.ny, j + k + 1), max(0, i - k), min(g.nx, i + k + 1)
        if j1 <= j0 or i1 <= i0:
            return None
        sub = g.lab[j0:j1, i0:i1]
        Y, X = np.mgrid[j0:j1, i0:i1]
        cx, cy = g.x0 + (X + 0.5) * g.dx, g.y0 + (Y + 0.5) * g.dx
        near = (cx - p[0]) ** 2 + (cy - p[1]) ** 2 <= (margin + 0.5 * g.dx) ** 2 if margin > 0 else (X == i) & (Y == j)
        wet = (g.h[j0:j1, i0:i1] > g.wet_eps) | (g.ab[j0:j1, i0:i1] > g.wet_eps)
        hit = sub[near & wet & (sub > 0)]
        if not len(hit):
            return None
        gid = int(hit[0])
        return next((q for q in self.s["patches"] if q.get("gid") == gid), None)

    def _grid_restore(self, gs, acc):
        from robocare.physics import wet

        if self._g is not None and self.world is not None:
            wet.detach(self.world.data, self._g)
        if gs is None:
            self._g, self._gacc = None, 0.0
            return
        from .liquid_grid import SpillGrid

        self._g = SpillGrid.from_state(self.world.model, self.world.data, gs, **self._grid_kw())
        self._gacc = float(acc)
        self._grid_attach()

    def grid_wall(self, segments, half_width=0.0):
        """A temporary obstacle in the floor grid (a squeegee blade resting on the floor): the cells within max(half_width, dx/2) of the
        segments [((x0, y0), (x1, y1)), ...] stop passing water until the next call; grid_wall(()) removes it. Water already in those
        cells stays there. Not part of the snapshot (the caller sets it again on its next sample)."""
        import numpy as np

        g = self._g
        if g is None:
            return 0
        old = getattr(g, "_wall", None)
        if old is not None and old.shape == g.open.shape:  # (a grown / coarsened window has rebuilt open already)
            g.open[old] = g.mat[old] > 0
        g._wall = None
        if not segments:
            return 0
        jj, ii = np.mgrid[0 : g.ny, 0 : g.nx]
        P = np.stack([g.x0 + (ii + 0.5) * g.dx, g.y0 + (jj + 0.5) * g.dx], -1)
        w = np.zeros((g.ny, g.nx), bool)
        r = max(float(half_width), 0.5 * g.dx)
        for a, b in segments:
            a, b = np.asarray(a, float), np.asarray(b, float)
            v = b - a
            t = np.clip(((P - a) @ v) / max(float(v @ v), 1e-12), 0.0, 1.0)
            w |= np.linalg.norm(P - (a + t[..., None] * v), axis=-1) <= r
        w &= g.open
        g.open[w] = False
        g._wall = w
        g.asleep = False if g.bbox is not None else g.asleep
        return int(w.sum())


class LightField(Field):
    """Light: one illuminance scalar per zone (lux) = Σ lamp contribution × brightness + outdoor illuminance × Σ window daylight factor ×
    transmission.
    Outdoor illuminance E_out = e_noon · max(0, sin(π (h − sunrise)/(sunset − sunrise))), h the clock's hour.
    Curtains lower the transmission from 1 to t_closed: transmission = t_closed + (1 − t_closed)·open fraction. Illuminance below
    dark_lux counts as "dark"."""

    every_s = 0.1
    defaults = dict(zones=["room"], windows={}, e_noon=20000.0, sunrise=6.5, sunset=17.5, dark_lux=50.0, t_closed=0.05)

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.lamps, self.apert = {}, {}  # lamps: {name: {zone: lux}}; apertures: {name: {zone: daylight factor}}
        self.s.update(level={}, open={}, lux={z: 0.0 for z in self.p["zones"]})
        for n, g in self.p["windows"].items():
            self.add_aperture(n, g)
        self.clock = None

    def _zones(self, d, who):
        bad = set(d) - set(self.p["zones"])
        if bad:
            raise BindingError(f"{who}: the light field has no zones {sorted(bad)}; existing: {self.p['zones']}")
        return dict(d)

    def add_lamp(self, name, zones):
        self.lamps[name] = self._zones(zones, f"lamp {name}")
        self.s["level"][name] = 0.0

    def add_aperture(self, name, zones, open=1.0):
        self.apert[name] = self._zones(zones, f"aperture {name}")
        self.s["open"][name] = float(open)

    def set_level(self, name, level):
        self.s["level"][name] = float(level)

    def set_open(self, name, frac):
        self.s["open"][name] = min(max(float(frac), 0.0), 1.0)

    def outdoor(self):
        h = self.clock.seconds() / 3600.0
        a, b = self.p["sunrise"], self.p["sunset"]
        return self.p["e_noon"] * max(0.0, math.sin(math.pi * (h - a) / (b - a))) if a < h < b else 0.0

    def lux(self, zone):
        return self.s["lux"][zone]

    def step(self, t, dt):
        s, tc = self.s, self.p["t_closed"]
        e = self.outdoor()
        for z in s["lux"]:
            v = sum(g.get(z, 0.0) * s["level"][n] for n, g in self.lamps.items())
            v += e * sum(g.get(z, 0.0) * (tc + (1 - tc) * s["open"][n]) for n, g in self.apert.items())
            s["lux"][z] = v

    def schema(self):
        out = dict(outdoor_lux=Obs("float", "lux", "outdoor illuminance"))
        for z in self.p["zones"]:
            out[f"{z}.lux"] = Obs("float", "lux", "illuminance of this zone")
            out[f"{z}.dark"] = Obs("bool", "", "illuminance below dark_lux (hard to see, easy to trip)")
        return out

    def observables(self):
        out = dict(outdoor_lux=self.outdoor())
        for z, v in self.s["lux"].items():
            out[f"{z}.lux"] = v
            out[f"{z}.dark"] = v < self.p["dark_lux"]
        return out


class SoundField(Field):
    """Sound events (no audio is played): a behaviour emits what a person in the room would hear, such as an appliance clicking on,
    a kettle clicking off or a call bell ringing. Each event has its source (the emitting behaviour), its kind, the position it comes
    from (or none), the simulation time and its loudness in dB(A) at 1 m.
    Every event is kept for keep_s seconds. The newest event of each source and kind stays for last_s, longer than the longest wait,
    so a repeating alarm cannot push out a sound made once. At most max_events are kept. seq numbers them and never repeats.
    - The recorder and the robot have separate cursors. Each event is available to the video caption stream.
    - The robot gets the events that are new since its previous tool call as sound_events, beside the call's result."""

    every_s = 0.05
    defaults = dict(keep_s=30.0, last_s=700.0, max_events=256)

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s.update(ev=[], n=0)

    def emit(self, source, kind, position=None, time=None, loudness_db=60.0, reminder=False):
        """Records one sound event; time defaults to the current simulation time. Returns its seq. A reminder is repeated by its
        source for as long as it matters, so it never outlives keep_s."""
        s = self.s
        s["n"] += 1
        t = float(self.world.data.time) if time is None else float(time)
        s["ev"].append(
            dict(
                seq=s["n"],
                t=round(t, 4),
                source=str(source),
                kind=str(kind),
                pos=None if position is None else [round(float(x), 4) for x in position],
                loudness_db=float(loudness_db),
                **(dict(reminder=True) if reminder else {}),
            )
        )
        if len(s["ev"]) > int(self.p["max_events"]):
            later, drop = set(), 0
            for i in range(len(s["ev"]) - 1, -1, -1):
                key = s["ev"][i]["source"], s["ev"][i]["kind"]
                if key in later:
                    drop = i  # the oldest repeated event, or the oldest of all
                later.add(key)
            del s["ev"][drop]
        return s["n"]

    @staticmethod
    def _event_copy(event):
        pos = event["pos"]
        return dict(event, pos=pos.copy() if pos is not None else None)

    def events(self, since=None, after_seq=None, kind=None, source=None):
        """The kept events (copies, oldest first): at or after time since, with seq above after_seq, of that kind / source (a name or
        a list of names). None means no condition."""
        kinds = None if kind is None else ({kind} if isinstance(kind, str) else set(kind))
        srcs = None if source is None else ({source} if isinstance(source, str) else set(source))
        return [
            self._event_copy(e)
            for e in self.s["ev"]
            if (since is None or e["t"] >= since - 1e-9)
            and (after_seq is None or e["seq"] > after_seq)
            and (kinds is None or e["kind"] in kinds)
            and (srcs is None or e["source"] in srcs)
        ]

    def step(self, t, dt):
        ev = self.s["ev"]
        cut = t - float(self.p["keep_s"])
        if ev and ev[0]["t"] < cut:
            last, kept, later = t - float(self.p["last_s"]), [], set()
            for e in reversed(ev):
                key = e["source"], e["kind"]
                if e["t"] >= cut or (e["t"] >= last and key not in later and not e.get("reminder")):
                    kept.append(e)
                later.add(key)
            self.s["ev"] = kept[::-1]

    def schema(self):
        return dict(
            count=Obs("int", "events", "sound events emitted since the start"),
            last_seq=Obs("int", "", "seq of the newest event, 0 before the first"),
            events=Obs("list", "", "the kept events, oldest first: {seq, t, source, kind, pos, loudness_db}"),
        )

    def observables(self):
        ev = self.s["ev"]
        return dict(count=self.s["n"], last_seq=self.s["n"], events=[self._event_copy(e) for e in ev])


ORDER = (
    ("clock", ClockField),
    ("signal", SignalField),
    ("heat", HeatField),
    ("liquid", LiquidField),
    ("light", LightField),
    ("sound", SoundField),
)


def make(cfg, world):
    unknown = set(cfg) - {n for n, _ in ORDER}
    if unknown:
        raise BindingError(f"no fields {sorted(unknown)}; existing: {[n for n, _ in ORDER]}")
    out = {}
    for n, cls in ORDER:
        out[n] = cls(cfg.get(n, {}), world)
    out["liquid"].heat = out["heat"]
    out["light"].clock = out["clock"]
    return out
