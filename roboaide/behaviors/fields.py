"""Shared "fields": the generic layer that carries cause and effect between behaviours. Behaviours are not hard-wired to each other;
they only read and write fields.

  clock   one clock shared by the whole scene
  signal  one-shot signals such as a remote control (infrared), delivered on the next step
  power   electricity: source -> socket -> appliance, checked level by level for power, trips on overload
  heat    heat: a network of first-order thermal nodes (water, cups, room air, outdoors)
  liquid  liquid: one scalar volume per container, poured out by tilt; what is spilled becomes a wet patch
  light   light: one illuminance scalar per zone, from lamps and daylight, affected by curtains

All state of a field lives in self.s and can be snapshotted/restored; public state quantities are read as '@field.key'. The models
are small, deterministic and free of random numbers.
"""
import copy
import math

from .core import Obs, BindingError


class Field:
    every = 1
    defaults = {}

    def __init__(self, cfg, world):
        unknown = set(cfg) - set(self.defaults)
        if unknown:
            raise BindingError(f"field {type(self).__name__} has no config items {sorted(unknown)}; available: {sorted(self.defaults)}")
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
        return dict(seconds_of_day=Obs("float", "s", "seconds of the day"), time_text=Obs("str", "HH:MM", "the current time of day"))

    def observables(self):
        s = self.seconds()
        return dict(seconds_of_day=s, time_text=hhmm(s))


class SignalField(Field):
    """One-shot signals (infrared remote): a signal emitted can be received once on the next physics step and is cleared on the step
    after that. The receiver decides by distance and by the angle to the emitter's direction whether it gets the signal; occlusion is
    not modelled."""

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s.update(now=[], prev=[])

    def emit(self, channel, code, pos=None, direction=None, sender=""):
        self.s["now"].append([channel, code, None if pos is None else [float(x) for x in pos],
                              None if direction is None else [float(x) for x in direction], sender])

    def receive(self, channel, pos=None, half_angle_deg=35.0, max_range=8.0):
        """Return the codes delivered this step on the matching channel and aimed at pos. If the emitter or the receiver has no pose,
        aiming is not checked."""
        out = []
        for ch, code, p, d, _ in self.s["prev"]:
            if ch != channel:
                continue
            if p is not None and pos is not None:
                v = [pos[0] - p[0], pos[1] - p[1], pos[2] - p[2]]
                dist = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
                if dist > max_range:
                    continue
                if d is not None and dist > 1e-6 and (v[0] * d[0] + v[1] * d[1] + v[2] * d[2]) / dist < math.cos(math.radians(half_angle_deg)):
                    continue
            out.append(code)
        return out

    def step(self, t, dt):
        s = self.s
        if s["now"] or s["prev"]:
            s["prev"], s["now"] = s["now"], []


class PowerField(Field):
    """Electricity: nodes form a tree (main supply -> socket -> appliance; a power strip can branch further). A node is powered when it
    is switched on, not tripped and its parent is powered.
    Each node that can supply others has a rating max_w; it trips when the load below it exceeds that (and stays off until reset).
    Unit W."""
    every = 25
    defaults = dict(sources={"mains": {"max_w": 8000.0}})

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s["n"] = {}                       # node name -> [parent, on, power W, rating W or None, tripped]
        for n, c in self.p["sources"].items():
            self.add(n, parent=c.get("parent"), on=c.get("live", True), max_w=c.get("max_w", 2500.0), root=c.get("parent") is None)

    def add(self, name, parent=None, on=True, max_w=None, root=False):
        """Register a node. parent=None with root=False means unplugged. A node with max_w can supply other nodes."""
        if name in self.s["n"]:
            raise BindingError(f"the power field already has a node {name!r}")
        if parent is not None and not root and parent not in self.s["n"]:
            raise BindingError(f"the power field has no node {parent!r} ({name!r} connects to it); existing: {sorted(self.s['n'])}. "
                               f"A socket's behaviour must come before the appliances that use it")
        self.s["n"][name] = [("" if root else parent), bool(on), 0.0, max_w, False]

    def _need(self, name):
        if name not in self.s["n"]:
            raise BindingError(f"the power field has no node {name!r}; existing: {sorted(self.s['n'])}")
        return self.s["n"][name]

    def connect(self, name, parent):
        """Plug in (parent=None unplugs)."""
        if parent is not None:
            self._need(parent)
        self._need(name)[0] = parent

    def set_on(self, name, on):
        self._need(name)[1] = bool(on)

    def set_draw(self, name, watts):
        self.s["n"][name][2] = float(watts)

    def reset(self, name):
        self._need(name)[4] = False

    def parent(self, name):
        return self.s["n"][name][0] or None

    def powered(self, name):
        n = self.s["n"]
        for _ in range(12):
            node = n.get(name)
            if node is None or not node[1] or node[4]:
                return False
            if node[0] == "":
                return True
            name = node[0]
        return False

    def load(self, name):
        """Total power of all powered loads below this node (W)."""
        n = self.s["n"]
        tot = 0.0
        for k, node in n.items():
            if node[2] > 0 and self.powered(k):
                p = k
                for _ in range(12):
                    if p == name:
                        tot += node[2]
                        break
                    p = n[p][0] if p in n else None
                    if not p:
                        break
        return tot

    def step(self, t, dt):
        for k, node in self.s["n"].items():
            if node[3] is not None and not node[4] and self.load(k) > node[3]:
                node[4] = True

    def schema(self):
        out = {}
        for k, node in self.s["n"].items():
            out[f"{k}.powered"] = Obs("bool", "", "whether this node is powered now")
            if node[3] is not None:
                out[f"{k}.load_w"] = Obs("float", "W", "power of the load it carries")
                out[f"{k}.tripped"] = Obs("bool", "", "whether it tripped on overload")
        return out

    def observables(self):
        out = {}
        for k, node in self.s["n"].items():
            out[f"{k}.powered"] = self.powered(k)
            if node[3] is not None:
                out[f"{k}.load_w"] = self.load(k)
                out[f"{k}.tripped"] = node[4]
        return out


WATER_C = 4186.0          # specific heat of water J/(kg·K), with 1 L = 1 kg
BOIL_J_PER_L = 2.26e6     # heat of vaporisation J/kg


class HeatField(Field):
    """Heat: node i has temperature T_i (°C), heat capacity C_i (J/K), input power P_i (W); nodes are linked by conductances G_ij (W/K):
        C_i dT_i/dt = P_i + Σ_j G_ij (T_j − T_i)
    Fixed-temperature nodes (outdoors, building) are not updated. Every `every` steps the update uses the exponential form (stable for
    any step size):
        T_eq = (P_i + Σ G_ij T_j) / Σ G_ij ;  T_i ← T_eq + (T_i − T_eq)·exp(−Δt·ΣG_ij / C_i)
    A node with a maximum temperature t_max (water, 100 °C) puts heat beyond it into boiled_j, which the liquid field converts into
    evaporated water.
    "Heating surfaces" (hot plate, cup warmer): a cylindrical region whose power is shared equally among the nodes whose bottom lies
    inside it."""
    every = 25
    defaults = dict(nodes={"building": {"temp": 22.0, "fixed": True}, "outdoor": {"temp": 8.0, "fixed": True},
                           "room_air": {"temp": 22.0, "capacity": 4.0e5}},
                    links=[["room_air", "building", 100.0]], ambient="room_air")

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
        self.s["P"][f"{name}|{source}"] = float(watts)

    def set_capacity(self, name, c):
        self.s["C"][name] = max(float(c), 1e-3)

    def set_pos(self, name, pos):
        self.s["pos"][name] = [float(pos[0]), float(pos[1]), float(pos[2])]

    def set_surface(self, name, pos, radius, height, watts):
        self.s["surf"][name] = [float(pos[0]), float(pos[1]), float(pos[2]), float(radius), float(height), float(watts)]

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
        for x, y, z, r, h, w in s["surf"].values():
            if w > 0:
                hits = [n for n, p in s["pos"].items() if (p[0] - x) ** 2 + (p[1] - y) ** 2 < r * r and -0.02 <= p[2] - z <= h]
                for n in hits:
                    extra[n] = extra.get(n, 0.0) + w / len(hits)
        new = {}
        for n, Tn in T.items():
            if n in self.fixed:
                continue
            num, G = extra.get(n, 0.0), 0.0
            for o, g in self._adj.get(n, ()):
                G += g
                num += g * T[o]
            if G > 0:
                teq = num / G
                Tn = teq + (Tn - teq) * math.exp(-dt * G / C[n])
            else:
                Tn += num * dt / C[n]
            tm = self.tmax.get(n)
            if tm is not None and Tn > tm:
                s["boiled"][n] += (Tn - tm) * C[n]
                Tn = tm
            new[n] = Tn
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
    "tea": 1000.0,         # tea has under 0.5% dissolved solids, estimate
    "coffee": 1000.0,      # estimate
    "milk": 1030.0,        # whole milk at 20 °C 1027–1033 (common food engineering handbook value)
    "soy_milk": 1020.0,    # estimate
    "juice": 1045.0,       # orange juice about 11 °Brix, matching a sucrose solution of 1.044
    "soup": 1010.0,        # clear soup, estimate
    "congee": 1050.0,      # rice porridge, estimate
    "urine": 1015.0,       # normal range of urine specific gravity 1.005–1.030, middle value
    "soap": 1030.0,        # hand soap, specific gravity 1.01–1.05 on common product safety data sheets, estimate
    "lotion": 980.0,       # hand lotion (oil-in-water emulsion), estimate
    "detergent": 1030.0,   # dishwashing liquid, estimate
    "oil": 920.0,          # vegetable cooking oil at 20 °C 910–930
    "vinegar": 1010.0,     # estimate
    "soy_sauce": 1150.0,   # soy sauce 1.1–1.2, estimate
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
    surface merge. Patches stay (evap sets the evaporation rate) and can be queried with wet_at.
    Contents: every container and patch carries mix ({kind: litres}, summing to the volume) and attrs ({attribute: number}, a volume
    weighted mean, such as steep_s of tea); pouring, stream, overflow and spilling carry the contents along in proportion. kind is the
    largest component of mix (it keeps its last value once the container is empty)."""
    every = 5
    defaults = dict(tau=0.15, film=0.0015, evap_l_per_m2_h=0.0, max_drop=1.2, floor_z=0.05, mass=True, wake_kg=0.05, density={})

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.s.update(c={}, patches=[], spilled_l=0.0, mw={})
        self.heat = None                       # connected in make()
        self.static = {}
        self.rho = {**DENSITY, **self.p["density"]}
        self._mb = {}                          # bodies holding liquid: {body name: dict(bid, writer, names, orig, key)}, see _mass_register

    # ---------------- weight of the liquid ----------------
    def liquid_kg(self, name):
        """Mass of the liquid in a container (kg): volume of each component × density."""
        c = self.s["c"][name]
        if c["V"] <= 0:
            return 0.0
        if not c["mix"]:
            return c["V"] * self.rho.get(c["kind"], 1000.0) * 1e-3
        rho = self.rho
        return sum(v * rho.get(k, 1000.0) for k, v in c["mix"].items()) * 1e-3

    def _mass_register(self, name, cavity):
        """Called when a container is registered: find the body its opening frame is attached to and the cavity's position in body
        coordinates; from then on the liquid's mass is added to that body.
        Requires the container name to be the behaviour name and the behaviour to bind opening (LiquidContainer and its subclasses do);
        bodies fixed to the world and drains get no mass.
        The cavity geometry comes from the behaviour's liquid_cavity() (body radius, inner height and neck height of a narrow-necked
        bottle); without that method the registered radius / height are used."""
        w = self.world
        if not self.p["mass"] or w is None or self.static[name]["drain"]:
            return
        beh = getattr(w, "behaviors", {}).get(name)
        if beh is None or "opening" not in getattr(beh, "_bind", {}):
            return
        import numpy as np
        m, d = w.model, w.data
        f, bid = w._frame(beh._bind["opening"], f"liquid field container {name}")
        if bid == 0 or m.body_weldid[bid] == 0:
            return
        pos, R = f()
        xm = d.xmat[bid].reshape(3, 3)
        cav = beh.liquid_cavity() if hasattr(beh, "liquid_cavity") else {}
        st = self.static[name]
        st["cav"] = dict(p=xm.T @ (np.asarray(pos, float) - d.xpos[bid]), a=xm.T @ np.asarray(R, float)[:, 2],
                         r=float(cav.get("radius", st["r"])), h=float(cav.get("height", st["h"])), top=float(cav.get("top", 0.0)))
        body = m.body(bid).name
        e = self._mb.get(body)
        if e is None:
            import mujoco
            R0 = np.zeros(9)
            mujoco.mju_quat2Mat(R0, m.body_iquat[bid])
            R0 = R0.reshape(3, 3)
            e = self._mb[body] = dict(bid=bid, writer=w.writer("body_inertial", body, "liquid field", "mass"), names=[], key=None, simple=w.body_simple(body),
                                      orig=(float(m.body_mass[bid]), m.body_ipos[bid].copy(), R0 @ np.diag(m.body_inertia[bid]) @ R0.T),
                                      ifr=(m.body_iquat[bid].copy(), R0))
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
        import numpy as np, mujoco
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
        pa = lambda mm, dd: mm * (float(dd @ dd) * np.eye(3) - np.outer(dd, dd))        # parallel axis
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

    def sync_mass(self, force=False, wake=True):
        """For containers whose liquid amount or contents changed, write the mass to the body. Called at the end of each field step and
        after commands that change liquid amounts.
        With sleep on: an awake body needs nothing more; a sleeping one is woken only when its liquid mass differs from that at its last
        awake moment by wake_kg or more (waking wakes the whole room, and pouring changes it every 10 ms, so it cannot wake every time)."""
        w = self.world
        for body, e in self._mb.items():
            cs = self.s["c"]
            if not force and e["key"] == tuple((cs[n]["V"], self.liquid_kg(n)) for n in e["names"]):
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

    def add_container(self, name, capacity_l, radius, height, volume_l=0.0, temp_c=22.0, c_dry=80.0, loss_w_per_k=0.5,
                      q_max=0.25, drain=False, body=None, kind="water"):
        if name in self.s["c"]:
            raise BindingError(f"the liquid field already has a container {name!r}")
        self.static[name] = dict(cap=float(capacity_l), r=float(radius), h=float(height), c_dry=float(c_dry), q_max=float(q_max),
                                 drain=bool(drain), body=body)
        self.s["c"][name] = dict(V=float(volume_l), closed=False, pos=None, axis=None, tilt=0.0, pouring=False, out_l=0.0, in_l=0.0, kind=kind,
                                 mix={kind: float(volume_l)} if volume_l > 0 else {}, attrs={}, last_mix={})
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
                attrs[k] = (attrs.get(k, 0.0) * v0 + (in_attrs.get(k, 0.0) if in_attrs else 0.0) * liters) / (v0 + liters)

    def add(self, name, liters, temp_c=22.0, kind="water", mix=None, attrs=None):
        """Add water to a container, mixing temperature by heat. Returns the overflow that did not fit (L).
        What comes in: mix ({kind: amount}, proportions only) if given, otherwise all kind; attrs ({attribute: number}) are volume averaged
        into the container's attrs."""
        c, st = self.s["c"][name], self.static[name]
        c["in_l"] += liters
        if st["drain"]:
            return 0.0
        take = min(liters, max(st["cap"] - c["V"], 0.0))
        if take > 0:
            c0 = st["c_dry"] + WATER_C * c["V"]
            self.heat.set_temp(name, (c0 * self.heat.temp(name) + WATER_C * take * temp_c) / (c0 + WATER_C * take))
            if c["V"] <= 0:                    # refilling an empty container: contents and attributes left from last time are dropped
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
            else:                              # emptied: keep the proportions of the last portion, the stream(source=) that follows needs them
                c["last_mix"] = {k: v / v0 for k, v in c["mix"].items()}
                c["mix"] = {}
        self.heat.set_capacity(name, self.static[name]["c_dry"] + WATER_C * c["V"])
        return take

    def stream(self, pos, liters, temp_c=22.0, source=None, mix=None, attrs=None, kind="water"):
        """A stream of water falls vertically from pos: into the container right below, otherwise spilled on the surface it lands on.
        Returns the name of the container that caught it, or None.
        source is the container it comes from (it never falls back into it; without mix / attrs the source's contents are used: callers
        always remove before stream, and removing in proportion keeps the proportions)."""
        src = self.s["c"].get(source) if source is not None else None
        if src is not None:
            if mix is None:
                mix = src["mix"] or src["last_mix"] or {src["kind"]: 1.0}
            if attrs is None:
                attrs = src["attrs"]
        best, bz = None, -1e9
        for n, c in self.s["c"].items():
            p = c["pos"]
            if n == source or p is None or c["closed"] or c["axis"][2] < 0.5:
                continue
            if (p[0] - pos[0]) ** 2 + (p[1] - pos[1]) ** 2 < self.static[n]["r"] ** 2 and p[2] <= pos[2] + 0.01 and pos[2] - p[2] < self.p["max_drop"] and p[2] > bz:
                best, bz = n, p[2]
        if best is None:
            self.spill(pos, liters, source, mix=mix, attrs=attrs, kind=kind)
            return None
        over = self.add(best, liters, temp_c, kind=kind, mix=mix, attrs=attrs)
        if over > 1e-9:
            self.spill(self.s["c"][best]["pos"], over, best, mix=mix, attrs=attrs, kind=kind)
        return best

    def spill(self, pos, liters, source=None, mix=None, attrs=None, kind="water"):
        """Spill liters litres onto the surface right below pos, forming a wet patch or joining an existing one. source is only used to
        skip that container's own body when finding where it lands; what is spilled is given by mix / attrs / kind (as in add); the source's
        contents are not read."""
        s = self.s
        body = self.static[source]["body"] if source in self.static else None
        z, surf = self.world.raycast_down(pos, exclude=body) if self.world is not None else (0.0, "world")
        s["spilled_l"] += liters
        for p in s["patches"]:
            if p["surface"] == surf and abs(p["z"] - z) < 0.03 and math.hypot(p["x"] - pos[0], p["y"] - pos[1]) < p["r"] + 0.03:
                tot = p["l"] + liters
                p["x"], p["y"] = (p["x"] * p["l"] + pos[0] * liters) / tot, (p["y"] * p["l"] + pos[1] * liters) / tot
                self._blend(p["mix"], p["attrs"], p["l"], liters, kind, mix, attrs)
                p["l"] = tot
                break
        else:
            p = dict(x=float(pos[0]), y=float(pos[1]), z=z, surface=surf, l=liters, r=0.0, mix={}, attrs={})
            self._blend(p["mix"], p["attrs"], 0.0, liters, kind, mix, attrs)
            s["patches"].append(p)
        p["r"] = math.sqrt(p["l"] * 1e-3 / (math.pi * self.p["film"]))

    def wet_at(self, p, margin=0.0):
        """Whether point p ([x, y] or [x, y, z]) is on a wet patch. With z, only patches within 15 cm in height count. Returns the patch or
        None."""
        for q in self.s["patches"]:
            if math.hypot(q["x"] - p[0], q["y"] - p[1]) <= q["r"] + margin and (len(p) < 3 or abs(q["z"] - p[2]) < 0.15):
                return q
        return None

    def floor_patches(self):
        return [q for q in self.s["patches"] if q["z"] < self.p["floor_z"]]

    def mop(self, p, radius):
        """Wipe the wet patches within radius of p (a whole patch goes when its centre is inside). Returns the litres wiped."""
        keep, gone = [], 0.0
        for q in self.s["patches"]:
            if math.hypot(q["x"] - p[0], q["y"] - p[1]) <= radius and (len(p) < 3 or abs(q["z"] - p[2]) < 0.15):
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
        q["l"] -= take
        got = {}
        if l0 > 0 and take > 0:
            f = max(q["l"], 0.0) / l0
            for k, v in q["mix"].items():
                got[k] = v - v * f
                q["mix"][k] = v * f
        q["r"] = math.sqrt(max(q["l"], 0.0) * 1e-3 / (math.pi * self.p["film"]))
        return take, got, dict(q["attrs"])

    def prune_patches(self):
        """Delete wet patches with less than 0.001 mL left."""
        self.s["patches"][:] = [q for q in self.s["patches"] if q["l"] > 1e-6]

    def absorb(self, p, radius, max_l):
        """Absorb at most max_l litres in total from the wet patches within radius of p (same test as mop: centre inside; with z in p,
        only patches within 15 cm in height), each patch giving in proportion to its amount; radii are recomputed afterwards and patches
        with less than 0.001 mL are deleted. Returns (litres absorbed, contents {kind: litres}, attrs (weighted by the amount absorbed))."""
        hit = [q for q in self.s["patches"] if math.hypot(q["x"] - p[0], q["y"] - p[1]) <= radius and (len(p) < 3 or abs(q["z"] - p[2]) < 0.15)]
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

    def restore_state(self, st):
        super().restore_state(st)
        for c in self.s["c"].values():         # snapshots saved before contents existed: everything counts as the kind of that time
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
        self.sync_mass(force=True, wake=False)     # body mass follows from the liquid amounts and is not snapshotted: rewrite it

    def step(self, t, dt):
        s, tau = self.s, self.p["tau"]
        for n, c in s["c"].items():
            st = self.static[n]
            bj = self.heat.take_boiled(n)
            if bj and c["V"] > 0:
                self.remove(n, bj / BOIL_J_PER_L)
            if c["pos"] is None:
                continue
            ax = c["axis"]
            c["tilt"] = tilt = math.acos(max(-1.0, min(1.0, ax[2])))
            c["pouring"] = False
            if c["V"] <= 0 or c["closed"] or st["drain"]:
                continue
            excess = c["V"] - retained(st["r"], st["h"], tilt) * 1e3
            if excess <= 1e-7:
                continue
            q = min(excess, max(excess * dt / tau, 1e-5), st["q_max"] * dt)
            hx, hy = ax[0], ax[1]                      # lowest rim point: towards the opening axis's horizontal projection, 5 mm further out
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
        ev = self.p["evap_l_per_m2_h"]
        if ev > 0 and s["patches"]:
            for q in s["patches"]:
                l0 = q["l"]
                q["l"] -= ev * math.pi * q["r"] ** 2 * dt / 3600.0
                q["r"] = math.sqrt(max(q["l"], 0.0) * 1e-3 / (math.pi * self.p["film"]))
                f = max(q["l"], 0.0) / l0 if l0 > 0 else 0.0
                for k in q["mix"]:
                    q["mix"][k] *= f
            s["patches"][:] = [q for q in s["patches"] if q["l"] > 1e-6]
        if self._mb:
            self.sync_mass()

    def shapes(self):
        """What of the liquid a camera can see, as simple shapes in world coordinates (metres). Read-only: nothing in the field changes,
        and the list follows from the field's state alone, so equal states give equal pictures.
            body    the liquid in a container: a cylinder in its cavity, standing on the cavity's bottom, as high as the upright level
                    (the same simplification as the liquid's mass: a tilted surface is not drawn slanted). `target` is the visual target
                    the container's behaviour sends its level to: an asset that has a water surface of its own there draws it itself
            patch   a wet patch: a disc on the surface it lies on
            stream  liquid being poured: from the lowest point of the rim straight down to where it lands"""
        out, R = [], lambda v: [round(float(x), 4) for x in v]

        def cavity(n):
            st = self.static[n]
            g = st.get("cav") or {}
            return float(g.get("r", st["r"])), float(g.get("h", st["h"])), float(g.get("top", 0.0))

        def level(n):
            r, h, top = cavity(n)
            return min(self.s["c"][n]["V"] * 1e-3 / (math.pi * r * r), h)

        for n, c in self.s["c"].items():
            st = self.static[n]
            if c["pos"] is None or st["drain"]:
                continue
            p, a = c["pos"], c["axis"]
            r, h, top = cavity(n)
            if c["V"] > 1e-6:
                lvl = level(n)
                k = top + h - lvl / 2
                beh = getattr(self.world, "behaviors", {}).get(n) if self.world is not None else None
                out.append(dict(shape="body", name=n, kind=c["kind"], center=R([p[i] - a[i] * k for i in range(3)]), axis=R(a), radius=round(r, 4), height=round(lvl, 4),
                                target=(getattr(beh, "_bind", {}).get("level") or f"{n}.level") if beh is not None else None))
            if c["pouring"]:
                hn = math.hypot(a[0], a[1])
                e = (st["r"] + 0.005) / hn if hn >= 1e-6 else 0.0
                pp = [p[0] + a[0] * e * a[2], p[1] + a[1] * e * a[2], p[2] - (st["r"] + 0.005) * hn] if hn >= 1e-6 else list(p)
                best, bz = None, -1e9                       # the container that catches it, chosen as stream() does
                for m, d in self.s["c"].items():
                    q = d["pos"]
                    if m == n or q is None or d["closed"] or d["axis"][2] < 0.5:
                        continue
                    if (q[0] - pp[0]) ** 2 + (q[1] - pp[1]) ** 2 < self.static[m]["r"] ** 2 and q[2] <= pp[2] + 0.01 and pp[2] - q[2] < self.p["max_drop"] and q[2] > bz:
                        best, bz = m, q[2]
                if best is not None:
                    rb, hb, tb = cavity(best)
                    z = bz - (tb + hb - level(best))
                else:
                    z = self.world.raycast_down(pp, exclude=st["body"])[0] if self.world is not None else 0.0
                if pp[2] - z > 0.002:
                    out.append(dict(shape="stream", name=n, kind=c["kind"], top=R(pp), z=round(float(z), 4)))
        for q in self.s["patches"]:
            if q["r"] > 0.002:
                out.append(dict(shape="patch", kind=max(q["mix"], key=q["mix"].get) if q["mix"] else "water", center=R([q["x"], q["y"], q["z"]]), radius=round(q["r"], 4)))
        return out

    def schema(self):
        return dict(spilled_l=Obs("float", "L", "total water spilled so far"), n_patches=Obs("int", "", "number of wet patches"),
                    floor_wet=Obs("bool", "", "whether the floor has a wet patch (slip risk)"),
                    floor_wet_m2=Obs("float", "m²", "total area of wet patches on the floor"),
                    patches=Obs("list", "", "each wet patch: x, y, z (m), surface (body it lies on), l (L), r (m), mix ({kind: L}), "
                                            "attrs ({attribute: number})"))

    def observables(self):
        fp = self.floor_patches()
        return dict(spilled_l=self.s["spilled_l"], n_patches=len(self.s["patches"]), floor_wet=bool(fp),
                    floor_wet_m2=sum(math.pi * q["r"] ** 2 for q in fp), patches=copy.deepcopy(self.s["patches"]))


class LightField(Field):
    """Light: one illuminance scalar per zone (lux) = Σ lamp contribution × brightness + outdoor illuminance × Σ window daylight factor ×
    transmission.
    Outdoor illuminance E_out = e_noon · max(0, sin(π (h − sunrise)/(sunset − sunrise))), h the clock's hour.
    Curtains lower the transmission from 1 to t_closed: transmission = t_closed + (1 − t_closed)·open fraction. Illuminance below
    dark_lux counts as "dark"."""
    every = 50
    defaults = dict(zones=["room"], windows={}, e_noon=20000.0, sunrise=6.5, sunset=17.5, dark_lux=50.0, t_closed=0.05)

    def __init__(self, cfg, world):
        super().__init__(cfg, world)
        self.lamps, self.apert = {}, {}        # lamps: {name: {zone: lux}}; apertures: {name: {zone: daylight factor}}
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


ORDER = (("clock", ClockField), ("signal", SignalField), ("power", PowerField), ("heat", HeatField), ("liquid", LiquidField), ("light", LightField))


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
