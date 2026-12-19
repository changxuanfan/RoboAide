"""The behaviour types S01 binds (the classes instantiated when the 12 task openings are built), alphabetically by class name; base
classes with several subclasses come first, under "shared bases". Then the binding helpers S01 calls. Types of object families S01
does not bind are not part of this module. The registry type string of every class is its class name.

Index (class - what it models):
  AimThermometer      infrared forehead thermometer: pull the trigger and the screen shows the temperature of the target the probe is aimed at
  AirConditioner      air conditioner driven by the remote (power, mode, set point, swing); when on, a thermostat sends heat or cold into the room air
  BedHandset          electric bed handset: while a key is held the matching bed section moves at a fixed speed; release and it stops
  BistableRocker      rocker switch with two stable positions; pushed past the middle it snaps to the other side
  BlisterPop          a blister card with one pill welded in each cell; pressing a cell hard enough breaks the foil and drops the pill
  CallSystem          nurse call system: any call key starts a call and lights the indicators; the cancel key resets it; every event is logged
  CaseLid             state of a flip lid (closed, open, ajar, open count), read only: lid, catch ball and spring are real physics of the asset
  Clock               clock: reads the shared clock and outputs hour and minute hand angles and the time text
  CommodeChair        bedside commode chair state, read only: safe_to_sit and ready_to_use from the real legs, pins, seat, arms and pail
  CoupledJoints       coupling of two joints (follow: a spring pulls the follower to the leader's travel fraction; release: a lever frees a held joint)
  Curtain             curtain: the slider position becomes the open fraction of the window part it covers in the light field
  DetachableLid       removable lid held on by a weak weld: pulled harder than release_force it comes off, put back within tolerance it locks again
  DetentIndex         index reading: which detent position a rotary joint with evenly spaced detents is in
  Display             screen (hygrometer, thermometer, glucometer): shows a number as text, continuously or after a triggered measurement
  DrainValve          push-pull drain valve: pulled open, water flows from the source container out of the outlet
  ElectricKettle      electric kettle: a liquid container with a bistable switch lever that heats when down, on its base and with water
  FanHeater           fan heater with a tip-over switch: standing, not overheated and mode not off -> fan runs, heats below the set temperature
  FingerOximeter      finger-clip oximeter: power key on, shows SpO2 and pulse of the finger clamped in it, switches itself off
  FollowValue         drives a joint to follow a public value (water-level float, indicator) with a spring
  Hanging             an item hanging on hooks by a breakable weld: lifted or yanked it comes off, brought back to a hook it hangs again
  Heater              heater: valve opening or switch sets the power, into a heat node (radiator) or a heating surface
  Inventory           countable contents (pill organizer cells, boxes): items are counted, not simulated; take and put by command
  Lamp                lamp: lit when switched on; adds illuminance to the light field
  Latch               door latch, magnetic catch or door closer
  LiquidContainer     liquid container: a volume in the liquid field and a temperature in the heat field; pours when tilted past its level
  NeckedFlask         necked bottle (vacuum flask liner): a liquid container whose capacity when tilted follows a straight body with a narrow neck
  OneWayDrive         one-way drive (ratchet): the input drives the output forward; when the input stops the output freewheels on
  OxygenConcentrator  household oxygen concentrator: runs when switched on; flow set by the needle valve lifts the flowmeter ball
  PinLatch            spring-pin telescopic tube (cane, walker or chair legs): reads locked and the hole position; optional locking collar
  PinLock             push-button pin or sleeve locking a hinge at an end of its travel (wheelchair anti-tip bar, reacher fold); released, free
  PressFitPlug        press-fit stopper (cork, rubber plug) held by a weld: pulled out past release_force; put back and still for settle_s, seated again
  PushLatch           push-to-open door: press once and it springs open a gap, push it back and press again to latch
  RegionCount         region count: in which named region each of a set of small bodies (beans, pills) lies
  RemoteControl       remote control: each key is a button; a press sends a signal from the front of the remote
  SealedCap           a cap not opened yet: tight rotary friction until it is turned past loosen (seal broken), hand-tight after re-tightening
  SeatedLid           a loose lid: counts as on when its lid frame matches the container's seat frame within tolerance
  SheetDispenser      sheets pulled one by one (wipes pack, tissue box): an Inventory whose top sheet is a real body held by a weld
  SpinMop             spin mop head wetness and its effects (soaking, spinning dry, wringing, wiping), all through the liquid field
  SpringReturnButton  spring-return button: springs back when released; counts a press past press_frac, a release inside release_frac
  StopDetent          knob or lever detents: a spring pulls the joint to the nearest stop; past the midpoint it falls into the next one
  Television          television: remote signals within range change power, channel and volume; the channel picks the screen image
  ThreadedCap         threaded cap: after `turns` turns the jointed cap is released and replaced by a free twin; put back on, it engages again
  TwistLock           twist-collar telescopic pole (mop handle): collar turned tight raises the friction of the slide
  WalkerFoldLatch     walker fold latch: latched only when the side frame is unfolded and the lock pin is seated
  WheelBrake          wheel brake: lever past engage_deg puts high damping and friction on the wheel joint
  WheelchairState     manual folding wheelchair state, read only: brakes, cushion, arms, footrests and whether a transfer is safe
  Zipper              zipper: the slider position sets the joint limits of the bag's opening edges"""
import copy
import math

import mujoco
import numpy as np

from roboaide import room_view
from roboaide.physics.materials import HAND_REACH, ROLES

from .core import (
    Behavior,
    BindingError,
    G,
    In,
    Obs,
    Out,
    _deg,
    _frac,
    _init,
    _lid,
    _local,
    _tilt,
    geometry_key,
    need_stable,
    register,
    stable_gain,
    travel,
)
from .fields import SignalField, hhmm

# Numbers of our own built assets that the behaviours and binding helpers below take as given: the folding walker's lock and two vessels.
WALKER_LOCK_SIDES = ("left", "right")
WALKER_FOLDED_DEGREES = {"left": -72.0, "right": 60.0}
WALKER_LOCK_PIN_TRAVEL_M = 0.024
WALKER_LOCK_PIN_SEATED_M = 0.002
WALKER_LOCK_OPEN_TOL_DEG = 3.0
MUG = dict(CAP=0.66, H=0.1, R_IN=0.047, Z_FLOOR=0.004)                # enamel mug
SPITTOON = dict(CAP=3.5, LQ_H=0.13999999999999999, LQ_R=0.09)


# ======================================================================== shared bases


def _angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


class _Attach(Behavior):
    """Shared by DetachableLid and Hanging: a weld constraint joins the "item" and the "seat"; it breaks by constraint force, and joins
    again when the item's frame comes back close to the seat's frame."""
    every_s = 0.004
    outputs = dict(weld=Out("equality_active", "weld constraint joining item and seat"),
                   capture=Out("equality_capture", "the same weld: on re-joining, locks the relative pose of that moment so nothing jumps", required=False))

    def _setup(self, info, item, seats):
        e = info["force"]
        if info[item].get("body") == e["body1"] and e["body1"] != e["body2"]:      # the constraint force port gives the force on body2, so the item must be body2
            raise BindingError(f"behaviour {self.name} ({type(self).__name__}): constraint {e['name']!r} must be written body1=seat/hook side, body2=item; "
                               f"now the item {e['body1']!r} is body1 (in S01 too, only \"world first\" is stable)")
        self.keys = list(seats) if isinstance(seats, dict) else list(range(len(seats)))
        self.seat_info = [seats[k] for k in self.keys]
        self.rel = None
        if e["active"] and len(self.keys) == 1:        # joined from the start: seat and item frames need not coincide, use the current relative position
            a, b = self.seat_info[0], info[item]
            self.rel = a["mat"].T @ (b["pos"] - a["pos"])
        return e["active"]

    def _near(self, item, seats, tol, tol_deg, dt):
        """Index of the seat the item's frame matches, or None. Position difference below tol, z-axis angle below tol_deg, and the item
        nearly at rest (displacement between two computations, as a speed, below max_speed; otherwise an item falling past a hook would get
        caught)."""
        pi, Ri = item
        last, self.s["_last"] = self.s.get("_last"), [float(pi[0]), float(pi[1]), float(pi[2])]
        if last is None or math.dist(last, self.s["_last"]) > self.p["max_speed"] * dt:
            return None
        for i, (ps, Rs) in enumerate(seats):
            tgt = ps if self.rel is None else ps + Rs @ self.rel
            d = pi - tgt
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < tol * tol and (tol_deg >= 180 or _angle(Ri[:, 2], Rs[:, 2]) < tol_deg):
                return i
        return None

    def _dist(self, item, seats):
        pi = item[0]
        return min(float(np.linalg.norm(pi - (ps if self.rel is None else ps + Rs @ self.rel))) for ps, Rs in seats)


def _signal_pending(beh, inp):
    # The standard field delivers only the previous tick's messages. A custom
    # field or custom receive method may deliver commands independently.
    signal = beh.f["signal"]
    return (type(signal) is not SignalField or "receive" in vars(signal) or "_commands" in vars(beh)
            or signal.pending(beh.p["channel"]))


class _Receiver(Behavior):
    """Shared part of appliances that receive remote control signals: a code is received when the remote is within range, in room
    and home mode alike; aiming is not checked (fields.SignalField)."""

    def _commands(self, inp):
        if "receiver" in inp and inp["receiver"] is None:
            return []
        pos = inp["receiver"][0] if "receiver" in inp else None
        return self.f["signal"].receive(self.p["channel"], pos, self.p["range"])


@register
class LiquidContainer(Behavior):
    """A container that holds water: registers a scalar volume in the liquid field and a temperature in the heat field. Reports the
    pose of its opening to the liquid field on each step; tilted, it pours.
    When covered (closed is true, or the lid joint is in its closed position) no water comes out and it loses heat more slowly. Command
    drink(liters) drinks some; fill(liters, temp_c, kind="water") adds water (kind is the kind of liquid added).
    What is inside (kind, mix_ml, attrs) follows the liquid field: tea poured in from another container is still tea."""
    every_s = 0.01
    fields = ("liquid", "heat")
    contract = ("The container needs a frame opening: origin at the centre of the opening, z axis pointing out of the opening (up when "
                "upright). The cavity is a straight cylinder whose radius and inner height are given in the parameters.")
    inputs = dict(opening=In("frame_pose", "frame opening at the mouth, z axis pointing out"),
                  closed=In("observable", "whether the lid is on (bool, e.g. engaged of a threaded cap)", required=False),
                  lid=In("joint_pos", "flip/lift lid joint; at its rest position the lid counts as on", required=False))
    outputs = dict(level=Out("value", "liquid level fraction 0–1 (for rendering the surface)"), steam=Out("visible", "steam"))
    params = dict(capacity_l=(0.3, "L", "capacity"), radius=(0.035, "m", "cavity radius"), height=(0.09, "m", "cavity height"),
                  volume_l=(0.0, "L", "initial amount of water"),
                  temp_c=(22.0, "°C", "initial water temperature"), c_dry=(150.0, "J/K", "heat capacity of the empty container"),
                  loss_w_per_k=(0.9, "W/K", "heat loss coefficient to the room air when open"),
                  closed_loss_w_per_k=(0.3, "W/K", "heat loss coefficient when covered"), hot_c=(60.0, "°C", "above this it is \"too hot to drink\""),
                  steam_c=(70.0, "°C", "above this it steams"),
                  lid_tol=(0.05, "rad or m", "the lid counts as on when its joint is this close to the rest position"),
                  q_max=(0.25, "L/s", "largest outflow (smaller for a smaller opening)"), drain=(False, "", "whether this is a drain (water entering is gone)"))
    observables = dict(volume_l=Obs("float", "L", "current amount of water"), fill_frac=Obs("float", "", "amount of water as a fraction of capacity"),
                       temp_c=Obs("float", "°C", "water temperature (container temperature when empty)"),
                       too_hot=Obs("bool", "", "has water and the water is hotter than hot_c"), tilt_deg=Obs("float", "°", "angle of the opening from vertical up"),
                       pouring=Obs("bool", "", "pouring out now"),
                       closed=Obs("bool", "", "whether covered"), poured_out_l=Obs("float", "L", "total water poured out"),
                       received_l=Obs("float", "L", "total water received"),
                       drunk_l=Obs("float", "L", "total water drunk"),
                       kind=Obs("str", "", "what is mainly inside (largest component of mix_ml, e.g. water, tea; keeps its last value once emptied)"),
                       mix_ml=Obs("dict", "mL", "{kind: millilitres}, summing to the amount of water; {} when empty"),
                       attrs=Obs("dict", "", "{attribute: number}, volume weighted quantities (e.g. equivalent steeping seconds steep_s of tea); {} when empty"))

    def setup(self, info):
        p = self.p
        if math.pi * p["radius"] ** 2 * p["height"] * 1e3 < p["capacity_l"] * 0.999:
            raise BindingError(f"behaviour {self.name}: capacity {p['capacity_l']} L is larger than the cavity volume from radius/height "
                               f"{math.pi * p['radius'] ** 2 * p['height'] * 1e3:.3f} L")
        self.f["liquid"].add_container(self.name, p["capacity_l"], p["radius"], p["height"], p["volume_l"], p["temp_c"], p["c_dry"], p["loss_w_per_k"],
                                       p["q_max"], p["drain"], body=info["opening"]["body"])
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.s.update(volume_l=p["volume_l"], fill_frac=p["volume_l"] / p["capacity_l"], temp_c=p["temp_c"], too_hot=p["volume_l"] > 0 and p["temp_c"] > p["hot_c"],
                      tilt_deg=0.0, pouring=False, closed=False, poured_out_l=0.0, received_l=0.0, drunk_l=0.0)
        self._mix()
        self.f["liquid"].set_pose(self.name, info["opening"]["pos"], info["opening"]["mat"][:, 2])

    def liquid_cavity(self):
        """Position and size of the cavity below the opening frame, used by the liquid field for the liquid's CoM and inertia: radius, inner
        height, and how far below the opening the cavity top is (the neck height of a narrow-necked bottle)."""
        p = self.p
        return dict(radius=p["radius"], height=p["height"], top=p.get("neck_height") or 0.0)

    def _mix(self):
        """Copy this container's contents from the liquid field to the public state (a new dict each time, never changed in place)."""
        c = self.f["liquid"].s["c"][self.name]
        self.s.update(kind=c["kind"], mix_ml={k: v * 1e3 for k, v in c["mix"].items()}, attrs=dict(c["attrs"]) if c["V"] > 0 else {})

    def _sync_liquid(self):
        liquid = self.f["liquid"]
        volume, temp = liquid.volume(self.name), liquid.temp(self.name)
        self.s.update(volume_l=volume, fill_frac=volume / self.p["capacity_l"], temp_c=temp,
                      too_hot=volume > 1e-4 and temp > self.p["hot_c"])
        self._mix()
        liquid.sync_mass()

    def set_initial_liquid(self, liters, temp_c, kind="water"):
        """Set the starting liquid and the container temperature, keeping the running totals of filling, pouring and drinking."""
        if not 0.0 <= liters <= self.p["capacity_l"] or not math.isfinite(temp_c) or not kind:
            raise ValueError(f"{self.name}: invalid starting liquid amount, temperature or kind")
        liquid = self.f["liquid"]
        contents = liquid.s["c"][self.name]
        received = contents["in_l"]
        liquid.remove(self.name, contents["V"])
        contents.update(kind=kind, mix={}, attrs={}, last_mix={})
        liquid.add(self.name, liters, temp_c, kind=kind)
        contents["in_l"] = received
        self.f["heat"].set_temp(self.name, temp_c)
        self._sync_liquid()

    def prepare_tea_leaves(self, steep_s):
        """Tea leaves are already in this cup; steeping time starts counting once hot water is in."""
        self.s.update(_tea_steep_s=0.0, _tea_target_s=float(steep_s))

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st))
        self.s.setdefault("kind", "water")             # snapshots saved before contents existed lack these three; the next step refreshes them from the liquid field
        self.s.setdefault("mix_ml", {})
        self.s.setdefault("attrs", {})

    def _closed(self, inp):
        c = bool(inp.get("closed", False))
        if self.lid0 is not None:
            c = c or abs(inp["lid"] - self.lid0) < self.p["lid_tol"]
        return c

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        pos, R = inp["opening"]
        lq.set_pose(self.name, pos, R[:, 2])
        closed = self._closed(inp)
        if closed != s["closed"]:
            lq.set_closed(self.name, closed)
            self.f["heat"].link(self.name, self.f["heat"].p["ambient"], p["closed_loss_w_per_k"] if closed else p["loss_w_per_k"])
        c = lq.s["c"][self.name]
        T = lq.temp(self.name)
        if "_tea_target_s" in s and c["mix"].get("water", 0.0) > 0 and T >= 55.0:
            s["_tea_steep_s"] += dt
            if s["_tea_steep_s"] >= s["_tea_target_s"]:
                mix, attrs = lq.contents(self.name)
                mix["tea"] = mix.get("tea", 0.0) + mix.pop("water")
                attrs["steep_s"] = s["_tea_steep_s"]
                lq.set_contents(self.name, mix, attrs)
        s.update(volume_l=c["V"], fill_frac=c["V"] / p["capacity_l"], temp_c=T, too_hot=c["V"] > 1e-4 and T > p["hot_c"], tilt_deg=math.degrees(c["tilt"]),
                 pouring=c["pouring"], closed=closed, poured_out_l=c["out_l"], received_l=c["in_l"])
        self._mix()
        return dict(level=round(s["fill_frac"], 2), steam=c["V"] > 1e-3 and T > p["steam_c"] and not closed)

    def command(self, verb, inp, liters=0.05, temp_c=22.0, kind="water", **kw):
        s, lq = self.s, self.f["liquid"]
        if verb == "fill":
            over = lq.add(self.name, liters, temp_c, kind=kind)
            self._sync_liquid()
            return dict(ok=True, added_l=liters - over, overflow_l=over)
        if verb == "drink":
            T = lq.temp(self.name)
            if s["closed"]:
                return dict(ok=False, reason="closed", liters=0.0, temp_c=T)
            got = lq.remove(self.name, liters)
            s["drunk_l"] += got
            self._sync_liquid()
            return dict(ok=got > 0, reason="" if got > 0 else "empty", liters=got, temp_c=T, too_hot=T > self.p["hot_c"])
        return super().command(verb, inp)


# ======================================================================== behaviour types, alphabetically


# Infrared forehead thermometer that reads the target it is aimed at
def below_plane(r, h, top, axis, z, n=32):
    """Volume (m3) below the horizontal plane at height z inside a straight cylinder of radius r and height h (mouth centre `top`,
    axis pointing out of the mouth, world frame). Cut into n slices along the axis; each is a circle cut by the plane into a
    segment of area r^2 (pi - acos(d/r)) + d sqrt(r^2 - d^2), d the signed distance from the centre to the cut."""
    az = float(axis[2])
    b0 = float(top[2]) - h * az                # height of the bottom centre
    s = math.sqrt(max(1.0 - az * az, 0.0))     # sine of the axis' angle to the vertical
    if s < 1e-4:                               # upright or upside down: the surface is parallel to the bottom
        lo = min(b0, float(top[2]))
        return math.pi * r * r * min(max(z - lo, 0.0), h)
    t = (np.arange(n) + 0.5) * (h / n)
    d = np.clip((z - (b0 + t * az)) / s, -r, r)
    return float(np.sum(r * r * (math.pi - np.arccos(d / r)) + d * np.sqrt(r * r - d * d)) * (h / n))


def surface_z(r, h, top, axis, vol, n=32, iters=20):
    """World height of the water surface when the cylinder holds vol (m3). Bisection."""
    az = float(axis[2])
    b0 = float(top[2]) - h * az
    s = math.sqrt(max(1.0 - az * az, 0.0))
    lo, hi = min(b0, float(top[2])) - r * s, max(b0, float(top[2])) + r * s
    for _ in range(iters):
        mid = (lo + hi) / 2
        if below_plane(r, h, top, axis, mid, n) < vol:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


class SpoutPour:
    """The way out through a spout, for any water vessel (a LiquidContainer) whose asset has a spout: frames `spout` (the spout's
    lower lip, where water leaves) and preferably `root` (the inlet at the spout root in the body wall). Spout and body are
    communicating vessels: when the water surface (the horizontal plane of the equivalent cylinder in its current pose) is above
    both the spout's lower lip and the inlet at the spout root, water leaves over the lip at min(the amount that brings the
    surface down to the lip, Cd A sqrt(2 g head), spout_q_max). It carries the vessel's contents and temperature and the liquid
    field takes it on (into the container below, or a spill). The lid closes the rim (LiquidContainer's closed), not the spout.
    Tipped the other way (spout up) the spout pours nothing. Filled above the lip while upright, the excess runs out of the spout
    too. A vessel bound without a spout pours over its rim only."""
    SPOUT_INPUTS = dict(spout=In("frame_pose", "frame at the spout's lower lip (spout_tip)", required=False),
                        root=In("frame_pose", "frame at the spout-root inlet (spout_root)", required=False))
    SPOUT_PARAMS = dict(spout_bore=(0.009, "m", "spout bore radius"), spout_cd=(0.6, "", "discharge coefficient"),
                        spout_q_max=(0.10, "L/s", "largest spout flow"),
                        spout_start=(0.001, "m", "surface must be this far above the lip to flow (surface tension; no dripping at the boundary)"))
    SPOUT_OBS = dict(spout_pouring=Obs("bool", "", "the spout is pouring"),
                     spout_out_l=Obs("float", "L", "total poured from the spout"), rim_out_l=Obs("float", "L", "total poured over the rim"),
                     head_mm=Obs("float", "mm", "surface above the spout lip (negative: below; 0 when empty)"),
                     spout_into=Obs("str", "", "container the spout's water goes into now (empty when not caught)"))

    def _spout_setup(self):
        self.s.update(spout_pouring=False, spout_out_l=0.0, rim_out_l=0.0, head_mm=0.0, spout_into="")
        self._key, self._zw = None, 0.0

    def _spout_step(self, inp, dt, out):
        s, p, lq = self.s, self.p, self.f["liquid"]
        c = lq.s["c"][self.name]
        pouring, into, head = False, "", 0.0
        if "spout" in inp:
            top, axis = inp["opening"][0], inp["opening"][1][:, 2]
            tip = inp["spout"][0]
            gate = max(float(tip[2]), float(inp["root"][0][2])) if "root" in inp else float(tip[2])
            V = c["V"]
            if V > 1e-6:
                key = (V, float(axis[0]), float(axis[1]), float(axis[2]), float(top[2]))
                if key != self._key:                       # the same volume and pose exactly (a resting vessel): not computed again. Exact, so
                    #                                        the result does not depend on when it was last computed (restore -> replay is bit-identical)
                    self._key, self._zw = key, surface_z(p["radius"], p["height"], top, axis, V * 1e-3)
                head = self._zw - gate
                if head > p["spout_start"]:
                    keep = below_plane(p["radius"], p["height"], top, axis, gate) * 1e3
                    q = min(max(V - keep, 0.0), p["spout_cd"] * math.pi * p["spout_bore"] ** 2 * math.sqrt(2 * G * head) * 1e3 * dt, p["spout_q_max"] * dt)
                    if q > 1e-9:
                        T = lq.temp(self.name)
                        got = lq.remove(self.name, q)
                        s["spout_out_l"] += got
                        into = lq.stream([float(tip[0]), float(tip[1]), float(tip[2])], got, T, source=self.name) or ""
                        pouring = True
                        self._key = None
        v = lq.volume(self.name)
        s.update(spout_pouring=pouring, spout_into=into, head_mm=head * 1e3, rim_out_l=c["out_l"], poured_out_l=c["out_l"] + s["spout_out_l"],
                 pouring=bool(c["pouring"] or pouring), volume_l=v, fill_frac=v / p["capacity_l"])
        if "level" in out:
            out["level"] = round(s["fill_frac"], 2)
        out["stream"] = pouring

    def restore_state(self, st):
        super().restore_state(st)
        self._key = None


@register
class AimThermometer(Behavior):
    """Infrared forehead thermometer: pull the trigger and after measure_s the screen shows the temperature of the target the probe is
    aimed at.
    "Aimed" is a geometric condition: the origin of the target frame lies on the probe's optical axis (off by at most spot_r), the
    distance along the axis is between dist_min and dist_max, and the angle between the axis and the target normal (z axis of the target
    frame, pointing out) is below max_angle_deg.
    Two modes (mode joint; body mode when unbound):
        body: when the target is a person (body in kinds) it shows the body temperature; display range body_lo–body_hi, Lo below and
        Hi above. Not aimed at any target, or too far away, it reads the ambient temperature and shows Lo.
        object: shows the target's surface temperature (a person's forehead surface = body temperature − skin_offset_c), range 0–100.
    Target temperature: if sources binds a public state quantity of the same name (temp_c of a cup) it is read; otherwise the number in
    values, which the command set(target=name, value=temperature) changes. The resident's body temperature is set this way by the resident side
    (the same convention as Display's set).
    The screen switches off hold_s seconds after a reading. Backlight: in body mode normally green, orange from fever_c, red from high_c;
    white in object mode."""
    every_s = 0.01
    contract = ("The gun needs a trigger joint (with limits and return spring) and a frame probe (origin at the front face of the probe, z "
                "axis the measuring direction). Targets are a set of frames {name: frame}: origin on the measured surface, z axis its outward "
                "normal (the resident's forehead, the water surface in a cup). Optional: a mode slide joint (the end far from qpos0 is object "
                "mode), and seat frames on the gun and the dock (public docked).")
    inputs = dict(trigger=In("joint_pos", "trigger joint"), probe=In("frame_pose", "probe frame, z axis is the optical axis"),
                  targets=In("frame_pose", "{target name: frame of the measured surface}", many=True),
                  covers=In("mesh_ray_distance", "distance from the measured surface along its outward normal to an obstruction", required=False, many=True),
                  sources=In("observable", "{target name: public state quantity giving its temperature}", required=False, many=True),
                  mode=In("joint_pos", "mode slide joint", required=False),
                  seat=In("frame_pose", "seat frame on the gun", required=False), dock=In("frame_pose", "seat frame on the dock", required=False), t=In("time"))
    outputs = dict(screen=Out("text", "text on the LCD"), backlight=Out("emission", "screen backlight [brightness, r, g, b]"),
                   screen_image=Out("image", "LCD picture (seven-segment digits with body/object and battery icons): the output is the path of a "
                                             "freshly drawn image, relative to the repository; not output when parameter lcd_images is false"))
    params = dict(values=({}, "°C", "{target name: temperature}: body temperature for a person, surface temperature for an object; used for targets without sources"),
                  kinds=({}, "", "{target name: body / object}, body if not given"),
                  dist_min=(0.01, "m", "nearest measuring distance"), dist_max=(0.05, "m", "farthest measuring distance (forehead thermometer manuals usually say 1–5 cm)"),
                  max_angle_deg=(20.0, "°", "largest angle between optical axis and surface normal"),
                  spot_r=(0.015, "m", "largest distance of the optical axis from the target point"), measure_s=(0.5, "s", "time from pulling the trigger to the reading"),
                  hold_s=(15.0, "s", "how long a reading is shown before the screen switches off"),
                  pull_frac=(0.7, "", "trigger travel above this counts as pulled"), release_frac=(0.3, "", "below this counts as released"),
                  body_lo=(32.0, "°C", "lower display limit in body mode"), body_hi=(42.9, "°C", "upper display limit in body mode"),
                  fever_c=(37.3, "°C", "from this the backlight turns orange (low fever)"), high_c=(38.0, "°C", "from this the backlight turns red"),
                  skin_offset_c=(2.4, "°C", "how much lower the forehead surface is than body temperature (object mode aimed at a person)"),
                  ambient_c=(24.0, "°C", "temperature read when not aimed at any target"),
                  lcd_images=(True, "", "whether to output the seven-segment picture (needs PIL; pictures are cached with the run-time files)"),
                  far_m=(0.30, "m", "only targets within this distance along the optical axis count as \"aimed at\" (to give reasons such as too_far)"))
    observables = dict(text=Obs("str", "", "text shown on the screen now, empty when off"), on=Obs("bool", "", "whether the screen is lit"),
                       measuring=Obs("bool", "", "whether a measurement is in progress"),
                       mode=Obs("str", "", "body or object"), last_reading=Obs("float", "°C", "most recent valid reading, 0 if none"),
                       last_mode=Obs("str", "", "mode when the most recent measurement finished"),
                       last_target=Obs("str", "", "target of the most recent measurement, empty if not aimed at any"),
                       last_error=Obs("str", "", "why the most recent measurement was invalid: empty (valid) / no_target / too_far / too_close / off_axis / angle / covered / lo / hi"),
                       reading_count=Obs("int", "times", "number of valid readings"), miss_count=Obs("int", "times", "number of invalid measurements"),
                       pull_count=Obs("int", "times", "number of trigger pulls"),
                       fever=Obs("bool", "", "whether the most recent valid body reading reached fever_c"),
                       docked=Obs("bool", "", "whether the gun sits in its dock (always false without seat/dock bindings)"),
                       aim_target=Obs("str", "", "target the optical axis points at now (regardless of distance), empty if none"),
                       aim_dist_mm=Obs("float", "mm", "current distance to it, -1 if none"),
                       aim_ok=Obs("bool", "", "whether pulling the trigger now gives a valid reading"),
                       readings=Obs("list", "", "each measurement: [time s, target, mode, reading °C (None if invalid), screen text, reason]"))

    def setup(self, info):
        p = self.p
        if not isinstance(info["targets"], dict):
            raise BindingError(f"behaviour {self.name} (AimThermometer): targets must be a dict {{target name: frame}}")
        self.names = list(info["targets"])
        bad = (set(p["values"]) | set(p["kinds"]) | set(info.get("sources", {})) | set(info.get("covers", {}))) - set(self.names)
        if bad:
            raise BindingError(f"behaviour {self.name} (AimThermometer): {sorted(bad)} in values/kinds/sources are not in targets; existing targets: {self.names}")
        self.rest, self.end = travel(info["trigger"], "auto", self.name)
        self._lcd_key, self._lcd_path = None, None     # cache of the picture file (determined by text and mode, not snapshotted)
        self.mode = travel(info["mode"], "auto", self.name) if "mode" in info else None
        if ("seat" in info) != ("dock" in info):
            raise BindingError(f"behaviour {self.name} (AimThermometer): bind both seat and dock or neither")
        self.s.update(text="", on=False, measuring=False, mode="body", last_reading=0.0, last_mode="", last_target="", last_error="", reading_count=0, miss_count=0, pull_count=0,
                      fever=False, docked=False, aim_target="", aim_dist_mm=-1.0, aim_ok=False, readings=[],
                      _vals={k: float(v) for k, v in p["values"].items()}, _pulled=False, _done=-1.0, _off=-1.0, _light=[0.0, 0.0, 0.0, 0.0])

    def _needs_cover(self, inp):
        # A ray can affect _aim only when a target is in measuring range.
        o, R = inp["probe"]
        axis = R[:, 2]
        for q, _ in inp["targets"].values():
            along = float((q - o) @ axis)
            if not (along <= 0 or along > self.p["dist_max"]):
                return True
        return False

    _read_if = {"covers": (("probe", "targets"), _needs_cover)}

    # ---- geometry
    def _aim(self, inp):
        """Who the optical axis points at: returns (target name or '', distance along the axis, reason). An empty reason means a valid
        reading is possible at this moment."""
        p = self.p
        o, R = inp["probe"]
        b = R[:, 2]
        best = None
        for name, (q, Rq) in inp["targets"].items():
            v = q - o
            along = float(v @ b)
            if along <= 0 or along > p["far_m"]:
                continue
            lat = float(np.linalg.norm(v - along * b))
            if lat > max(3 * p["spot_r"], 0.35 * along):          # not pointing at it at all
                continue
            if best is None or along < best[1]:
                ang = math.degrees(math.acos(max(-1.0, min(1.0, float(-(b @ Rq[:, 2]))))))
                best = (name, along, lat, ang)
        if best is None:
            return "", -1.0, "no_target"
        name, along, lat, ang = best
        why = ("too_far" if along > p["dist_max"] else "too_close" if along < p["dist_min"] else "off_axis" if lat > p["spot_r"] else "angle" if ang > p["max_angle_deg"] else "")
        if not why and 0 <= inp.get("covers", {}).get(name, -1.0) <= p["dist_max"]:
            why = "covered"
        return name, along, why

    def _temp(self, name, inp):
        if "sources" in inp and name in inp["sources"]:
            return float(inp["sources"][name])
        return self.s["_vals"].get(name)

    def _finish(self, inp, t):
        s, p = self.s, self.p
        name, along, why = self._aim(inp)
        mode = s["mode"]
        val = None
        if not why:
            raw = self._temp(name, inp)
            if raw is None:
                why = "no_target"                      # the target gives no temperature
            else:
                kind = p["kinds"].get(name, "body")
                val = raw - p["skin_offset_c"] if (mode == "object" and kind == "body") else raw
        if why:
            val_show = p["ambient_c"]                  # no target measured: it reads the surroundings
        else:
            val_show = val
        lo, hi = (p["body_lo"], p["body_hi"]) if mode == "body" else (0.0, 100.0)
        if val_show < lo:
            text, why = "Lo", why or "lo"
        elif val_show > hi:
            text, why = "Hi", why or "hi"
        elif why:                                      # object mode not aimed: shows the ambient temperature, but it is not a valid reading
            text = f"{val_show:.1f}"
        else:
            text = f"{val_show:.1f}"
        ok = not why
        s.update(text=text, on=True, measuring=False, last_mode=mode, last_target=name, last_error=why, _off=t + p["hold_s"])
        if ok:
            s["last_reading"] = round(float(val_show), 1)
            s["reading_count"] += 1
            if mode == "body":
                s["fever"] = val_show >= p["fever_c"]
        else:
            s["miss_count"] += 1
        if mode == "body" and ok:
            col = (0.95, 0.15, 0.10) if val_show >= p["high_c"] else (1.0, 0.55, 0.10) if val_show >= p["fever_c"] else (0.30, 0.95, 0.45)
        else:
            col = (0.85, 0.90, 0.95)
        s["_light"] = [1.0, *col]
        s["readings"].append([round(t, 3), name, mode, round(float(val_show), 1) if ok else None, text, why])
        del s["readings"][:-60]

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        if self.mode:
            s["mode"] = "object" if _frac(inp["mode"], self.mode[0], self.mode[1]) > 0.5 else "body"
        if "seat" in inp:
            (a, Ra), (b, _) = inp["seat"], inp["dock"]
            s["docked"] = bool(np.linalg.norm(a - b) < 0.004 and Ra[2, 2] > 0.97)
        name, along, why = self._aim(inp)
        s.update(aim_target=name, aim_dist_mm=round(along * 1000, 1) if name else -1.0, aim_ok=not why and self._temp(name, inp) is not None)
        f = _frac(inp["trigger"], self.rest, self.end)
        if f > p["pull_frac"] and not s["_pulled"]:
            s["_pulled"] = True
            s["pull_count"] += 1
            if not s["measuring"]:
                s.update(measuring=True, on=True, text="---", _done=t + p["measure_s"], _light=[0.6, 0.85, 0.90, 0.95])
        elif f < p["release_frac"]:
            s["_pulled"] = False
        if s["measuring"] and t >= s["_done"]:
            self._finish(inp, t)
        elif s["on"] and not s["measuring"] and t >= s["_off"]:
            s.update(on=False, text="", _light=[0.0, 0.0, 0.0, 0.0])
        out = dict(screen=s["text"], backlight=list(s["_light"]))
        if p["lcd_images"]:
            key = (s["text"], s["mode"] if s["text"] else "")
            if key != self._lcd_key:
                self._lcd_key = key
                try:
                    from roboaide.render.device_screens import thermometer_screen_file
                    self._lcd_path = thermometer_screen_file(*key) if key[0] else thermometer_screen_file("")
                except Exception:                      # no PIL or font: only the text output remains
                    self._lcd_path = None
            if self._lcd_path:
                out["screen_image"] = self._lcd_path
        return out

    def command(self, verb, inp, target=None, value=None, **kw):
        if verb == "set":                               # the resident side (or a scene script) sets a target's temperature
            if target is None and len(self.names) == 1:
                target = self.names[0]
            if target not in self.names:
                return dict(ok=False, reason=f"no target {target!r}; existing: {self.names}")
            self.s["_vals"][target] = float(value)
            return dict(ok=True)
        return super().command(verb, inp)


@register
class AirConditioner(_Receiver):
    """Air conditioner: the remote switches power, mode, set point and swing. When on, thermostat logic (with hysteresis) sends cold or
    heat into the room air node; the louvre is pulled to its target angle by a spring; the panel shows the set point."""
    fields = ("signal", "heat")
    contract = "The louvre needs a hinge joint with limits (closed position is the limit nearest qpos0); a frame receiver is recommended (without it, range is not checked)."
    inputs = dict(receiver=In("frame_pose", "receiver window frame", required=False), louvre=In("joint_pos", "louvre joint", required=False))
    outputs = dict(louvre_spring=Out("joint_spring", "louvre joint (a spring pulls it to the target angle)", required=False),
                   display=Out("text", "text shown on the panel"), led=Out("emission", "running indicator"))
    params = dict(channel=("ac", "", "remote signal channel"), setpoint=(26.0, "°C", "initial set point"),
                  t_min=(16.0, "°C", ""), t_max=(30.0, "°C", ""),
                  modes=(["cool", "heat", "fan"], "", "modes cycled by the mode key"), thermal_w=(2600.0, "W", "cooling/heating capacity"),
                  node=("room_air", "", "heat node acted on"), deadband=(1.0, "°C", "thermostat hysteresis"),
                  open_frac=(0.7, "", "louvre opening when switched on (fraction of travel)"), swing=([0.4, 1.0], "", "travel fraction range of the swing"),
                  louvre_rate=(0.25, "1/s", "fraction of travel the louvre moves per second"),
                  louvre_stiffness=(2.0, "N·m/rad", "stiffness of the spring pulling the louvre"), range=(8.0, "m", "remote range"))
    observables = dict(on=Obs("bool", "", "whether it is on"), powered=Obs("bool", "", "always true: appliances are always powered"), mode=Obs("str", "", "mode cool/heat/fan"),
                       setpoint_c=Obs("float", "°C", "set point"), swing=Obs("bool", "", "whether it is swinging"),
                       louvre_frac=Obs("float", "", "target louvre opening (fraction of travel)"),
                       display_text=Obs("str", "", "text shown on the panel"), room_temp_c=Obs("float", "°C", "room temperature it senses"),
                       thermal_w=Obs("float", "W", "heat delivered now (negative when cooling)"), command_count=Obs("int", "times", "number of commands received and executed"))

    _read_if = {"receiver": ((), _signal_pending)}

    def setup(self, info):
        p = self.p
        self.lv = travel(info["louvre"], "auto", self.name) if "louvre" in info else None
        if (self.lv is None) != ("louvre_spring" not in self._bind):
            raise BindingError(f"behaviour {self.name} (AirConditioner): bind both louvre and louvre_spring (same joint) or neither")
        self.s.update(on=False, powered=False, mode=p["modes"][0], setpoint_c=float(p["setpoint"]), swing=False, louvre_frac=0.0, display_text="",
                      room_temp_c=self.f["heat"].temp(p["node"]), thermal_w=0.0, command_count=0, _run=False, _dir=1.0, _acc=0.0)
        if self.lv:
            need_stable(f"behaviour {self.name} (AirConditioner)", info["louvre"], p["louvre_stiffness"], info["dt"])
            return dict(louvre_spring=(p["louvre_stiffness"], self.lv[0]))

    def step(self, inp, dt):
        s, p = self.s, self.p
        cmds = self._commands(inp)
        s["_acc"] += dt
        if not cmds and s["_acc"] < 0.05:              # without commands compute only every 50 ms
            return None
        dt, s["_acc"] = s["_acc"], 0.0
        heat = self.f["heat"]
        for c in cmds:
            if c == "power":
                s["on"] = not s["on"]
            elif not s["on"]:
                continue
            elif c == "mode":
                s["mode"] = p["modes"][(p["modes"].index(s["mode"]) + 1) % len(p["modes"])]
            elif c == "temp_up":
                s["setpoint_c"] = min(s["setpoint_c"] + 1, p["t_max"])
            elif c == "temp_down":
                s["setpoint_c"] = max(s["setpoint_c"] - 1, p["t_min"])
            elif c == "swing":
                s["swing"] = not s["swing"]
            else:
                continue
            s["command_count"] += 1
        T = heat.temp(p["node"])
        err = (T - s["setpoint_c"]) * {"cool": 1.0, "heat": -1.0}.get(s["mode"], 0.0)        # positive means the compressor must run
        run = s["on"] and s["mode"] != "fan" and (err > p["deadband"] / 2 or (s["_run"] and err > -p["deadband"] / 2))
        w = (-p["thermal_w"] if s["mode"] == "cool" else p["thermal_w"]) if run else 0.0
        heat.set_power(p["node"], w, self.name)
        out = {}
        if self.lv:
            f = s["louvre_frac"]
            if not s["on"]:
                f = max(f - p["louvre_rate"] * dt, 0.0)
            elif s["swing"]:
                f += s["_dir"] * p["louvre_rate"] * dt
                if f >= p["swing"][1] or f <= p["swing"][0]:
                    s["_dir"] = -1.0 if f >= p["swing"][1] else 1.0
                    f = min(max(f, p["swing"][0]), p["swing"][1])
            else:
                f += min(max(p["open_frac"] - f, -p["louvre_rate"] * dt), p["louvre_rate"] * dt)
            if f != s["louvre_frac"]:
                s["louvre_frac"] = f
                out["louvre_spring"] = (p["louvre_stiffness"], self.lv[0] + f * (self.lv[1] - self.lv[0]))
        txt = f"{ {'cool': 'Cool', 'heat': 'Heat', 'fan': 'Fan'}.get(s['mode'], s['mode'])} {s['setpoint_c']:.0f}°C" if s["on"] else ""
        s.update(powered=True, _run=run, thermal_w=w, room_temp_c=T, display_text=txt)
        out.update(display=txt, led=[1.0, 0.2, 1.0, 0.3] if s["on"] else 0.0)
        return out


@register
class AirPump(Behavior):
    """The air pump of a pump-action thermos. As the button travels down, water is pressed out of the `source` container in proportion
    (one full stroke gives dose_l); it falls straight down from `outlet` into the container below, or is spilt when nothing catches it,
    at the temperature of the source. Nothing comes out on the return stroke. It works only with the top lid closed, the inner stopper
    seated and the water above the end of the dip tube. The lock ring has no effect here: when locked, its lug really blocks the button."""
    every_s = 0.004
    fields = ("liquid",)
    contract = ("A slide joint for the pump button (with limits and a return spring) and a frame `outlet` at the spout; `source` names a container "
                "of the liquid field. Optional: the lid joint (not closed: air leaks, no water), the frames of the stopper and its seat (further "
                "apart than seat_tol: not seated), the lock ring joint (only to report `locked`).")
    inputs = dict(pump=In("joint_pos", "pump button joint"), outlet=In("frame_pose", "frame of the spout"), lid=In("joint_pos", "top lid joint", required=False),
                  stopper=In("frame_pose", "frame `seat` on the stopper", required=False), seat=In("frame_pose", "frame `stopper_seat` on the neck", required=False),
                  lock=In("joint_pos", "lock ring joint", required=False), t=In("time"))
    outputs = dict(stream=Out("visible", "water from the spout"), steam=Out("visible", "steam while hot water comes out"))
    params = dict(source=(None, "", "container the water is drawn from (its name in the liquid field; required)"),
                  jet_radius=(0.0, "m", "spout inner radius for a visible water jet, zero disables it"),
                  dose_l=(0.07, "L", "water per full stroke (60 to 100 mL on a real 3 L pump thermos)"),
                  dead_frac=(0.1, "", "the first part of the stroke only compresses air"), min_l=(0.05, "L", "below this the dip tube does not reach the water"),
                  press_frac=(0.9, "", "stroke fraction counted as a full press"), release_frac=(0.1, "", "below this the button counts as released"),
                  lid_tol=(0.05, "rad", "the lid counts as closed within this of its closed position"),
                  seat_tol=(0.008, "m", "the stopper counts as seated within this of its seat"),
                  lock_open_frac=(0.5, "", "the lock ring counts as open beyond this fraction of its travel"), steam_c=(70.0, "°C", "steam shows above this temperature"))
    observables = dict(stroke_frac=Obs("float", "", "present stroke fraction, 0 to 1"), press_count=Obs("int", "times", "full presses"),
                       dispensed_l=Obs("float", "L", "water pressed out so far"), last_dose_l=Obs("float", "L", "water of the last press (down to release)"),
                       caught_l=Obs("float", "L", "water that fell into a container"), missed_l=Obs("float", "L", "water that was spilt"),
                       flowing=Obs("bool", "", "water is coming out now"), into=Obs("str", "", "container the last water fell into, empty when spilt"),
                       temp_c=Obs("float", "°C", "temperature of the last water"), sealed=Obs("bool", "", "lid closed and stopper seated (pressure can build)"),
                       locked=Obs("bool", "", "lock ring in the locked position (always false without a lock ring)"),
                       dry_count=Obs("int", "times", "full presses that gave no water (empty, or not sealed)"),
                       log=Obs("list", "", "per press: [release time s, water L, container it fell into, temperature °C]"))

    def setup(self, info):
        p = self.p
        if not p["source"]:
            raise BindingError(f"behaviour {self.name} (AirPump): parameter source is required (the name of the thermos's LiquidContainer)")
        if p["source"] not in self.f["liquid"].s["c"]:
            raise BindingError(f"behaviour {self.name} (AirPump): the liquid field has no container {p['source']!r}; its LiquidContainer must come before "
                               f"this behaviour. Known: {sorted(self.f['liquid'].s['c'])}")
        if ("stopper" in info) != ("seat" in info):
            raise BindingError(f"behaviour {self.name} (AirPump): bind both stopper and seat, or neither")
        self.rest, self.end = travel(info["pump"], "auto", self.name)
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.lock = travel(info["lock"], "auto", self.name) if "lock" in info else None
        self.s.update(_jet=None, stroke_frac=0.0, press_count=0, dispensed_l=0.0, last_dose_l=0.0, caught_l=0.0, missed_l=0.0, flowing=False, into="", temp_c=0.0,
                      sealed=True, locked=self.lock is not None, dry_count=0, log=[], _peak=0.0, _stroke=0.0, _full=False, _busy=False, _into="")

    def _publish_jet(self, jet):
        # The renderer consumes the field's jets. Save the same instantaneous
        # flow in the behaviour so restoring a mid-stroke snapshot redraws it.
        jets = self.f["liquid"].__dict__.setdefault("jets", {})
        self.s["_jet"] = jet
        if jet is None:
            jets.pop(self.name, None)
        else:
            jets[self.name] = jet

    def restore_state(self, st):
        self.s.clear()
        self.s.update(copy.deepcopy(st))
        if self.p["jet_radius"] > 0:
            self._publish_jet(self.s.get("_jet"))

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        f = _frac(inp["pump"], self.rest, self.end)
        s["stroke_frac"] = f
        sealed = True
        if self.lid0 is not None:
            sealed = abs(inp["lid"] - self.lid0) < p["lid_tol"]
        if "stopper" in inp:
            sealed = sealed and float(np.linalg.norm(inp["stopper"][0] - inp["seat"][0])) < p["seat_tol"]
        s["sealed"] = sealed
        if self.lock:
            s["locked"] = _frac(inp["lock"], self.lock[0], self.lock[1]) < p["lock_open_frac"]
        lit = 0.0
        if not s["_busy"]:
            s["_peak"] = min(s["_peak"], f)            # between presses the peak follows the button back
        if f > s["_peak"]:
            a, b = max(s["_peak"], p["dead_frac"]), max(f, p["dead_frac"])
            s["_peak"] = f
            s["_busy"] = True
            want = p["dose_l"] * (b - a) / (1.0 - p["dead_frac"])
            if want > 0 and sealed:
                lit = lq.remove(p["source"], min(want, max(lq.volume(p["source"]) - p["min_l"], 0.0)))
        if lit > 0:
            T = lq.temp(p["source"])
            got = lq.stream(inp["outlet"][0], lit, T, source=p["source"])
            s["dispensed_l"] += lit
            s["_stroke"] += lit
            s["temp_c"] = T
            s["into"] = s["_into"] = got or ""
            s["caught_l" if got else "missed_l"] += lit
        if f > p["press_frac"] and not s["_full"]:
            s["_full"] = True
            s["press_count"] += 1
        if f < p["release_frac"] and s["_busy"]:
            if s["_full"] and s["_stroke"] < 1e-6:
                s["dry_count"] += 1
            if s["_full"] or s["_stroke"] > 0:
                s["last_dose_l"] = s["_stroke"]
                s["log"].append([round(inp["t"], 3), round(s["_stroke"], 5), s["_into"], round(s["temp_c"], 1)])
                del s["log"][:-50]
            # On release the peak is set to the present stroke, not to 0: with release_frac above dead_frac every step of the return
            # stroke would otherwise count as a new press from 0 and give water again (one press gave 154 mL instead of 70 mL).
            s.update(_peak=f, _stroke=0.0, _full=False, _busy=False, _into="")
        s["flowing"] = lit > 0
        if p["jet_radius"] > 0 and lit > 0:
            self._publish_jet(dict(top=[float(x) for x in inp["outlet"][0]], into=s["into"],
                                   rate_lps=lit / dt, radius=p["jet_radius"]))
        elif s.get("_jet") is not None:
            self._publish_jet(None)
        return dict(stream=lit > 0, steam=lit > 0 and s["temp_c"] > p["steam_c"])


@register
class BedHandset(Behavior):
    """Electric bed handset: while a key is held, the matching bed section moves that way at a fixed speed and stops on release (it
    changes the target of the position actuator the bed already has); it stops at the limits."""
    every_s = 0.01
    contract = ("Each key of the handset needs its own button joint (each with a SpringReturnButton), key names written <axis>_up / "
                "<axis>_down; each adjustable axis of the bed needs a joint and a position actuator holding it (<prefix>_<joint>_hold added by S.hold).")
    inputs = dict(buttons=In("observable", "{'<axis>_up' or '<axis>_down': pressed of the button}", many=True),
                  joints=In("joint_pos", "{axis: bed joint}", many=True),
                  presets=In("observable", "flat and chair keys on the eight-key handset", many=True, required=False))
    outputs = dict(actuators=Out("actuator_target", "{axis: position actuator holding that joint}", many=True))
    params = dict(speeds=({"backrest": 0.05, "knee": 0.04, "height": 0.017}, "rad/s or m/s", "speed of each axis (backrest about 2.9°/s, knee about 2.3°/s, height 1.7 cm/s)"),
                  default_speed=(0.04, "rad/s or m/s", "used for axes not in speeds"), limits=({}, "rad or m", "{axis: [lower, upper]}, joint limits if not given"),
                  lead=(0.03, "rad or m", "how far the target may lead the actual position at most (so it does not pile up when a section is blocked)"))
    observables = dict(moving=Obs("str", "", "action in progress (such as backrest_up), empty if none"), targets=Obs("dict", "rad or m", "target position of each axis"),
                       positions=Obs("dict", "rad or m", "actual position of each axis"), powered=Obs("bool", "", "always true: appliances are always powered"),
                       travel_s=Obs("float", "s", "total running time"))

    def setup(self, info):
        p = self.p
        b, j, a = self._bind["buttons"], self._bind["joints"], self._bind["actuators"]
        if not all(isinstance(x, dict) for x in (b, j, a)) or set(j) != set(a):
            raise BindingError(f"behaviour {self.name} (BedHandset): buttons, joints and actuators must all be dicts, with the same axis names in joints and actuators")
        self.fn = {}
        for k in b:
            ax, _, d = k.rpartition("_")
            if ax not in j or d not in ("up", "down"):
                raise BindingError(f"behaviour {self.name} (BedHandset): key name {k!r} must be <axis>_up or <axis>_down (axis: one of {sorted(j)})")
            self.fn[k] = (ax, 1.0 if d == "up" else -1.0)
        self.lim = {ax: tuple(p["limits"].get(ax, info["joints"][ax]["range"])) for ax in j}
        self.s.update(moving="", targets={ax: info["actuators"][ax]["ctrl"] for ax in j}, positions={ax: info["joints"][ax]["pos"] for ax in j},
                      powered=False, travel_s=0.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["positions"] = pos = inp["joints"]
        s["powered"] = True
        out, moving = {}, ""
        buttons = inp["buttons"]
        held = [name for name, on in (inp.get("presets") or {}).items() if on]
        if held:
            # The chair glyph bends both sections at unchanged lift height.
            # Use the room's semi-reclined back angle and half knee travel.
            buttons = {}
            if len(held) == 1 and not any(inp["buttons"].values()):
                for ax in ("backrest", "knee"):
                    if ax not in self.lim:
                        continue
                    lo, hi = self.lim[ax]
                    chair = math.radians(45) if ax == "backrest" else (lo + hi) / 2
                    goal = max(lo, min(hi, chair if held[0] == "chair" else 0.0))
                    delta = goal - s["targets"][ax]
                    speed = p["speeds"].get(ax, p["default_speed"])
                    if abs(delta) > speed * dt / 2:
                        buttons[ax + ("_up" if delta > 0 else "_down")] = True
        for k, v in buttons.items():
            if not v:
                continue
            ax, d = self.fn[k]
            lo, hi = self.lim[ax]
            t = s["targets"][ax] + d * p["speeds"].get(ax, p["default_speed"]) * dt
            t = min(max(t, lo, pos[ax] - p["lead"]), hi, pos[ax] + p["lead"])
            if t != s["targets"][ax]:
                s["targets"][ax] = out[ax] = t
                moving = held[0] if held else k
        if moving:
            s["travel_s"] += dt
        s["moving"] = moving
        return dict(actuators=out) if out else None


@register
class BistableRocker(Behavior):
    """Rocker switch with two stable positions. The spring's equilibrium sits on the limit of the current side; once the rocker is pushed
    past the middle the equilibrium moves to the other side and the rocker snaps to the end."""
    bind_defaults = dict(frictionloss="spring")   # it owns the joint's spring, so it owns its dry friction too: a fitted joint friction comparable to the
                                                  # spring torque would hold the joint anywhere (oxygen concentrator rocker: 0.018 N·m friction vs 0.018 N·m snap)
    contract = "The asset needs a rocker joint with limits; the two limits are the two stable positions."
    inputs = dict(joint=In("joint_pos", "rocker joint"), t=In("time"))
    outputs = dict(spring=Out("joint_spring", "bistable spring, bound to the same joint"),
                   damping=Out("joint_damping", "overrides the joint damping, bound to the same joint", required=False),
                   frictionloss=Out("joint_frictionloss", "overrides the joint dry friction, bound to the same joint", required=False))
    params = dict(torque=(0.05, "N·m or N", "largest torque to overcome to push past the middle; \"band\": the middle of the press band times the "
                                            "hand's lever on a hinge (band x HAND_REACH x the rocker's reach)"),
                  role=("rocker", "", "the joint's force role (materials.ROLES): its band in N is checked at the hand's lever on a hinge, a band "
                                      "in N m against the torque itself; outside it is a binding error (a lock lever is 'lever', a twist head 'knob')"),
                  over=(0.0, "", "how far the equilibrium lies beyond the limit, as a fraction of half the travel. Above 0 there is a holding "
                                 "torque torque·over/(1+over) at the limit, but a light rocker sinks into the soft limit, so the default is 0"),
                  on_side=("hi", "", "which end counts as on: hi / lo"), hyst=(0.1, "", "hysteresis of the side change as a fraction of half the travel"),
                  initial=("auto", "", "initial state: auto (from the side the joint is on now) / on / off (the spring pulls the rocker to that side)"),
                  snap_s=(0.03, "s", "nominal snap time. Bound damping starts at torque·snap_s / full travel and rises near the stops"))
    observables = dict(on=Obs("bool", "", "whether the switch is on the \"on\" side"), toggle_count=Obs("int", "times", "total number of side changes"),
                       last_toggle_time=Obs("float", "s", "simulation time of the latest side change, -1 if none"))

    def setup(self, info):
        j, p = info["joint"], self.p
        travel(j, "lo", self.name)
        lo, hi = j["range"]
        self.mid, self.half = (lo + hi) / 2, (hi - lo) / 2
        if p["role"] not in ROLES or "band" not in ROLES[p["role"]]:
            raise BindingError(f"behaviour {self.name} (BistableRocker): role {p['role']!r} has no force band in materials.ROLES")
        b_lo, b_hi, unit = ROLES[p["role"]]["band"]
        lever = HAND_REACH * j["reach"] if j.get("reach") and unit == "N" else (1.0 if unit != "N" else None)
        if p["torque"] == "band":
            if not lever:
                raise BindingError(f"behaviour {self.name} (BistableRocker): torque 'band' needs a hinge with a reach")
            p["torque"] = (b_lo + b_hi) / 2 * lever
        if lever and not b_lo <= p["torque"] / lever <= b_hi:
            raise BindingError(f"behaviour {self.name} (BistableRocker): torque {p['torque']} needs {p['torque'] / lever:.3g} {unit} at the hand's "
                               f"lever ({lever * 1000:.1f} mm), outside the {p['role']} band {b_lo}-{b_hi} {unit}; use torque 'band' or the joint's role")
        self.k = p["torque"] / ((1 + p["over"]) * self.half)
        if p["initial"] not in ("auto", "on", "off"):
            raise BindingError(f"behaviour {self.name} (BistableRocker): initial must be auto / on / off")
        self.hi = j["pos"] > self.mid if p["initial"] == "auto" else (p["initial"] == "on") == (p["on_side"] == "hi")
        # When an initial state is given and the rocker is not on that side now, wait for the spring to pull it over first (no side
        # change counts while _armed is false)
        self.s.update(on=self.hi == (p["on_side"] == "hi"), toggle_count=0, last_toggle_time=-1.0, _hi=self.hi, _armed=self.hi == (j["pos"] > self.mid))
        c = max(p["torque"] * p["snap_s"] / (2 * self.half), 2 * self.k * info["dt"])
        need_stable(f"behaviour {self.name} (BistableRocker)", j, self.k, info["dt"], c if "damping" in self._bind else None)
        # Preserve snap resistance when the spring writer changes ends. Cushion the last
        # quarter of travel on both sides. The five-times-critical floor also slows
        # heavier rotating locks whose inertia would carry them through a soft stop.
        self.base_damping = c
        self.stop_damping = max(6 * c, 10 * math.sqrt(self.k * j["inertia"]))
        return dict(spring=self._spring(self.hi), damping=c, frictionloss=0.01 * p["torque"])

    def _spring(self, hi):
        return self.k, self.mid + (1 if hi else -1) * (1 + self.p["over"]) * self.half

    def step(self, inp, dt):
        s = self.s
        x = (inp["joint"] - self.mid) / self.half
        hi = s["_hi"]
        if not s["_armed"]:
            s["_armed"] = x > 0.5 if hi else x < -0.5
            return None
        if (x > self.p["hyst"]) if not hi else (x >= -self.p["hyst"]):
            new = True
        else:
            new = False
        out = {}
        if new != hi:
            s["_hi"] = new
            s["on"] = new == (self.p["on_side"] == "hi")
            s["toggle_count"] += 1
            s["last_toggle_time"] = inp["t"]
            out["spring"] = self._spring(new)
        if "damping" in self._bind:
            # Write after the spring. Keep resistance constant at the very end so
            # small resting displacements do not keep the mechanism awake.
            compression = min(1.0, max(0.0, (abs(x) - 0.5) / 0.45))
            out["damping"] = self.base_damping + (self.stop_damping - self.base_damping) * compression**2
        return out or None


@register
class JointFriction(Behavior):
    """Holding friction for read-only joints: a knob read by DetentIndex or by an appliance controller, clock hands, a
    scale's tare knob. Writes the joint's dry friction once at setup (frictionloss, N·m or N) so the part neither creeps under its own
    weight or a brush nor spins freely; turning it on purpose takes at least that torque. Nothing else; no observables."""
    outputs = dict(frictionloss=Out("joint_frictionloss", "joints to hold (list)", many=True))
    params = dict(value=(0.08, "N·m or N", "dry friction written to every bound joint"))

    def setup(self, info):
        n = len(self._bind["frictionloss"]) if isinstance(self._bind["frictionloss"], (list, tuple)) else 1
        return dict(frictionloss=[float(self.p["value"])] * n)


# Blister card
_BLISTER_IGNORE_N = 0.5


def _needs_blister_poses(pressure):
    # Use the same comparison as the per-presser loop, even for NaN or no pressers.
    return not all(force <= _BLISTER_IGNORE_N for force in pressure.values())


@register
class BlisterPop(Behavior):
    """A blister card: each cell holds one pill welded to the card. When something (the pick tool's pin, a finger) presses on the dome
    of a cell with a contact force above force_n for hold_s, that cell's foil breaks: the pill's weld switches off (the pill falls
    through the hole in the card by gravity) and the look changes to a crushed dome and torn foil. Breaking is permanent (kept in
    snapshots)."""
    every_s = 0.0
    contract = ("One dome frame cell<i> per cell on the card (present in the card asset); one weld per pill (body1 the card, body2 the "
                "pill). Pressers: contact force {name: [its body, card body]}, plus its tip frame (to tell which cell is pressed).")
    inputs = dict(press=In("contact_force", "{presser: [its body, card body]}", many=True), tips=In("frame_pose", "{presser: tip frame}", many=True),
                  cells=In("frame_pose", "dome frame of each cell (list, by cell index)", many=True), t=In("time"))
    # Pressure and time remain live even at rest; command("pop") needs only the time.
    _demand_frames = dict.fromkeys(("tips", "cells"), ("press", _needs_blister_poses))
    outputs = dict(welds=Out("equality_active", "weld of each cell's pill (list, by cell index)", many=True),
                   domes=Out("visible", "intact domes", many=True, required=False), dents=Out("visible", "crushed domes", many=True, required=False),
                   foils=Out("visible", "intact foil", many=True, required=False), torns=Out("visible", "torn foil", many=True, required=False))
    params = dict(force_n=(18.0, "N", "force to break the foil (15–30 N for real cards, a common-sense estimate)"), hold_s=(0.02, "s", "how long the force must exceed force_n"),
                  radius=(0.0045, "m", "how close the tip must be to the dome centre (in the card plane) to press that cell"),
                  z_win=(0.008, "m", "how high above the dome the tip may be and still press it"))
    observables = dict(popped=Obs("list", "", "whether each cell is broken"), remaining=Obs("int", "pills", "number of cells not broken yet"),
                       pop_count=Obs("int", "times", "number of breaks"),
                       last_cell=Obs("int", "", "index of the latest broken cell, -1 if none"), last_time=Obs("float", "s", "time of the latest break, -1 if none"),
                       pressing=Obs("str", "", "cell being pressed now ('cell:presser'), empty if none"),
                       peak_force_n=Obs("float", "N", "largest contact force seen on a dome"),
                       log=Obs("list", "", "[time s, cell, who pressed (or command)]"))

    def setup(self, info):
        self.n = len(info["cells"])
        act = [bool(w["active"]) for w in info["welds"]]
        if len(act) != self.n:
            raise BindingError(f"behaviour {self.name} (BlisterPop): there are {len(act)} welds and {self.n} cells; they must match")
        if set(info["press"]) != set(info["tips"]):
            raise BindingError(f"behaviour {self.name} (BlisterPop): press and tips must have the same keys ({sorted(info['press'])} / {sorted(info['tips'])})")
        self.s.update(popped=[not a for a in act], remaining=act.count(True), pop_count=0, last_cell=-1, last_time=-1.0, pressing="", peak_force_n=0.0, log=[],
                      _over=0.0, _cell=-1, _dirty=False)
        return self._out()

    def _out(self):
        pp = self.s["popped"]
        return dict(welds=[not x for x in pp], domes=[not x for x in pp], dents=list(pp), foils=[not x for x in pp], torns=list(pp))

    def _pop(self, i, t, who):
        s = self.s
        s["popped"][i] = True
        s.update(remaining=s["popped"].count(False), pop_count=s["pop_count"] + 1, last_cell=i, last_time=round(float(t), 4))
        s["log"].append([round(float(t), 3), i, who])
        del s["log"][:-40]

    def step(self, inp, dt):
        out = self._step(inp, dt)
        if self.s.get("_dirty"):
            self.s["_dirty"] = False
            out = self._out()
        return out

    def _step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        best = None
        for who, F in inp["press"].items():
            if F <= _BLISTER_IGNORE_N:
                continue
            tip = inp["tips"][who][0]
            for i, (c, R) in enumerate(inp["cells"]):
                if s["popped"][i]:
                    continue
                l = R.T @ (tip - c)
                if math.hypot(l[0], l[1]) < p["radius"] and -0.002 < l[2] < p["z_win"]:
                    if best is None or F > best[0]:
                        best = (F, i, who)
        if best is None:
            s.update(pressing="", _over=0.0, _cell=-1)
            return None
        F, i, who = best
        s["pressing"] = f"{i}:{who}"
        s["peak_force_n"] = round(max(s["peak_force_n"], float(F)), 2)
        if F >= p["force_n"]:
            s["_over"] = s["_over"] + dt if s["_cell"] == i else dt
            s["_cell"] = i
            if s["_over"] >= p["hold_s"]:
                self._pop(i, t, who)
                s.update(_over=0.0, _cell=-1)
                return self._out()
        else:
            s.update(_over=0.0, _cell=i)
        return None

    def command(self, verb, inp, cell=None, **kw):
        if verb == "pop":                                   # resident scripts, tests: break a cell directly (as with a thumb)
            i = int(cell)
            if not 0 <= i < self.n:
                return dict(ok=False, reason=f"cell {i} is not in 0–{self.n - 1}")
            if self.s["popped"][i]:
                return dict(ok=False, reason=f"cell {i} is already empty")
            self._pop(i, inp["t"], "command")
            self.s["_dirty"] = True
            return dict(ok=True)
        return super().command(verb, inp)


@register
class CallSystem(Behavior):
    """Call system: any call key pressed starts a "call in progress" and lights the bedside and corridor indicators; the cancel key
    resets it. Every event is logged with its time. A new call (not a repeat press) also emits a sound event (sound_kind, the call
    tone) whose source is the key's name in the call binding; the cancel emits cancel_sound_kind when that is not empty.
    One CallSystem can take the keys of every room: bindings_call_system builds it from the call panels, pendants and pull cords
    found in the model (the home-wide call system)."""
    every_s = 0.01
    fields = ("sound",)
    inputs = dict(call=In("observable", "pressed of the call keys (list, or {source: key})", many=True),
                  cancel=In("observable", "pressed of the cancel key", required=False, many=True), t=In("time"))
    outputs = dict(indicators=Out("emission", "indicator names (bedside panel, corridor door light...)", required=False, many=True))
    params = dict(color=([1.0, 0.15, 0.1], "", "indicator colour r,g,b"),
                  sound_kind=("call", "", "kind of the sound event of a new call; empty for none"),
                  cancel_sound_kind=("", "", "kind of the sound event of a cancel; empty for none"),
                  loudness_db=(70.0, "dB(A)", "loudness of the call tone at 1 m"))
    observables = dict(active=Obs("bool", "", "whether a call is pending"), call_count=Obs("int", "times", "total calls (pressing again during a call does not count)"),
                       press_count=Obs("int", "times", "total presses of the call keys"), cancel_count=Obs("int", "times", "total cancellations"),
                       last_call_time=Obs("float", "s", "time of the latest call, -1 if none"), waiting_s=Obs("float", "s", "how long the current call has waited"),
                       last_source=Obs("str", "", "key the latest call came from"), log=Obs("list", "", "event log: [time s, 'call'/'repeat'/'cancel', source]"))

    def setup(self, info):
        self.s.update(active=False, call_count=0, press_count=0, cancel_count=0, last_call_time=-1.0, waiting_s=0.0, last_source="", log=[], _prev={})
        return self._lights(False)

    def reserve_test_line(self, sources, reset):
        """Opt in only for isolated practice simulations, before the scene settles.

        The receiver prevents test operators from resetting an ambiguous input.
        State is part of the device checkpoint, never an extra observation.
        """
        if len(set(sources)) != 2 or not reset or '_test_line' in self.s:
            raise ValueError('Expected one reservation for two distinct test sources')
        self.s['_test_line'] = dict(sources=list(sources), reset=reset, used=[], latest=None,
                                    interrupted=bool(self.s['active'] or self.s['log']), blocked=0)

    def _lights(self, on):
        if "indicators" not in self._bind:
            return None
        v = [1.0 if on else 0.0] + list(self.p["color"])
        b = self._bind["indicators"]
        return dict(indicators={k: v for k in b} if isinstance(b, dict) else [v] * len(b))

    @staticmethod
    def _edges(prev, tag, x):
        items = x.items() if isinstance(x, dict) else enumerate(x)
        out = []
        for k, v in items:
            key = f"{tag}{k}"
            if v and not prev.get(key, False):
                out.append(str(k))
            prev[key] = bool(v)
        return out

    def step(self, inp, dt):
        s, t = self.s, inp["t"]
        out = None
        test = s.get('_test_line')
        for src in self._edges(s["_prev"], "c", inp["call"]):
            if test is not None:
                if s['active'] or src not in test['sources'] or src in test['used']:
                    test['interrupted'] = True
                else:
                    test['used'].append(src)
                test['latest'] = t
            s["press_count"] += 1
            s["last_source"] = src
            if s["active"]:
                s["log"].append([t, "repeat", src])
            else:
                s.update(active=True, call_count=s["call_count"] + 1, last_call_time=t, waiting_s=0.0)
                s["log"].append([t, "call", src])
                out = self._lights(True)
                if self.p["sound_kind"]:
                    self.f["sound"].emit(src, self.p["sound_kind"], time=t, loudness_db=self.p["loudness_db"])
        for src in self._edges(s["_prev"], "x", inp.get("cancel", ())):
            if test is not None and (test['interrupted'] or src != test['reset'] or not s['active']
                                     or test['latest'] is None or t <= test['latest']):
                test['interrupted'] = True
                test['blocked'] += 1
                continue
            if s["active"]:
                s.update(active=False, cancel_count=s["cancel_count"] + 1, waiting_s=0.0)
                s["log"].append([t, "cancel", src])
                out = self._lights(False)
                if self.p["cancel_sound_kind"]:
                    self.f["sound"].emit(src, self.p["cancel_sound_kind"], time=t, loudness_db=self.p["loudness_db"])
        if s["active"]:
            s["waiting_s"] = t - s["last_call_time"]
        return out


# State of a flip lid (read only)
@register
class CaseLid(Behavior):
    """State of a flip lid, read only: lid, catch ball and bistable spring are the asset's own real physics; this only turns the angle
    into "closed or not, open or not, how many times opened".
    closed: lid angle below closed_deg (the catch ball is passed and the lid is down); open: angle above open_deg; in between is
    "ajar" (the lid rests on the catch ball without being pressed down, or is moving)."""
    every_s = 0.004
    contract = ("A flip lid joint with limits; the closed position is the limit nearest qpos0. Optional: the catch ball's slide joint "
                "(only to publish how far it is pushed aside).")
    inputs = dict(lid=In("joint_pos", "flip lid joint"), catch=In("joint_pos", "catch ball slide joint", required=False), t=In("time"))
    params = dict(closed_deg=(1.2, "°", "below this it counts as closed"), open_deg=(30.0, "°", "above this it counts as open"))
    observables = dict(closed=Obs("bool", "", "whether closed"), open=Obs("bool", "", "whether open (beyond open_deg)"),
                       ajar=Obs("bool", "", "ajar: not closed and not open to open_deg"),
                       open_deg=Obs("float", "°", "lid opening angle"), open_frac=Obs("float", "", "opening as a fraction of full travel"),
                       catch_mm=Obs("float", "mm", "how far the catch ball is pushed aside (0 if unbound)"),
                       open_count=Obs("int", "times", "total changes from closed to not closed"), close_count=Obs("int", "times", "total closings"),
                       last_change_time=Obs("float", "s", "time of the latest closing or opening, -1 if none"))

    def setup(self, info):
        self.rest, self.end = travel(info["lid"], "auto", self.name)
        self.sgn = 1.0 if self.end > self.rest else -1.0
        a = math.degrees((info["lid"]["pos"] - self.rest) * self.sgn)
        c, o = a < self.p["closed_deg"], a > self.p["open_deg"]
        self.s.update(closed=c, open=o, ajar=not c and not o, open_deg=a, open_frac=a / math.degrees(abs(self.end - self.rest)), catch_mm=0.0,
                      open_count=0, close_count=0, last_change_time=-1.0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = math.degrees((inp["lid"] - self.rest) * self.sgn)
        s["open_deg"] = a
        s["open_frac"] = a / math.degrees(abs(self.end - self.rest))
        if "catch" in inp:
            s["catch_mm"] = inp["catch"] * 1000.0
        c = a < p["closed_deg"] if not s["closed"] else a < p["closed_deg"] + 0.6          # 0.6° hysteresis: a closed lid moving in the catch's play does not count as opening
        if c != s["closed"]:
            s["closed"] = c
            s["close_count" if c else "open_count"] += 1
            s["last_change_time"] = inp["t"]
        s["open"] = a > p["open_deg"]
        s["ajar"] = not s["closed"] and not s["open"]


@register
class Clock(Behavior):
    """Clock: reads the shared clock and outputs hour and minute hand angles (degrees, clockwise from 12) and the time text. offset_min
    makes a clock run a few minutes fast or slow."""
    every_s = 0.1
    fields = ("clock",)
    outputs = dict(hour_hand=Out("value", "hour hand"), minute_hand=Out("value", "minute hand"), text=Out("text", "digital display"))
    params = dict(offset_min=(0.0, "min", "how many minutes ahead of the shared clock"))
    observables = dict(time_text=Obs("str", "HH:MM", "time shown by this clock"), hour=Obs("int", "h", "hour"), minute=Obs("int", "min", "minute"),
                       seconds_of_day=Obs("float", "s", "seconds of the day shown by this clock"))

    def setup(self, info):
        self.s.update(time_text="", hour=0, minute=0, seconds_of_day=0.0)
        return self.step({}, 0.0)

    def step(self, inp, dt):
        sod = (self.f["clock"].seconds() + 60.0 * self.p["offset_min"]) % 86400.0
        self.s.update(time_text=hhmm(sod), hour=int(sod // 3600), minute=int(sod % 3600 // 60), seconds_of_day=sod)
        return dict(hour_hand=round(sod % 43200 / 120.0 * 2) / 2, minute_hand=round(sod % 3600 / 10.0 * 2) / 2, text=self.s["time_text"])


def _tilt_deg(R, axis=2):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(R[2][axis])))))


@register
class CommodeChair(Behavior):
    """State of a bedside commode chair. Every mechanism is real; this only reads them and combines the scattered joint values into the
    few judgements tasks and the resident's motions need:
      · safe_to_sit = chair upright + seat ring down + the pins of all four legs engaged at the same height + all four feet pressing on
        the floor. The arms need not all be down (one side is flipped up for a sideways transfer), but an arm that is down must be locked.
      · ready_to_use = safe_to_sit + seat lid flipped open + pail in place + pail lid removed.
      · Arms: down with the pin out counts as locked; flipped beyond up_deg counts as up; down with the pin not in its hole is
        arm_unlatched (not pushed home; it comes up when lifted)."""
    every_s = 0.004
    contract = ("Hinge joints of the seat ring and seat lid (0 is flat/closed, positive flips up); the frame body; per arm one hinge joint "
                "(0 is down) and its lock pin slide joint (0 is out); per foot one contact force [foot body, body the floor belongs to]; per "
                "leg one bound PinLatch behaviour (reads pin_engaged and height_idx). Optional: a frame base on the pail and a frame "
                "pail_seat on the frame (coinciding means the pail is in place); SeatedLid.seated of the pail lid.")
    inputs = dict(seat=In("joint_pos", "seat ring joint"), lid=In("joint_pos", "seat lid joint"), body=In("body_pose", "frame body (reads tilt and height)"),
                  arms=In("joint_pos", "arm joints, order [left, right]", many=True), arm_pins=In("joint_pos", "arm lock pin joints, same order", many=True),
                  feet=In("contact_force", "contact force between each foot and the floor: [[foot body, floor body], …]", many=True),
                  pins=In("observable", "PinLatch.pin_engaged of each leg", many=True), idx=In("observable", "PinLatch.height_idx of each leg", many=True),
                  pail=In("frame_pose", "frame base on the pail", required=False), pail_seat=In("frame_pose", "frame pail_seat on the chair frame", required=False),
                  pail_lid=In("observable", "SeatedLid.seated of the pail lid", required=False), t=In("time"))
    params = dict(seat_down_deg=(3.0, "°", "seat ring angle below this counts as flat"), up_deg=(88.0, "°", "seat ring, lid and arms beyond this angle count as flipped up"),
                  lid_closed_deg=(4.0, "°", "lid angle below this counts as closed"),
                  arm_down_deg=(1.0, "°", "arm angle below this counts as down"), pin_out_frac=(0.3, "", "arm lock pin travel fraction below this counts as out"),
                  pin_travel=(0.0058, "m", "lock pin travel"),
                  upright_deg=(5.0, "°", "frame tilt from vertical within this counts as upright"),
                  foot_force_min=(3.0, "N", "a foot pressing on the floor harder than this counts as on the floor (empty chair about 19 N per foot)"),
                  seat_height0=(0.420, "m", "seat height at step 0"), pitch=(0.0254, "m", "height per step"), pail_tol=(0.012, "m", "pail this close to its seat counts as in place"),
                  pail_tol_deg=(8.0, "°", "pail tilted no more than this counts as in place"))
    observables = dict(seat_deg=Obs("float", "°", "seat ring angle: 0 flat"), seat_down=Obs("bool", "", "seat ring flat"), seat_up=Obs("bool", "", "seat ring flipped up"),
                       lid_deg=Obs("float", "°", "seat lid angle: 0 closed"), lid_open=Obs("bool", "", "seat lid flipped open (resting on the backrest)"),
                       lid_closed=Obs("bool", "", "seat lid closed"),
                       arm_l_deg=Obs("float", "°", "left arm angle: 0 down"), arm_r_deg=Obs("float", "°", "right arm angle"),
                       arm_l_locked=Obs("bool", "", "left arm down and locked"), arm_r_locked=Obs("bool", "", "right arm down and locked"),
                       arm_l_up=Obs("bool", "", "left arm flipped up"), arm_r_up=Obs("bool", "", "right arm flipped up"),
                       arm_unlatched=Obs("bool", "", "an arm is down but its pin is not in the hole"),
                       height_idx=Obs("int", "", "common height step of the four legs 0…4; -1 if they differ or a pin is not engaged"),
                       seat_height_m=Obs("float", "m", "seat height (from the step; 0 when the step is invalid)"),
                       legs_locked=Obs("bool", "", "the pins of all four legs are in their holes"), legs_even=Obs("bool", "", "all four legs at the same step"),
                       feet_on_floor=Obs("bool", "", "all four feet pressing on the floor"),
                       feet_force_n=Obs("float", "N", "sum of the four feet's forces on the floor (empty chair about 78 N, with pail about 85 N)"),
                       tilt_deg=Obs("float", "°", "tilt of the frame from vertical"), upright=Obs("bool", "", "chair upright"),
                       pail_seated=Obs("bool", "", "pail hanging on its rails (false when no pail is bound)"), pail_covered=Obs("bool", "", "pail lid still on (false when unbound)"),
                       safe_to_sit=Obs("bool", "", "safe to sit on"), ready_to_use=Obs("bool", "", "ready for toileting: safe to sit, lid open, pail in place and pail lid removed"),
                       lid_open_count=Obs("int", "times", "times the seat lid was flipped fully open"),
                       arm_flip_count=Obs("int", "times", "times an arm was flipped fully up (both sides together)"))

    def setup(self, info):
        self.s.update(seat_deg=0.0, seat_down=True, seat_up=False, lid_deg=0.0, lid_open=False, lid_closed=True, arm_l_deg=0.0, arm_r_deg=0.0, arm_l_locked=True, arm_r_locked=True,
                      arm_l_up=False, arm_r_up=False, arm_unlatched=False, height_idx=0, seat_height_m=self.p["seat_height0"], legs_locked=True, legs_even=True, feet_on_floor=False,
                      feet_force_n=0.0, tilt_deg=0.0, upright=True, pail_seated=False, pail_covered=False, safe_to_sit=False, ready_to_use=False, lid_open_count=0, arm_flip_count=0,
                      _first=True, _lid_was=False, _arm_was=[False, False])

    def step(self, inp, dt):
        s, p = self.s, self.p
        sd, ld = math.degrees(inp["seat"]), math.degrees(inp["lid"])
        arms = [math.degrees(a) for a in inp["arms"]]
        pout = [q / p["pin_travel"] < p["pin_out_frac"] for q in inp["arm_pins"]]
        down = [a < p["arm_down_deg"] for a in arms]
        locked = [d and o for d, o in zip(down, pout)]
        up = [a > p["up_deg"] for a in arms]
        ff = [float(f) for f in inp["feet"]]
        on = all(f > p["foot_force_min"] for f in ff)
        pins = all(bool(v) for v in inp["pins"])
        idx = [int(v) for v in inp["idx"]]
        even = len(set(idx)) == 1 and idx[0] >= 0
        tilt = _tilt_deg(inp["body"][1])
        upright = tilt < p["upright_deg"]
        seat_down = sd < p["seat_down_deg"]
        lid_open = ld > p["up_deg"]
        pail_ok = False
        if "pail" in inp and "pail_seat" in inp:
            (pa, Ra), (pb, Rb) = inp["pail"], inp["pail_seat"]
            dist = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(pa, pb)))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, sum(float(Ra[i][2]) * float(Rb[i][2]) for i in range(3))))))
            pail_ok = dist < p["pail_tol"] and ang < p["pail_tol_deg"]
        covered = bool(inp["pail_lid"]) if "pail_lid" in inp else False
        arms_ok = all(l or u for l, u in zip(locked, up))                       # each arm either locked or flipped fully up (halfway does not count)
        safe = upright and seat_down and pins and even and on and arms_ok
        if s["_first"]:
            s["_first"] = False
        else:
            if lid_open and not s["_lid_was"]:
                s["lid_open_count"] += 1
            s["arm_flip_count"] += sum(1 for u, w in zip(up, s["_arm_was"]) if u and not w)
        s.update(seat_deg=sd, seat_down=seat_down, seat_up=sd > p["up_deg"], lid_deg=ld, lid_open=lid_open, lid_closed=ld < p["lid_closed_deg"],
                 arm_l_deg=arms[0], arm_r_deg=arms[1], arm_l_locked=locked[0], arm_r_locked=locked[1], arm_l_up=up[0], arm_r_up=up[1],
                 arm_unlatched=any(d and not o for d, o in zip(down, pout)), height_idx=idx[0] if (even and pins) else -1,
                 seat_height_m=(p["seat_height0"] + idx[0] * p["pitch"]) if (even and pins) else 0.0, legs_locked=pins, legs_even=even, feet_on_floor=on, feet_force_n=sum(ff),
                 tilt_deg=tilt, upright=upright, pail_seated=pail_ok, pail_covered=covered, safe_to_sit=safe,
                 ready_to_use=safe and lid_open and pail_ok and not covered, _lid_was=lid_open, _arm_was=up)


@register
class CoupledJoints(Behavior):
    """Coupling of two joints.
    follow: a spring pulls the follower joint to "leader travel fraction × follower travel" (pedal -> bin lid). One way: the follower
    does not push back on the leader.
    release: when the leader joint (a lever) passes threshold_frac, the position actuator holding the follower joint follows the joint
    (i.e. lets go); on release it locks at the position of that moment (lever -> height unlock)."""
    contract = ("follow: leader and follower joints, both with limits. release: a lever joint with limits, and a position actuator on "
                "the follower joint (the kind S.hold adds).")
    inputs = dict(leader=In("joint_pos", "leader joint (pedal, lever)"), follower=In("joint_pos", "follower joint (bin lid, lift column)"))
    outputs = dict(follower_spring=Out("joint_spring", "required in follow mode: bind the follower joint", required=False),
                   follower_actuator=Out("actuator_target", "required in release mode: position actuator holding the follower joint", required=False))
    params = dict(mode=("follow", "", "follow or release"), deadband_frac=(0.1, "", "follow: this first part of the leader's travel does not move the follower"),
                  stiffness=(20.0, "N·m/rad or N/m", "follow: stiffness of the spring pulling the follower"),
                  threshold_frac=(0.5, "", "release: beyond this fraction of travel counts as released"))
    observables = dict(leader_frac=Obs("float", "", "leader joint travel fraction 0–1"), engaged=Obs("bool", "", "follow: the follower is lifted; release: released"),
                       follower_target=Obs("float", "rad or m", "position the follower joint is pulled to / locked at now"))

    def setup(self, info):
        p = self.p
        need = {"follow": "follower_spring", "release": "follower_actuator"}.get(p["mode"])
        if need is None or need not in self._bind:
            raise BindingError(f"behaviour {self.name} (CoupledJoints): mode={p['mode']!r} needs a bound output {need!r}")
        self.l0, self.l1 = travel(info["leader"], "auto", self.name)
        self.f0, self.f1 = travel(info["follower"], "auto", self.name)
        tgt = self.f0 if p["mode"] == "follow" else info["follower_actuator"]["ctrl"]
        self.s.update(leader_frac=0.0, engaged=False, follower_target=tgt)
        if p["mode"] == "follow":
            need_stable(f"behaviour {self.name} (CoupledJoints)", info["follower"], p["stiffness"], info["dt"])
            return dict(follower_spring=(p["stiffness"], self.f0))

    def step(self, inp, dt):
        s, p = self.s, self.p
        lf = min(max((inp["leader"] - self.l0) / (self.l1 - self.l0), 0.0), 1.0)
        s["leader_frac"] = lf
        if p["mode"] == "follow":
            fr = min(max((lf - p["deadband_frac"]) / (1 - p["deadband_frac"]), 0.0), 1.0)
            tgt = self.f0 + fr * (self.f1 - self.f0)
            s["engaged"] = fr > 0
            if tgt != s["follower_target"]:
                s["follower_target"] = tgt
                return dict(follower_spring=(p["stiffness"], tgt))
            return None
        s["engaged"] = lf > p["threshold_frac"]
        if s["engaged"]:
            s["follower_target"] = inp["follower"]
            return dict(follower_actuator=inp["follower"])


@register
class Curtain(Behavior):
    """Curtain: the position of a slide joint along the track becomes the open fraction, written as the transmission of the part of the
    window it covers in the light field."""
    every_s = 0.05
    fields = ("light",)
    contract = "Each curtain panel has a slide joint along the track, with limits; the rest position (qpos0) is closed, the other end open."
    inputs = dict(joint=In("joint_pos", "curtain slide joint"))
    params = dict(zones=({}, "", "{zone: daylight factor (indoor/outdoor illuminance) of the part of the window this panel covers}"),
                  closed=("auto", "", "closed position: auto / lo / hi / a number"))
    observables = dict(open_frac=Obs("float", "", "open fraction 0–1"))

    def setup(self, info):
        self.c, self.o = travel(info["joint"], self.p["closed"], self.name)
        f = min(max((info["joint"]["pos"] - self.c) / (self.o - self.c), 0.0), 1.0)
        self.f["light"].add_aperture(self.name, self.p["zones"], f)
        self.s.update(open_frac=f)

    def step(self, inp, dt):
        f = min(max((inp["joint"] - self.c) / (self.o - self.c), 0.0), 1.0)
        if f != self.s["open_frac"]:
            self.s["open_frac"] = f
            self.f["light"].set_open(self.name, f)


@register
class DetachableLid(_Attach):
    """Removable lid: the lid is a free body held on the container by a weak constraint; a constraint force above release_force detaches
    it, and put back in place (within tolerance) it locks on again."""
    contract = ("The lid is a separate body with a freejoint; the scene has a weld constraint joining container and lid. Frame lid (on the "
                "lid) and frame seat (on the container mouth) should coincide with z axes aligned when the lid is on; if the asset lacks these "
                "frames, the two body names can be bound directly (using the relative position at binding).")
    inputs = dict(force=In("constraint_force", "weld constraint"), lid=In("frame_pose", "frame lid on the lid (or the lid body)"),
                  seat=In("frame_pose", "frame seat on the container mouth (or the container body)"))
    # While attached, release depends only on the weld force. Read fresh
    # geometry when the next update starts detached, including after restore.
    _read_if = dict.fromkeys(('lid', 'seat'), ((), lambda b, inp: not b.s["attached"]))
    params = dict(release_force=(4.0, "N", "detaches when the constraint force exceeds this (must exceed the lid's weight)"), tol=(0.008, "m", "position tolerance when put back"),
                  tol_deg=(15.0, "°", "tilt tolerance when put back"), rearm=(0.02, "m", "after detaching, it must be taken this far away before it can lock again"),
                  hold_s=(0.02, "s", "the threshold must be exceeded this long to detach"),
                  max_speed=(0.15, "m/s", "the lid must move slower than this when put back"))
    observables = dict(attached=Obs("bool", "", "whether the lid is on the container"), detach_count=Obs("int", "times", "total removals"),
                       attach_count=Obs("int", "times", "total times put back"))

    def setup(self, info):
        on = self._setup(info, "lid", [info["seat"]])
        self.s.update(attached=on, detach_count=0, attach_count=0, _over=0.0, _away=False, _grace=0.0, _last=None)

    def step(self, inp, dt):
        s, p = self.s, self.p
        if s["attached"]:
            fx, fy, fz = inp["force"]
            if s["_grace"] > 0:
                s["_grace"] -= dt
            elif fx * fx + fy * fy + fz * fz > p["release_force"] ** 2:
                s["_over"] += dt
                if s["_over"] >= p["hold_s"]:
                    s.update(attached=False, detach_count=s["detach_count"] + 1, _over=0.0, _away=False)
                    return dict(weld=False)
            else:
                s["_over"] = 0.0
            return None
        seats = [inp["seat"]]
        if not s["_away"]:
            s["_away"] = self._dist(inp["lid"], seats) > p["rearm"]
        elif self._near(inp["lid"], seats, p["tol"], p["tol_deg"], dt) is not None:
            s.update(attached=True, attach_count=s["attach_count"] + 1, _grace=0.1, _last=None)
            return dict(capture=True, weld=True) if "capture" in self._bind else dict(weld=True)


@register
class DetentIndex(Behavior):
    """Index reading: reads a rotary joint with detents as "which detent it is at now". The detent force is not its business (the asset
    has a real spring ball and cam); it only reads the angle."""
    contract = "The asset needs a rotary joint with evenly spaced detents: detent k is at offset + k·360/count degrees."
    watch = ("joint", "vel")
    inputs = dict(joint=In("joint_pos", "indexing rotary joint"),
                  vel=In("joint_vel", "the same joint (only when given is the speed condition of settled checked)", required=False))
    params = dict(count=(7, "detents", "detents per turn"), offset=(0.0, "°", "angle of detent 0"),
                  labels=([], "", "name of each detent (e.g. Mon…Sun); the index is used if not given"),
                  tol=(4.0, "°", "how close to a detent centre counts as \"in position\""),
                  sign=(1, "", "whether the detent index increases (1) or decreases (-1) when the joint turns positive"))
    observables = dict(index=Obs("int", "", "index of the nearest detent 0…count-1"), label=Obs("str", "", "name of this detent"),
                       error_deg=Obs("float", "°", "deviation from this detent's centre"),
                       seated=Obs("bool", "", "whether in position (deviation below tol, and with vel given, speed below 0.05 rad/s)"),
                       clicks=Obs("int", "times", "total number of detent changes"),
                       angle_deg=Obs("float", "°", "joint angle"))

    def setup(self, info):
        self.pitch = 360.0 / int(self.p["count"])
        self.s.update(index=0, label="", error_deg=0.0, seated=False, clicks=0, angle_deg=0.0)
        self._read(float(info["joint"]["pos"]), 0.0, first=True)

    def _read(self, q, w, first=False):
        s, p = self.s, self.p
        a = math.degrees(q) * p["sign"] - p["offset"]
        k = int(round(a / self.pitch))
        idx = k % int(p["count"])
        if not first and idx != s["index"]:
            s["clicks"] += 1
        s["index"] = idx
        s["label"] = p["labels"][idx] if idx < len(p["labels"]) else str(idx)
        s["error_deg"] = a - k * self.pitch
        s["seated"] = abs(s["error_deg"]) < p["tol"] and abs(w) < 0.05
        s["angle_deg"] = math.degrees(q)

    def step(self, inp, dt):
        self._read(inp["joint"], inp.get("vel", 0.0))


@register
class Display(Behavior):
    """Display (hygrometer, thermometer, blood pressure monitor, glucometer): renders the current reading as text.
    Continuous mode (measure_s = 0): refreshes every period_s. Triggered mode (measure_s > 0): when the trigger count changes a
    measurement starts, shows "---", and after measure_s freezes on the value of that moment.
    The number comes from source (a public state quantity of another behaviour or field); unbound, the parameter value is used, which
    the command set(value=...) changes (the resident's temperature and blood pressure are set by the resident side)."""
    every_s = 0.05
    inputs = dict(source=In("observable", "quantity to show (a number or a list of numbers)", required=False),
                  trigger=In("observable", "press_count of the button that starts a measurement", required=False),
                  power_button=In("observable", "press_count of the power key (each press toggles on/off)", required=False), t=In("time"))
    outputs = dict(screen=Out("text", "screen name"))
    params = dict(fmt=("{:.1f}", "", "format string; filled by position when source is a list"), scale=(1.0, "", "shown value = raw value × scale + offset"),
                  offset=(0.0, "", ""),
                  period_s=(1.0, "s", "refresh interval in continuous mode"), measure_s=(0.0, "s", "measuring time in triggered mode, 0 means continuous mode"),
                  value=(0.0, "", "quantity shown when source is unbound"),
                  start_on=(True, "", "whether on at the start"), busy_text=("---", "", "text shown while measuring"))
    observables = dict(text=Obs("str", "", "text shown on the screen now, empty when off"), value=Obs("float", "", "number on the screen (the first one for a list)"),
                       on=Obs("bool", "", "whether the screen is on"),
                       measuring=Obs("bool", "", "whether a measurement is in progress"), reading_count=Obs("int", "times", "number of completed measurements"),
                       last_reading_time=Obs("float", "s", "time the latest reading completed, -1 if none"))

    def setup(self, info):
        p = self.p
        self.s.update(text="", value=0.0, on=bool(p["start_on"]), measuring=False, reading_count=0, last_reading_time=-1.0,
                      _v=p["value"], _trig=None, _pb=None, _due=0.0, _done=-1.0)

    def _show(self, raw):
        p, s = self.p, self.s
        vals = [x * p["scale"] + p["offset"] for x in (raw if isinstance(raw, (list, tuple)) else [raw])]
        s["value"] = float(vals[0])
        s["text"] = p["fmt"].format(*vals)

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        if "power_button" in inp:
            if s["_pb"] is not None and inp["power_button"] != s["_pb"]:
                s["on"] = not s["on"]
                s.update(text="", measuring=False, _due=0.0)
            s["_pb"] = inp["power_button"]
        if not s["on"]:
            s["text"] = ""
            return dict(screen="")
        raw = inp["source"] if "source" in inp else s["_v"]
        if p["measure_s"] > 0:
            if "trigger" in inp:
                if s["_trig"] is not None and inp["trigger"] != s["_trig"] and not s["measuring"]:
                    s.update(measuring=True, _done=t + p["measure_s"], text=p["busy_text"])
                s["_trig"] = inp["trigger"]
            if s["measuring"] and t >= s["_done"]:
                self._show(raw)
                s.update(measuring=False, reading_count=s["reading_count"] + 1, last_reading_time=t)
        elif t >= s["_due"]:
            self._show(raw)
            s["_due"] = t + p["period_s"]
        return dict(screen=s["text"])

    def command(self, verb, inp, value=None, **kw):
        if verb == "set":
            self.s["_v"] = value
            return dict(ok=True)
        if verb == "measure":                         # start a measurement directly without a button (for devices without a button joint)
            if self.p["measure_s"] <= 0 or self.s["measuring"] or not self.s["on"]:
                return dict(ok=False)
            self.s.update(measuring=True, _done=inp.get("t", 0.0) + self.p["measure_s"], text=self.p["busy_text"])
            return dict(ok=True)
        return super().command(verb, inp)


@register
class DrainValve(Behavior):
    """Push-pull drain valve: with the plug pulled out beyond open_frac, water from the source container falls vertically from outlet at
    q_l_s (into a container or drain right below, otherwise forming a wet patch on the floor)."""
    every_s = 0.01
    fields = ("liquid",)
    contract = ("The plug is a slide (or hinge) joint with limits whose rest position is closed; frame outlet is the outlet. source is a "
                "container name in the liquid field (it must come before this behaviour).")
    inputs = dict(plug=In("joint_pos", "plug joint"), outlet=In("frame_pose", "outlet"), t=In("time"))
    outputs = dict(stream=Out("visible", "water stream at the outlet"))
    params = dict(source=(None, "", "container to drain (required)"), q_l_s=(0.08, "L/s", "flow when fully open (Φ14 opening with 5 cm head about 0.08–0.1 L/s)"),
                  open_frac=(0.5, "", "travel fraction above this counts as open"))
    observables = dict(open=Obs("bool", "", "valve open"), frac=Obs("float", "", "plug travel fraction"), flowing=Obs("bool", "", "water flowing out"),
                       drained_l=Obs("float", "L", "total water drained"),
                       into=Obs("str", "", "container the latest stream fell into, empty when it fell on the floor"), open_count=Obs("int", "times", "number of openings"))

    def setup(self, info):
        if not self.p["source"] or self.p["source"] not in self.f["liquid"].s["c"]:
            raise BindingError(f"behaviour {self.name} (DrainValve): parameter source is required and must be a container already in the liquid field; "
                               f"existing: {sorted(self.f['liquid'].s['c'])}")
        self.rest, self.end = travel(info["plug"], "auto", self.name)
        self.s.update(open=False, frac=0.0, flowing=False, drained_l=0.0, into="", open_count=0)

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        f = _frac(inp["plug"], self.rest, self.end)
        op = f > p["open_frac"]
        if op and not s["open"]:
            s["open_count"] += 1
        s["frac"], s["open"] = f, op
        lit = lq.remove(p["source"], p["q_l_s"] * dt) if op else 0.0
        if lit > 0:
            got = lq.stream(inp["outlet"][0], lit, lq.temp(p["source"]), source=p["source"])
            s["drained_l"] += lit
            s["into"] = got or ""
        s["flowing"] = lit > 0
        return dict(stream=lit > 0)


@register
class ElectricKettle(SpoutPour, LiquidContainer):
    """Electric kettle: itself a water container. The switch lever is bistable; it heats (power into the kettle's node in the heat field)
    only when the lever is down, the kettle sits on its base and there is water.
    When the water boils (reaches boil_c and stays boil_hold_s), boils dry (water below min_l) or the kettle is lifted off the base, the
    lever springs back and heating stops. Steams when the water is hot enough.
    Every move of the switch makes a "click" sound event (sound field) at the opening: switched on, switched off by hand, and the
    automatic switch-off (boil / dry / lifted), so a task can check that the kettle was heard to click off."""
    fields = ("liquid", "heat", "sound")
    contract = ("The kettle body needs a frame opening (the mouth under the lid, z outward; radius / height are the body's equivalent "
                "cylinder below it) and a switch lever joint (with limits; the end far from qpos0 is \"on\"). With a frame spout (and "
                "root) it pours from the spout (SpoutPour). To tell whether it sits on the base, kettle body and base must be two bodies "
                "(base_contact binds [body, base]); unbound, it always counts as on the base.")
    inputs = dict(LiquidContainer.inputs, **SpoutPour.SPOUT_INPUTS, lever=In("joint_pos", "switch lever joint"), base_contact=In("contact_force", "[kettle body, base body]", required=False), t=In("time"))
    outputs = dict(LiquidContainer.outputs, stream=Out("visible", "the stream from the spout", required=False),
                   lever_spring=Out("joint_spring", "lever joint (bistable and spring-back)"), led=Out("emission", "heating indicator"),
                   lever_damping=Out("joint_damping", "overrides the lever joint damping (for a lever of a few grams whose asset damping cannot hold "
                                                      "the spring), bound to the same joint", required=False))
    params = dict(LiquidContainer.params, capacity_l=(1.5, "L", "capacity"), radius=(0.07, "m", "cavity radius"), height=(0.18, "m", "cavity height"),
                  c_dry=(400.0, "J/K", "heat capacity of the empty kettle"),
                  loss_w_per_k=(1.5, "W/K", "heat loss coefficient"), closed_loss_w_per_k=(1.2, "W/K", "heat loss coefficient when covered"),
                  q_max=(0.08, "L/s", "largest spout flow"),
                  watts=(1500.0, "W", "heating power"),
                  boil_c=(99.5, "°C", "water counts as boiling at this temperature"),
                  boil_hold_s=(2.0, "s", "trips this long after boiling"), min_l=(0.05, "L", "water below this counts as boiling dry"),
                  dry_s=(1.0, "s", "trips after boiling dry this long"),
                  lever_torque=(0.08, "N·m", "torque to overcome to flip the lever"), contact_min=(0.2, "N", "contact force between kettle and base above this counts as on the base"),
                  click_db=(55.0, "dB(A)", "loudness of the switch click at 1 m (empty kind: none)"), **SpoutPour.SPOUT_PARAMS)
    observables = dict(LiquidContainer.observables, **SpoutPour.SPOUT_OBS, heating=Obs("bool", "", "whether heating"), lever_down=Obs("bool", "", "whether the lever is in the \"on\" position"),
                       on_base=Obs("bool", "", "whether it sits on the base"), powered=Obs("bool", "", "always true: appliances are always powered"),
                       boil_count=Obs("int", "times", "times it boiled and switched off by itself"),
                       off_reason=Obs("str", "", "reason of the latest automatic switch-off: boil / dry / lifted, empty if none"),
                       last_off_time=Obs("float", "s", "time of the latest automatic switch-off, -1 if none"))

    def setup(self, info):
        super().setup(info)
        p = self.p
        self.l0, self.l1 = travel(info["lever"], "auto", self.name)
        self.half = (self.l1 - self.l0) / 2
        self.k = p["lever_torque"] / abs(self.half)
        self.s.update(heating=False, lever_down=False, on_base=True, powered=False, boil_count=0, off_reason="", last_off_time=-1.0, _hold=0.0, _dry=0.0, _pop=0.0)
        self._spout_setup()
        c = 3.0 * 4.0 * self.k * info["dt"] if "lever_damping" in self._bind else None      # 1.5 × the stability floor 2·k·dt, for the stiffer spring-back
        need_stable(f"behaviour {self.name} (ElectricKettle)", info["lever"], 4.0 * self.k, info["dt"], c)
        return dict(lever_spring=self._spring(False), **({"lever_damping": c} if c is not None else {}))

    def _spring(self, down, pop=False):
        mid = (self.l0 + self.l1) / 2
        return (self.k * (4.0 if pop else 1.0), mid + (1.0 if down else -1.0) * self.half)      # equilibrium on the limit, not pressed into the soft limit

    def _click(self, inp):
        self.f["sound"].emit(self.name, "click", position=list(inp["opening"][0]) if "opening" in inp else None, loudness_db=self.p["click_db"])

    def step(self, inp, dt):
        out = super().step(inp, dt)
        self._spout_step(inp, dt, out)
        s, p = self.s, self.p
        x = (inp["lever"] - (self.l0 + self.l1) / 2) / self.half
        down = s["lever_down"]
        if s["_pop"] > 0:                              # just sprung back: for a while the spring is stiffer and "down" is ignored
            s["_pop"] -= dt
            new = False
            if s["_pop"] <= 0:
                out["lever_spring"] = self._spring(False)
        else:
            new = x > 0.1 if not down else x >= -0.1
            if new != down:
                out["lever_spring"] = self._spring(new)
                self._click(inp)
        s["lever_down"] = down = new
        s["on_base"] = on_base = inp["base_contact"] > p["contact_min"] if "base_contact" in inp else True
        s["powered"] = True
        reason = ""
        if down:
            if not on_base:
                reason = "lifted"
            else:
                s["_dry"] = s["_dry"] + dt if s["volume_l"] < p["min_l"] else 0.0
                s["_hold"] = s["_hold"] + dt if s["temp_c"] >= p["boil_c"] else 0.0
                reason = "dry" if s["_dry"] >= p["dry_s"] else "boil" if s["_hold"] >= p["boil_hold_s"] else ""
        if reason:
            s.update(lever_down=False, off_reason=reason, last_off_time=inp["t"], _pop=0.3, _hold=0.0, _dry=0.0, boil_count=s["boil_count"] + (reason == "boil"))
            out["lever_spring"] = self._spring(False, pop=True)
            down = False
            self._click(inp)
        heating = down and on_base
        if heating != s["heating"]:
            s["heating"] = heating
            self.f["heat"].set_power(self.name, p["watts"] if heating else 0.0, self.name)
        out["led"] = [1.0, 1.0, 0.3, 0.1] if heating else 0.0
        return out


# Fan heater
@register
class FanHeater(Behavior):
    """Fan heater with a tip-over switch. Power chain: the tip-over switch plunger is pressed in by the floor -> overheat
    protection not tripped -> mode not "off"; only then the fan runs. The heating wire is powered only in low/high heat and while the
    room is colder than the thermostat knob's setting. Heat goes into the room air heat node.
    With scan_idle disabled, idle clearance_m, blocked_by, outlet_clear, blocked and exposed are unsampled (None).
    A bundle of rays is cast forward from the outlet to see what is in front: very close (within block_range) counts as a blocked
    outlet, and with the wire powered and the outlet blocked long enough the overheat protection trips (it resets after cooling down).
    Things within hot_range accumulate a "heat dose" while blown at (faster when closer); above scorch_dose it is logged as a risk. A
    dirty or badly seated filter also counts as poor airflow."""
    every_s = 0.05
    fields = ("heat",)
    contract = ("The asset needs: a mode knob (handled by StopDetent; its index is read here: 0 off, 1 fan, 2 low heat, 3 high heat), a "
                "thermostat knob joint (with limits), a slide joint of the tip-over switch plunger (0 is out, positive pushed in), a frame "
                "outlet (centre of the outlet, z axis the airflow direction). Optional: a slide joint of the filter (0 is seated).")
    inputs = dict(mode=In("observable", "mode (index of the StopDetent)"), thermo=In("joint_pos", "thermostat knob joint"), tip=In("joint_pos", "tip-over switch plunger joint"),
                  outlet=In("frame_pose", "outlet frame, z axis in the airflow direction"), filter=In("joint_pos", "slide joint of the intake filter", required=False), t=In("time"))
    outputs = dict(glow=Out("emission", "heating wire"), lamp=Out("emission", "power indicator"), airflow=Out("visible", "airflow"))
    params = dict(scan_idle=(True, "", "measure outlet clearance when the heating element is off"),
                  watts=([0.0, 28.0, 1000.0, 2000.0], "W", "electric power of the four modes: off, fan, low heat, high heat"),
                  node=("room_air", "", "heat node the heat goes to"), sense=("room_air", "", "heat node whose temperature the thermostat senses"),
                  t_lo=(5.0, "°C", "temperature at the thermostat knob's lower limit"),
                  t_hi=(35.0, "°C", "temperature at the thermostat knob's upper limit"), hyst=(1.0, "°C", "thermostat hysteresis"),
                  tip_on=(0.0035, "m", "plunger pushed in beyond this closes the tip-over switch"),
                  tip_off=(0.0025, "m", "back within this the tip-over switch opens"), hot_range=(0.5, "m", "within this distance in front of the outlet counts as \"too close\""),
                  block_range=(0.10, "m", "how close counts as a blocked outlet"),
                  cone_deg=(24.0, "°", "half angle of the ray bundle"), scorch_dose=(30.0, "s", "heat dose above this is logged as a risk (1 s at 0.3 m on high heat counts 1)"),
                  overheat_s=(40.0, "s", "the overheat protection trips after the wire is powered with poor airflow this long"),
                  cool_s=(120.0, "s", "after tripping it must cool this long before resetting itself"),
                  clog0=(0.1, "", "initial clogging of the filter 0–1"), clog_per_h=(0.02, "1/h", "clogging added per hour of fan running"),
                  clog_block=(0.7, "", "clogging above this counts as poor airflow"),
                  heat_targets=({}, "", "{body name: heat node name}: when these are in the hot zone they get part of the heat by distance (towel, water in a foot bath)"),
                  target_frac=(0.25, "", "fraction of the power received right at the outlet"),
                  ignore=(["world"], "", "bodies not counted as risks (walls and floor); they still block the outlet"))
    observables = dict(level=Obs("int", "", "mode: 0 off, 1 fan, 2 low heat, 3 high heat"), level_name=Obs("str", "", "off / fan / low / high"),
                       powered=Obs("bool", "", "always true: appliances are always powered"),
                       tip_switch=Obs("bool", "", "whether the tip-over switch is closed (plunger pressed in by the floor)"), tip_mm=Obs("float", "mm", "how far the plunger is pushed in"),
                       trip_count=Obs("int", "times", "times the tip-over switch opened while running (knocked over, lifted)"), fan_on=Obs("bool", "", "whether the fan runs"),
                       heating=Obs("bool", "", "whether the heating wire is powered"),
                       output_w=Obs("float", "W", "current heat output"), draw_w=Obs("float", "W", "current electric power"), setpoint_c=Obs("float", "°C", "temperature set on the thermostat knob"),
                       room_c=Obs("float", "°C", "temperature the thermostat senses"), thermostat_on=Obs("bool", "", "whether the thermostat calls for heat"),
                       clearance_m=Obs("float", "m", "distance to the nearest thing straight in front of the outlet (at most 2)"),
                       blocked_by=Obs("str", "", "nearest thing in front of the outlet (body name), empty beyond hot_range"),
                       outlet_clear=Obs("bool", "", "the outlet is not blocked (nothing within block_range)"),
                       blocked=Obs("bool", "", "poor airflow: outlet blocked, or filter clogged or not seated"), overheat=Obs("bool", "", "whether the overheat protection is tripped"),
                       overheat_count=Obs("int", "times", "times the overheat protection tripped"),
                       exposed=Obs("list", "", "bodies in the hot zone being blown at now"), dose=Obs("dict", "s", "{body name: accumulated heat dose}"),
                       risk=Obs("bool", "", "something's heat dose exceeded scorch_dose"),
                       risk_bodies=Obs("list", "", "bodies whose heat dose exceeded the limit"), filter_seated=Obs("bool", "", "whether the filter is seated (always true when unbound)"),
                       filter_clog=Obs("float", "", "filter clogging 0–1"),
                       pitch_deg=Obs("float", "°", "elevation of the airflow direction"), energy_wh=Obs("float", "Wh", "total energy used"),
                       heat_s=Obs("float", "s", "total time the heating wire was powered"))
    NAMES = ("off", "fan", "low", "high")

    def setup(self, info):
        p = self.p
        if len(p["watts"]) != 4:
            raise BindingError(f"behaviour {self.name} (FanHeater): watts must give four modes")
        self.th = travel(info["thermo"], "lo", self.name)
        for n in [p["node"], p["sense"]] + list(p["heat_targets"].values()):
            if n and n not in self.f["heat"].s["T"]:
                raise BindingError(f"behaviour {self.name} (FanHeater): the heat field has no node {n!r}; existing: {sorted(self.f['heat'].s['T'])}")
        w = self.f["heat"].world
        self.m, self.d = w.model, w.data
        self.ex = int(self.m.body(info["outlet"]["body"]).id)
        c, s_ = math.cos(math.radians(p["cone_deg"])), math.sin(math.radians(p["cone_deg"]))
        c2, s2 = math.cos(math.radians(p["cone_deg"] / 2)), math.sin(math.radians(p["cone_deg"] / 2))
        self.rays = [(0.0, 0.0, 1.0)] + [(s2 * math.cos(a), s2 * math.sin(a), c2) for a in np.arange(6) * math.pi / 3] + [(s_ * math.cos(a), s_ * math.sin(a), c) for a in (np.arange(8) + 0.5) * math.pi / 4]
        self.offs = [(0.0, 0.0), (-0.07, 0.0), (0.07, 0.0), (0.0, 0.05), (0.0, -0.05)]         # the outlet is a surface (about 180 × 130 mm): a few parallel rays straight ahead
        self.s.update(level=0, level_name="off", powered=False, tip_switch=False, tip_mm=0.0, trip_count=0, fan_on=False, heating=False, output_w=0.0, draw_w=0.0,
                      setpoint_c=p["t_lo"], room_c=self.f["heat"].temp(p["sense"]), thermostat_on=False, clearance_m=2.0, blocked_by="", outlet_clear=True, blocked=False,
                      overheat=False, overheat_count=0, exposed=[], dose={}, risk=False, risk_bodies=[], filter_seated=True, filter_clog=float(p["clog0"]), pitch_deg=0.0,
                      energy_wh=0.0, heat_s=0.0, _hot=0.0, _cool=0.0, _glow=0.0, _gq=-1.0, _lamp=-1.0, _air=None)

        if not p["scan_idle"]:
            self.s.update(clearance_m=None, blocked_by=None, outlet_clear=None, blocked=None, exposed=None)

    def _scan(self, pos, R):
        """Cast rays forward from the outlet. Returns (nearest distance straight ahead, that body, {body name: nearest distance})."""
        m, d, p = self.m, self.d, self.p
        from roboaide.physics.speed import worker_count

        hits, near, who = {}, 2.0, ""
        axis = np.ascontiguousarray(R[:, 2])
        rays = [(pos + R[:, 0] * ox + R[:, 1] * oy, axis) for ox, oy in self.offs]
        rays.extend((pos, np.ascontiguousarray(R @ np.array(v))) for v in self.rays[1:])

        def cast(ray):
            gid = np.empty(1, np.int32)
            dist = mujoco.mj_ray(m, d, *ray, None, 1, self.ex, gid)
            return float(dist), int(gid[0])

        # No concurrent stepping. BVH visualization and SDF plugins can write to
        # shared state, so keep their original serial execution order.
        count = min(4, worker_count(d))
        if count > 1 and m.ngeom >= 20000 and not m.vis.global_.bvactive and not np.any(m.geom_type == int(mujoco.mjtGeom.mjGEOM_SDF)):
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(count) as pool:
                results = list(pool.map(cast, rays))
        else:
            results = map(cast, rays)
        for i, (dist, gid) in enumerate(results):
            if dist < 0:
                continue
            name = m.body(int(m.geom_bodyid[gid])).name
            if i < len(self.offs) and dist < near:
                near, who = dist, name
            if dist < p["hot_range"]:
                hits[name] = min(hits.get(name, 9.0), dist)
        return near, who, hits

    def step(self, inp, dt):
        s, p, ht = self.s, self.p, self.f["heat"]
        lvl = int(min(max(int(inp["mode"]), 0), 3))
        x = inp["tip"]
        tip = x > p["tip_on"] if not s["tip_switch"] else x > p["tip_off"]
        pos, R = inp["outlet"]
        sp = p["t_lo"] + (p["t_hi"] - p["t_lo"]) * _frac(inp["thermo"], self.th[0], self.th[1])
        room = ht.temp(p["sense"])
        want = room < sp - p["hyst"] / 2 if not s["thermostat_on"] else room < sp + p["hyst"] / 2
        seated = True
        if "filter" in inp:
            seated = abs(inp["filter"]) < 0.004
        was_fan = s["fan_on"]
        fan = tip and lvl >= 1 and not s["overheat"]
        if was_fan and not tip and s["tip_switch"]:
            s["trip_count"] += 1
        heating = fan and lvl >= 2 and want
        # The outlet affects overheat and heat transfer on the first powered
        # sample. Inactive diagnostics are explicitly absent when disabled.
        if heating or p["scan_idle"]:
            near, who, hits = self._scan(pos, R)
            clear = near > p["block_range"]
            blocked = (not clear) or s["filter_clog"] >= p["clog_block"]
            if near >= p["hot_range"]:
                who = ""
            ignored = set(p["ignore"])
            exposed = sorted(n for n in hits if n not in ignored)
        else:
            near = who = clear = blocked = exposed = None
        # Overheat protection: wire powered with poor airflow makes the inside temperature rise; it trips at the limit and resets only after cooling
        if heating and blocked:
            s["_hot"] += dt
            if s["_hot"] >= p["overheat_s"]:
                s.update(overheat=True, overheat_count=s["overheat_count"] + 1, _cool=0.0, _hot=0.0)
                fan = heating = False
        else:
            s["_hot"] = max(0.0, s["_hot"] - 0.5 * dt)
        if s["overheat"]:
            s["_cool"] += dt
            if s["_cool"] >= p["cool_s"]:
                s["overheat"] = False
        w_el = (p["watts"][1] if fan else 0.0) + ((p["watts"][lvl] - p["watts"][1]) if heating else 0.0)
        w_heat = w_el if fan else 0.0
        # Things in the hot zone accumulate heat dose; those registered with a heat node take part of the power
        share = {}
        if heating:
            k = (p["watts"][lvl] - p["watts"][1]) / max(p["watts"][3] - p["watts"][1], 1.0)
            for n in exposed:
                dd = max(hits[n], 0.075)
                s["dose"][n] = round(s["dose"].get(n, 0.0) + dt * k * min((0.3 / dd) ** 2, 16.0), 3)
                node = p["heat_targets"].get(n)
                if node:
                    share[node] = max(share.get(node, 0.0), w_heat * p["target_frac"] * (1.0 - hits[n] / p["hot_range"]))
        for node in set(p["heat_targets"].values()):
            ht.set_power(node, share.get(node, 0.0), self.name)
        ht.set_power(p["node"], max(w_heat - sum(share.values()), 0.0), self.name)
        rb = sorted(n for n, v in s["dose"].items() if v > p["scorch_dose"])
        if fan:
            s["filter_clog"] = min(1.0, s["filter_clog"] + p["clog_per_h"] * dt / 3600.0)
        s.update(level=lvl, level_name=self.NAMES[lvl], powered=True, tip_switch=tip, tip_mm=x * 1000.0, fan_on=fan, heating=heating, output_w=w_heat, draw_w=w_el,
                 setpoint_c=sp, room_c=room, thermostat_on=want, clearance_m=near, blocked_by=who, outlet_clear=clear, blocked=blocked,
                 exposed=exposed, risk=bool(rb), risk_bodies=rb, filter_seated=seated, pitch_deg=math.degrees(math.asin(max(-1.0, min(1.0, float(R[2, 2]))))),
                 energy_wh=s["energy_wh"] + w_el * dt / 3600.0, heat_s=s["heat_s"] + (dt if heating else 0.0))
        # Red glow of the wire: glows red about 4 s after power on, fades about 8 s after power off; low heat powers only one of the two wire sets
        tgt = (0.55 if lvl == 2 else 1.0) if heating else 0.0
        s["_glow"] += (tgt - s["_glow"]) * min(dt / (1.5 if tgt > s["_glow"] else 3.0), 1.0)
        out = {}
        gq = round(s["_glow"] * 20) / 20
        if gq != s["_gq"]:
            s["_gq"] = gq
            out["glow"] = gq
        lamp = 1.0 if (lvl >= 1 and tip and not s["overheat"]) else 0.0
        if lamp != s["_lamp"]:
            s["_lamp"] = lamp
            out["lamp"] = lamp
        if fan != s["_air"]:
            s["_air"] = fan
            out["airflow"] = fan
        return out

    def command(self, verb, inp, **kw):
        if verb == "clean_filter":                        # the filter can be cleaned only when pulled out (80% or more); washing and brushing are not simulated
            if "filter" not in inp or inp["filter"] < 0.08:
                return dict(ok=False, reason="filter_in_place")
            before = self.s["filter_clog"]
            self.s["filter_clog"] = 0.0
            return dict(ok=True, removed=before)
        if verb == "reset_dose":
            self.s["dose"] = {}
            self.s.update(risk=False, risk_bodies=[])
            return dict(ok=True)
        return super().command(verb, inp)


# Finger-clip pulse oximeter
@register
class Faucet(Behavior):
    """Tap, water dispenser or press pump. The opening of the valve joint (or a button) sets the flow; the water falls straight down
    from the outlet frame into the container below, or onto the surface it reaches. With dose_l > 0 it is a press pump: one dose per
    press. With from_container the water is drawn from that container and has its temperature."""
    every_s = 0.01
    fields = ("liquid",)
    contract = "A frame `outlet`; a valve or handle joint with limits (closed is the limit nearest to qpos0), or a button."
    inputs = dict(outlet=In("frame_pose", "frame of the outlet"), valve=In("joint_pos", "valve or handle joint", required=False),
                  button=In("observable", "`pressed` of the button", required=False))
    outputs = dict(stream=Out("visible", "the water jet"))
    params = dict(max_rate_lps=(0.1, "L/s", "flow fully open (6 L/min)"), temp_c=(15.0, "°C", "water temperature"),
                  open_frac=(0.05, "", "no water below this fraction of the valve travel"), supply_l=(None, "L", "total supply, None for unlimited"),
                  dose_l=(0.0, "L", "water per press of a press pump; 0: water while the button is held"),
                  from_container=(None, "", "container the water is drawn from (its name in the liquid field)"),
                  fx=(False, "", "publish the running jet to the liquid field for the water_fx render effect (pictures only; off: unchanged)"),
                  fx_pattern=("laminar", "", "water_fx look of the jet: laminar (aerated tap), spray (shower head), bundle (overhead rain)"),
                  fx_radius=(0.011, "m", "water_fx outlet radius (aerator or spray face)"))
    observables = dict(flowing=Obs("bool", "", "water is coming out"), rate_lps=Obs("float", "L/s", "present flow"), dispensed_l=Obs("float", "L", "water given so far"),
                       supply_l=Obs("float", "L", "supply left, -1 for unlimited"), into=Obs("str", "", "container the water falls into, empty when none"))

    def setup(self, info):
        p = self.p
        if "valve" not in self._bind and "button" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Faucet): bind valve or button")
        self.v = travel(info["valve"], "auto", self.name) if "valve" in info else None
        self.s.update(flowing=False, rate_lps=0.0, dispensed_l=0.0, supply_l=-1.0 if p["supply_l"] is None else float(p["supply_l"]), into="", _dose=0.0, _prev=False)

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        rate = 0.0
        if self.v:
            f = (inp["valve"] - self.v[0]) / (self.v[1] - self.v[0])
            if f > p["open_frac"]:
                rate = p["max_rate_lps"] * min((f - p["open_frac"]) / (1 - p["open_frac"]), 1.0)
        if "button" in inp:
            b = bool(inp["button"])
            if p["dose_l"] > 0:
                if b and not s["_prev"]:
                    s["_dose"] += p["dose_l"]
            elif b:
                rate = p["max_rate_lps"]
            s["_prev"] = b
        lit = rate * dt
        if s["_dose"] > 0:
            lit = min(s["_dose"], p["max_rate_lps"] * dt)
            s["_dose"] -= lit
        if s["supply_l"] >= 0:
            lit = min(lit, s["supply_l"])
        temp = p["temp_c"]
        if p["from_container"] and lit > 0:
            temp = lq.temp(p["from_container"])
            lit = lq.remove(p["from_container"], lit)
        if lit > 0:
            if s["supply_l"] >= 0:
                s["supply_l"] -= lit
            s["dispensed_l"] += lit
            s["into"] = lq.stream(inp["outlet"][0], lit, temp) or ""
        s["flowing"], s["rate_lps"] = lit > 0, lit / dt
        if p["fx"]:                                   # render-only record for water_fx; not part of the physical state
            jets = lq.__dict__.setdefault("jets", {})
            if lit > 0:
                jets[self.name] = dict(top=[float(x) for x in inp["outlet"][0]], rate_lps=lit / dt, temp_c=float(temp), into=s["into"],
                                       pattern=p["fx_pattern"], radius=float(p["fx_radius"]))
            else:
                jets.pop(self.name, None)
        return dict(stream=lit > 0)


@register
class FingerOximeter(Behavior):
    """Finger-clip oximeter: the power key switches it on and the screen shows "--" while searching for a signal; when the resident's
    fingertip frame is in the clamp region and the upper shell presses on the finger (opening angle within clamp_deg) for measure_s
    seconds in a row, it shows that person's SpO2 and pulse rate; off_s seconds after the finger is removed it switches off. Readings come
    from values (the resident's profile) and can be changed with the command set."""
    every_s = 0.01
    contract = ("The asset needs a hinge joint of the upper shell (0 is closed), a power key joint and a clamp frame mouth (z axis the "
                "direction the finger goes in). The resident side supplies fingertip frames (origin at the middle of the finger pad).")
    inputs = dict(lid=In("joint_pos", "upper shell hinge"), button=In("joint_pos", "power key"), mouth=In("frame_pose", "clamp frame"),
                  fingers=In("frame_pose", "{person: fingertip frame}", many=True, required=False), t=In("time"))
    outputs = dict(screen=Out("image", "OLED picture (path of a freshly drawn image, relative to the repository; off when switched off)"), backlight=Out("emission", "screen brightness"),
                   text=Out("text", "text on the screen (timeline only)"))
    params = dict(values=({}, "", "{person: [SpO2 %, pulse rate beats/min]}"), measure_s=(8.0, "s", "time from clamping to the reading"),
                  off_s=(8.0, "s", "time after the finger is removed until it switches off"),
                  idle_off_s=(16.0, "s", "time until it switches off when no finger is clamped after power on"),
                  region=([0.007, 0.006, 0.013], "m", "half sizes of the clamp region in the mouth frame"),
                  clamp_deg=([2.5, 22.0], "°", "opening angle range with the shell pressing on a finger (below: clamping air; above: forced open)"),
                  press_frac=(0.6, "", "power key travel beyond this fraction counts as pressed"), low_spo2=(90, "%", "alarm below this"),
                  images=(True, "", "whether to output screen pictures (needs PIL)"))
    observables = dict(on=Obs("bool", "", "whether it is on"), on_finger=Obs("bool", "", "whether it is clamped on someone's finger now"),
                       who=Obs("str", "", "whose finger it clamps, empty if none"),
                       measuring=Obs("bool", "", "clamped and waiting for the reading"), spo2=Obs("int", "%", "SpO2 on the screen, 0 if none"),
                       pulse=Obs("int", "beats/min", "pulse rate on the screen, 0 if none"),
                       text=Obs("str", "", "screen text: empty (off), '--' (searching), '97 72'"), alarm=Obs("bool", "", "reading below low_spo2 (it beeps)"),
                       lid_deg=Obs("float", "°", "opening angle of the upper shell"), reading_count=Obs("int", "times", "number of valid readings shown"),
                       readings=Obs("list", "", "each reading: [time s, person, SpO2, pulse rate]"), press_count=Obs("int", "times", "number of power key presses"))

    def setup(self, info):
        self.rest, self.end = travel(info["button"], "auto", self.name)
        self.names = list(info.get("fingers", {}) or {})
        bad = set(self.p["values"]) - set(self.names)
        if bad and self.names:
            raise BindingError(f"behaviour {self.name} (FingerOximeter): {sorted(bad)} in values are not in fingers ({self.names})")
        self._img_key, self._img = None, None
        self.s.update(on=False, on_finger=False, who="", measuring=False, spo2=0, pulse=0, text="", alarm=False, lid_deg=0.0, reading_count=0, readings=[],
                      press_count=0, _vals={k: [int(v[0]), int(v[1])] for k, v in self.p["values"].items()}, _pressed=False, _since=-1.0, _gone=-1.0, _on_t=-1.0)
        return dict(screen="off", backlight=0.0, text="")

    def _finger(self, inp):
        hx, hy, hz = self.p["region"]
        for n, fp in (inp.get("fingers") or {}).items():
            l = _local(inp["mouth"], fp[0])
            if abs(l[0]) < hx and abs(l[1]) < hy and abs(l[2]) < hz:
                return n
        return ""

    def step(self, inp, dt):
        s, p, t = self.s, self.p, inp["t"]
        s["lid_deg"] = round(math.degrees(inp["lid"]), 2)
        f = _frac(inp["button"], self.rest, self.end)
        if f > p["press_frac"] and not s["_pressed"]:
            s["_pressed"] = True
            s["press_count"] += 1
            if not s["on"]:
                s.update(on=True, _on_t=t, _gone=t, text="--")
        elif f < 0.3:
            s["_pressed"] = False
        who = self._finger(inp)
        clamped = p["clamp_deg"][0] <= s["lid_deg"] <= p["clamp_deg"][1]
        on_f = bool(who) and clamped
        s.update(on_finger=on_f, who=who if on_f else "")
        if s["on"]:
            if on_f:
                if s["_since"] < 0:
                    s["_since"] = t
                s["_gone"] = -1.0
                if s["spo2"] == 0:
                    s["measuring"] = True
                    if t - s["_since"] >= p["measure_s"]:
                        v = s["_vals"].get(who)
                        if v:
                            s.update(spo2=v[0], pulse=v[1], measuring=False, text=f"{v[0]} {v[1]}", alarm=v[0] < p["low_spo2"])
                            s["reading_count"] += 1
                            s["readings"].append([round(t, 2), who, v[0], v[1]])
                            del s["readings"][:-60]
            else:
                if s["_gone"] < 0:
                    s["_gone"] = t
                s.update(_since=-1.0, measuring=False, spo2=0, pulse=0, alarm=False, text="--")
                lim = p["off_s"] if s["reading_count"] or s["_on_t"] < s["_gone"] else p["idle_off_s"]
                if t - s["_gone"] >= lim:
                    s.update(on=False, text="", _gone=-1.0)
        out = dict(backlight=1.0 if s["on"] else 0.0, text=s["text"])
        if p["images"]:
            key = (s["text"], s["alarm"])
            if key != self._img_key:
                self._img_key = key
                try:
                    from roboaide.render.device_screens import oximeter_screen_file
                    self._img = oximeter_screen_file(s["spo2"], s["pulse"], on=s["on"], alarm=s["alarm"])
                except Exception:
                    self._img = None
            out["screen"] = self._img or ("off" if not s["on"] else "")
        return out

    def command(self, verb, inp, target=None, spo2=None, pulse=None, **kw):
        if verb == "set":
            if target is None and len(self.names) == 1:
                target = self.names[0]
            if target not in self.names:
                return dict(ok=False, reason=f"no such person {target!r}; existing: {self.names}")
            old = self.s["_vals"].get(target, [97, 72])
            self.s["_vals"][target] = [int(spo2 if spo2 is not None else old[0]), int(pulse if pulse is not None else old[1])]
            return dict(ok=True)
        return super().command(verb, inp)


@register
class FollowValue(Behavior):
    """Make a joint follow a public value: value in [lo, hi] maps linearly to the two ends of the joint's travel, and a spring pulls the
    joint there (water-level window float, indicator flag)."""
    every_s = 0.01
    contract = "A slide or hinge joint with limits (lo maps to the end nearer qpos0); the joint itself needs enough damping."
    inputs = dict(value=In("observable", "value to follow (a number)"), joint=In("joint_pos", "driven joint"))
    outputs = dict(spring=Out("joint_spring", "bound to the same joint"))
    params = dict(lo=(0.0, "", "lower end of value"), hi=(1.0, "", "upper end of value"), stiffness=(200.0, "N/m or N·m/rad", "spring stiffness"))
    observables = dict(frac=Obs("float", "", "fraction of value within [lo, hi]"), target=Obs("float", "m or rad", "position the joint is pulled to"),
                       pos=Obs("float", "m or rad", "actual joint position"))

    def setup(self, info):
        self.a, self.b = travel(info["joint"], "auto", self.name)
        need_stable(f"behaviour {self.name} (FollowValue)", info["joint"], self.p["stiffness"], info["dt"])
        self.s.update(frac=0.0, target=self.a, pos=info["joint"]["pos"])
        return dict(spring=(self.p["stiffness"], self.a))

    def step(self, inp, dt):
        s, p = self.s, self.p
        fr = _frac(float(inp["value"]), p["lo"], p["hi"])
        tgt = self.a + fr * (self.b - self.a)
        s["frac"], s["pos"] = fr, inp["joint"]
        if abs(tgt - s["target"]) > 1e-5:
            s["target"] = tgt
            return dict(spring=(p["stiffness"], tgt))


@register
class Hanging(_Attach):
    """Something hanging on hooks, held by a breakable constraint. A hook can only hold up: when the constraint has to pull the item
    down (someone lifts it) by more than lift_force, or the total constraint force exceeds break_force (yanked), it comes off.
    Bringing the item's loop frame to any hook frame (within tolerance) hangs it again, locked at the pose of that moment."""
    contract = ("The item is a body with a freejoint; the scene has a weld constraint (written body1=body carrying the hook or world, "
                "body2=item). Frame loop is on the item's hanging loop, hook on the hook; to hang on several hooks, all of them must be on "
                "the constraint's body1, and capture must be bound.")
    inputs = dict(force=In("constraint_force", "weld constraint"), loop=In("frame_pose", "frame loop on the item's hanging loop (or the item body)"),
                  hooks=In("frame_pose", "hook frames (one or more)", many=True))
    # While attached, release depends only on the weld force. Read fresh
    # geometry when the next update starts detached, including after restore.
    _read_if = dict.fromkeys(('loop', 'hooks'), ((), lambda b, inp: not b.s["hanging"]))
    params = dict(lift_force=(0.5, "N", "comes off when the constraint pulls the item down harder than this (lifted)"),
                  break_force=(25.0, "N", "comes off when the total constraint force exceeds this (yanked off)"),
                  tol=(0.015, "m", "distance tolerance between loop and hook when hung back"),
                  rearm=(0.04, "m", "after coming off, it must be taken this far away before it can hang again"),
                  hold_s=(0.02, "s", "the threshold must be exceeded this long to come off"),
                  max_speed=(0.15, "m/s", "the item must move slower than this when hung back"))
    observables = dict(hanging=Obs("bool", "", "whether it hangs"), hook=Obs("str", "", "hook it hangs on (key or index in the binding), empty if not hanging"),
                       release_count=Obs("int", "times", "total removals"), hang_count=Obs("int", "times", "total times hung back"))

    def setup(self, info):
        on = self._setup(info, "loop", info["hooks"])
        if len(self.keys) > 1 and "capture" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Hanging): with several hooks bound, capture (the same weld constraint) must be bound too, "
                               f"otherwise hanging it back pulls it to the original hook")
        self.s.update(hanging=on, hook=str(self.keys[0]) if on else "", release_count=0, hang_count=0, _over=0.0, _away=False, _grace=0.0, _last=None)

    def step(self, inp, dt):
        s, p = self.s, self.p
        if s["hanging"]:
            fx, fy, fz = inp["force"]
            if s["_grace"] > 0:
                s["_grace"] -= dt
            elif -fz > p["lift_force"] or fx * fx + fy * fy + fz * fz > p["break_force"] ** 2:
                s["_over"] += dt
                if s["_over"] >= p["hold_s"]:
                    s.update(hanging=False, hook="", release_count=s["release_count"] + 1, _over=0.0, _away=False)
                    return dict(weld=False)
            else:
                s["_over"] = 0.0
            return None
        hooks = inp["hooks"]
        seats = list(hooks.values()) if isinstance(hooks, dict) else hooks
        if not s["_away"]:
            s["_away"] = self._dist(inp["loop"], seats) > p["rearm"]
            return None
        i = self._near(inp["loop"], seats, p["tol"], 180.0, dt)
        if i is not None:
            s.update(hanging=True, hook=str(self.keys[i]), hang_count=s["hang_count"] + 1, _grace=0.1, _last=None)
            return dict(capture=True, weld=True) if "capture" in self._bind else dict(weld=True)


@register
class Heater(Behavior):
    """Heater: valve opening or a switch sets the output power. With node it heats that heat node directly (radiator -> room air);
    with surface bound it is a heating surface (cup warmer, hot plate) whose heat goes to the containers whose bottom is on it.
    power_level (a number, e.g. an induction hob zone's 0-9 level) sets the output as power_level / level_max. A list observable
    (the hob's levels / active lists) is read at position index, for switch and power_level alike. The glow follows the output
    fraction (0-1)."""
    every_s = 0.05
    fields = ("heat",)
    contract = ("Valve joint with limits (closed position is the limit nearest qpos0); a heating surface needs a frame surface (centre of "
                "the surface, z up).")
    inputs = dict(valve=In("joint_pos", "valve/knob joint", required=False), switch=In("observable", "switch state (bool, or a list read at index)", required=False),
                  power_level=In("observable", "power level (number, or a list read at index), scaled by level_max", required=False),
                  surface=In("frame_pose", "frame surface at the centre of the heating surface", required=False))
    outputs = dict(glow=Out("emission", "indicator/heating element"))
    params = dict(watts=(1000.0, "W", "heat output fully open"), node=(None, "", "heat node heated directly (e.g. room_air)"), radius=(0.06, "m", "heating surface radius"),
                  height=(0.04, "m", "a container bottom within this height above the surface counts as on it"),
                  level_max=(9.0, "", "power_level at full output"),
                  index=(None, "", "position to read in list observables (switch, power_level)"),
                  min_level=(0.0, "", "dead band: a valve opening below this fraction counts as closed (a valve that creeps a hair does not "
                                      "switch the heater on)"))
    observables = dict(on=Obs("bool", "", "whether it gives heat"), level=Obs("float", "", "opening 0–1"), output_w=Obs("float", "W", "current heat output"))

    def setup(self, info):
        p = self.p
        if ("surface" in self._bind) == bool(p["node"]):
            raise BindingError(f"behaviour {self.name} (Heater): either the parameter node or the binding surface, not both and not neither")
        if not any(k in self._bind for k in ("valve", "switch", "power_level")):
            raise BindingError(f"behaviour {self.name} (Heater): bind at least one of valve, switch and power_level")
        self.v = travel(info["valve"], "auto", self.name) if "valve" in info else None
        self.s.update(on=False, level=0.0, output_w=0.0)

    def _pick(self, v):
        if isinstance(v, (list, tuple)):
            if self.p["index"] is None:
                raise BindingError(f"behaviour {self.name} (Heater): a list observable needs the parameter index")
            return v[int(self.p["index"])]
        return v

    def step(self, inp, dt):
        s, p = self.s, self.p
        lvl = min(max((inp["valve"] - self.v[0]) / (self.v[1] - self.v[0]), 0.0), 1.0) if self.v else 1.0
        if lvl < p["min_level"]:
            lvl = 0.0
        if "power_level" in inp:
            lvl *= min(max(float(self._pick(inp["power_level"]) or 0.0) / float(p["level_max"]), 0.0), 1.0)
        if "switch" in inp and not self._pick(inp["switch"]):
            lvl = 0.0
        w = p["watts"] * lvl
        if p["node"]:
            self.f["heat"].set_power(p["node"], w, self.name)
        else:
            self.f["heat"].set_surface(self.name, inp["surface"][0], p["radius"], p["height"], w)
        s.update(on=w > 0, level=lvl, output_w=w)
        return dict(glow=round(lvl, 2))


@register
class Inventory(Behavior):
    """Countable contents (pill organizer cells, pill bottles, tissue boxes): small things such as pills are not bodies, only counted.
    Taken out with World.command(name, 'take', compartment=..., item=..., n=1, by='robot'): the cell's lid must be open and the taker's
    frame must reach the cell's frame. put puts things back."""
    every_s = 0.01
    contract = ("Each cell should have a lid joint (rest position counts as closed) and a frame access (at the cell opening); each taker "
                "(gripper tip, the resident's hand) supplies a frame. Conditions that are not bound are not checked.")
    inputs = dict(lids=In("joint_pos", "{cell: lid joint}", required=False, many=True), access=In("frame_pose", "{cell: frame access at the opening}", required=False, many=True),
                  takers=In("frame_pose", "{who: frame on the hand/gripper}", required=False, many=True), t=In("time"))
    params = dict(compartments=({}, "items", "{cell: {item: initial count}}"), open_frac=(0.3, "", "lid opened beyond this fraction of travel counts as open"),
                  reach=(0.06, "m", "how close the hand must be to the cell opening to take something"))
    observables = dict(counts=Obs("dict", "items", "{cell: {item: count left}}"), total=Obs("int", "items", "total count left"), open=Obs("dict", "", "{cell: whether the lid is open}"),
                       taken=Obs("dict", "items", "{who: {item: total taken}}"), log=Obs("list", "", "log: [time s, who, take/put, cell, item, count, success, reason]"))

    def setup(self, info):
        comps = self.p["compartments"]
        if not comps:
            raise BindingError(f"behaviour {self.name} (Inventory): parameter compartments must not be empty")
        for r in ("lids", "access"):
            bad = set(self._bind.get(r, {})) - set(comps) if isinstance(self._bind.get(r, {}), dict) else {"(must be a dict)"}
            if bad:
                raise BindingError(f"behaviour {self.name} (Inventory): in {r}, {sorted(bad)} are not cells in compartments {sorted(comps)}")
        self.lid = {k: travel(j, "auto", self.name) for k, j in info.get("lids", {}).items()}
        self.s.update(counts={c: dict(v) for c, v in comps.items()}, total=sum(sum(v.values()) for v in comps.values()),
                      open={c: c not in self.lid for c in comps}, taken={}, log=[])

    def step(self, inp, dt):
        for c, q in inp.get("lids", {}).items():
            r, e = self.lid[c]
            self.s["open"][c] = (q - r) / (e - r) > self.p["open_frac"]

    def command(self, verb, inp, compartment=None, item=None, n=1, by="robot", **kw):
        s = self.s
        if verb not in ("take", "put"):
            return super().command(verb, inp)
        reason = ""
        if compartment not in s["counts"]:
            reason = "no_compartment"
        elif not s["open"][compartment]:
            reason = "lid_closed"
        elif compartment in inp.get("access", {}) and by in inp.get("takers", {}):
            if float(np.linalg.norm(inp["takers"][by][0] - inp["access"][compartment][0])) > self.p["reach"]:
                reason = "out_of_reach"
        if not reason:
            box = s["counts"][compartment]
            item = item or next((k for k, v in box.items() if v > 0), None)
            if verb == "take":
                if item is None or box.get(item, 0) < n:
                    reason = "empty"
                else:
                    box[item] -= n
                    s["taken"].setdefault(by, {})[item] = s["taken"].get(by, {}).get(item, 0) + n
            elif item is None:
                reason = "no_item"
            else:
                box[item] = box.get(item, 0) + n
            s["total"] = sum(sum(v.values()) for v in s["counts"].values())
        s["log"].append([inp.get("t", 0.0), by, verb, compartment, item, n, not reason, reason])
        return dict(ok=not reason, reason=reason, item=item, n=n if not reason else 0)


def _xor(vals):
    r = False
    for v in vals:
        r ^= bool(v)
    return r


def _vals(x):
    return list(x.values()) if isinstance(x, dict) else list(x)


@register
class Lamp(Behavior):
    """Lamp: lit when switched on. When lit it adds illuminance to the light field and outputs its emission.
    Several bound switches combine by XOR (two-way switching); button binds a button's press_count, each press cycling off -> each
    brightness level -> off. With both bound, both must hold.
    dim (optional) binds a continuous dimmer reading, e.g. DetentIndex.angle_deg of a dimmer knob with dim_max=270: the brightness
    is multiplied by dim_min + (1 - dim_min) * clip(dim / dim_max, 0, 1). Unbound, nothing changes (bit-identical)."""
    every_s = 0.01
    fields = ("light",)
    inputs = dict(switch=In("observable", "on of the rocker switch(es) (one or more)", required=False, many=True),
                  button=In("observable", "press_count of the button", required=False),
                  dim=In("observable", "dimmer reading (number); scaled by dim_max to 0..1", required=False))
    outputs = dict(light=Out("emission", "name of the bulb/shade emitter"))
    params = dict(zones=({}, "lux", "{zone: illuminance added to this zone at full brightness}"), levels=([1.0], "", "brightness of each level (0–1)"),
                  color=([1.0, 0.9, 0.75], "", "light colour r,g,b"), initial_on=(False, "", "initial state when only button is bound"),
                  dim_max=(1.0, "", "dimmer reading at full brightness (270 for a knob angle in degrees)"),
                  dim_min=(0.1, "", "brightness at the dimmer's minimum (real dimmers do not go to zero)"))
    observables = dict(on=Obs("bool", "", "whether the switch is in the on state"), powered=Obs("bool", "", "always true: appliances are always powered"),
                       lit=Obs("bool", "", "whether it is lit"), brightness=Obs("float", "", "current brightness 0–1"))

    watch = ("switch", "button", "dim")

    def setup(self, info):
        p = self.p
        self.f["light"].add_lamp(self.name, p["zones"])
        if "switch" not in self._bind and "button" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Lamp): bind at least one of switch and button")
        self.s.update(on=False, powered=False, lit=False, brightness=0.0, _lvl=1 if p["initial_on"] else 0, _n=None)

    def step(self, inp, dt):
        s, p = self.s, self.p
        on, b = True, 1.0
        if "button" in inp:
            n = inp["button"]
            if s["_n"] is not None and n != s["_n"]:
                s["_lvl"] = (s["_lvl"] + (n - s["_n"])) % (len(p["levels"]) + 1)
            s["_n"] = n
            on = s["_lvl"] > 0
            b = p["levels"][s["_lvl"] - 1] if on else 0.0
        if "switch" in inp:
            on = on and _xor(_vals(inp["switch"]))
        if "dim" in inp and inp["dim"] is not None:
            f = min(max(float(inp["dim"]) / float(p["dim_max"]), 0.0), 1.0)
            b = b * (float(p["dim_min"]) + (1.0 - float(p["dim_min"])) * f)
        lit = on
        b = b if lit else 0.0
        if b != s["brightness"] or on != s["on"] or not s["powered"]:
            s.update(on=on, powered=True, lit=lit, brightness=b)
            self.f["light"].set_level(self.name, b)
            return dict(light=[b] + list(p["color"]))


@register
class OnOffAppliance(Behavior):
    """Appliance with one on/off control (a fan, a radio, a white-noise machine, a cooker hood, an exhaust fan).
    - Controls: several bound rocker switches combine by XOR, like Lamp. A bound button's press_count toggles it on each press. With
      both bound, both must hold.
    - While running (it is on: appliances are always powered) its watts observable reports the power it uses.
    - Optional spinning part, either a velocity actuator (spin: its ctrl is set to rpm in rad/s while running, 0 when stopped), or a
      plain hinge (spin_force: a torque drives it towards rpm, at most torque_max; needs spin_vel). When it stops, the part
      coasts on its own joint damping.
    - Optional emission (light: an indicator or display, [level, r, g, b]).
    - On each change between running and stopped it emits a sound event (sound_on / sound_off; an empty kind emits nothing) at the
      frame bound to at, or with no position.
    - levels: speed steps (fractions of rpm and watts). A button press cycles off -> each level -> off (a cooker hood's fan key
      with levels [0.6, 1.0]); a switch alone runs the first level. One level (the default) is a plain toggle.
    - sound_running (not empty): while running, a sound event of that kind every sound_period_s (a radio, a white-noise machine, a
      fan's hum): first at the start, or one period after the start sound if there is one. Its loudness goes from running_db_min to running_db with the volume input over 0..volume_max
      (a volume knob's DetentIndex.angle_deg); unbound, running_db."""
    every_s = 0.01
    feedback = ("spin_force",)
    fields = ("sound",)
    contract = ("Needs a control: the on of rocker switch(es) or the press_count of a button. A spinning part needs a hinge joint; "
                "with a velocity actuator on it bind spin, otherwise spin_force and spin_vel to the hinge.")
    inputs = dict(switch=In("observable", "on of the rocker switch(es) (one or more)", required=False, many=True),
                  button=In("observable", "press_count of the button; each press toggles", required=False),
                  spin_vel=In("joint_vel", "hinge of the spinning part (measures rpm; required with spin_force)", required=False),
                  at=In("frame_pose", "where its sounds come from", required=False),
                  volume=In("observable", "volume reading (number), scaled by volume_max to 0..1", required=False), t=In("time"))
    outputs = dict(spin=Out("actuator_target", "velocity actuator of the spinning part (target rad/s)", required=False),
                   spin_force=Out("joint_force", "hinge of the spinning part with no actuator: drive torque", required=False),
                   light=Out("emission", "indicator / display emitter, lit while running", required=False))
    params = dict(watts=(20.0, "W", "power drawn while running"), rpm=(0.0, "rpm", "speed of the spinning part while running"),
                  torque_max=(0.05, "N·m", "largest drive torque (spin_force only)"),
                  gain=(0.002, "N·m·s/rad", "drive torque per rad/s of speed error (spin_force only)"),
                  initial_on=(False, "", "initial state when only button is bound"), color=([1.0, 1.0, 1.0], "", "indicator colour r,g,b"),
                  sound_on=("power_on", "", "kind of the sound event when it starts running; empty for none"),
                  sound_off=("power_off", "", "kind of the sound event when it stops running; empty for none"),
                  loudness_db=(50.0, "dB(A)", "loudness of those sound events at 1 m"),
                  levels=([1.0], "", "speed / power steps as fractions (button cycles off -> each -> off)"),
                  sound_running=("", "", "kind of the repeated sound event while running; empty for none"),
                  sound_period_s=(5.0, "s", "interval of the running sound events"),
                  running_db=(55.0, "dB(A)", "running sound at full volume, at 1 m"), running_db_min=(30.0, "dB(A)", "running sound at the lowest volume"),
                  volume_max=(1.0, "", "volume reading at full volume (270 for a knob angle in degrees)"))
    observables = dict(on=Obs("bool", "", "whether the control is in the on state"), powered=Obs("bool", "", "always true: appliances are always powered"),
                       running=Obs("bool", "", "on"), rpm=Obs("float", "rpm", "speed of the spinning part (measured with spin_vel, else the target)"),
                       watts=Obs("float", "W", "power drawn now"), level=Obs("int", "", "current step, 0 when off (1..len(levels))"),
                       loudness_db=Obs("float", "dB(A)", "running sound now (0 when silent)"))

    def setup(self, info):
        p, b = self.p, self._bind
        if "switch" not in b and "button" not in b:
            raise BindingError(f"behaviour {self.name} (OnOffAppliance): bind at least one of switch and button")
        if "spin_force" in b and "spin_vel" not in b:
            raise BindingError(f"behaviour {self.name} (OnOffAppliance): spin_force needs spin_vel bound to the same hinge")
        if "spin" in b and "spin_force" in b:
            raise BindingError(f"behaviour {self.name} (OnOffAppliance): bind spin (actuator) or spin_force (plain hinge), not both")
        self.s.update(on=False, powered=False, running=False, rpm=0.0, watts=0.0, level=0, loudness_db=0.0,
                      _lvl=1 if p["initial_on"] else 0, _n=None, _w=0.0, _next=-1.0)
        out = {}
        if "spin" in b:
            out["spin"] = 0.0
        if "spin_force" in b:
            out["spin_force"] = 0.0
        if "light" in b:
            out["light"] = [0.0] + list(p["color"])
        return out

    def step(self, inp, dt):
        s, p, b = self.s, self.p, self._bind
        on, lvl = True, 1
        if "button" in inp:
            n = inp["button"]
            if s["_n"] is not None and n != s["_n"]:
                s["_lvl"] = (s["_lvl"] + (n - s["_n"])) % (len(p["levels"]) + 1)
            s["_n"] = n
            lvl = s["_lvl"]
            on = lvl > 0
        if "switch" in inp:
            on = on and _xor(_vals(inp["switch"]))
        run = bool(on)
        frac = float(p["levels"][lvl - 1]) if run else 0.0
        w_target = float(p["rpm"]) * frac * TWO_PI / 60.0
        out = {}
        if "spin_vel" in inp:
            w = float(inp["spin_vel"])
            s["_w"] = w
            s["rpm"] = abs(w) * 60.0 / TWO_PI
        else:
            s["rpm"] = float(p["rpm"]) * frac
        if "spin_force" in b:
            g = stable_gain(p["gain"], inp.get("spin_force.m_eff"), dt)   # within what the spinning part's inertia allows at this rate
            out["spin_force"] = max(-p["torque_max"], min(p["torque_max"], g * (w_target - s["_w"]))) if run else 0.0
        pos = inp["at"][0] if "at" in inp else None
        level = lvl if run else 0
        if run != s["running"] or on != s["on"] or not s["powered"] or level != s["level"]:
            if run != s["running"]:
                kind = p["sound_on"] if run else p["sound_off"]
                if kind:
                    self.f["sound"].emit(self.name, kind, position=pos, loudness_db=p["loudness_db"])
                s["_next"] = (inp["t"] + (float(p["sound_period_s"]) if kind else 0.0)) if run else -1.0      # after a start sound, the first running one a period later
            if "spin" in b:
                out["spin"] = w_target
            if "light" in b and run != s["running"]:
                out["light"] = [1.0 if run else 0.0] + list(p["color"])
            s.update(on=bool(on), powered=True, running=run, level=level, watts=float(p["watts"]) * frac)
        if p["sound_running"] and run:
            v = 1.0
            if "volume" in inp and inp["volume"] is not None:
                v = min(max(float(inp["volume"]) / float(p["volume_max"]), 0.0), 1.0)
            s["loudness_db"] = float(p["running_db_min"]) + (float(p["running_db"]) - float(p["running_db_min"])) * v
            if inp["t"] >= s["_next"] - 1e-9:
                self.f["sound"].emit(self.name, p["sound_running"], position=pos, loudness_db=s["loudness_db"])
                s["_next"] = inp["t"] + float(p["sound_period_s"])
        else:
            s["loudness_db"] = 0.0
        return out or None


@register
class Latch(Behavior):
    """Door latch / magnetic catch / door closer.
    Bolt (handles and door_range bound): when the door is shut and the handles are released, the door's limits are narrowed to the
    closed position and it cannot be pushed open; it opens only when a handle is pressed beyond release_angle.
    Magnetic catch (magnet_torque > 0, door_spring bound): within magnet_range a spring pulls the door back to closed; the largest
    holding torque is magnet_torque, and pulled past it, it lets go.
    Door closer (closer_torque > 0, door_force bound): while the door is open there is a constant closing torque."""
    contract = ("The asset needs a door (or cabinet door, drawer) joint; with a bolt also handle joints (one each inside and outside is "
                "fine). The closed position defaults to the limit nearest qpos0.")
    inputs = dict(door=In("joint_pos", "door joint"), handles=In("joint_pos", "handle joints (one or more; any pressed releases the bolt)", required=False, many=True),
                  lock=In("observable", "deadlock state (bool); when true the handles do nothing", required=False))
    outputs = dict(door_range=Out("joint_range", "door limits, bound to the door joint (required with a bolt)", required=False),
                   door_spring=Out("joint_spring", "spring of the magnetic catch, bound to the door joint", required=False),
                   door_force=Out("joint_force", "door closer torque, bound to the door joint", required=False))
    params = dict(release_angle=(0.44, "rad", "pressing a handle beyond this angle retracts the bolt (about 25°)"),
                  tol=(0.012, "rad or m", "the door counts as shut only this close to the closed position"),
                  play=(0.004, "rad or m", "play left when locked"), magnet_torque=(0.0, "N·m or N", "largest holding torque of the magnetic catch, 0 means none"),
                  magnet_range=(0.02, "rad or m", "range in which the magnetic catch acts"), closer_torque=(0.0, "N·m or N", "closing torque of the door closer, 0 means none"),
                  open_tol=(0.05, "rad or m", "opened this far counts as \"open\""), closed=("auto", "", "closed position: auto / lo / hi / a number"))
    observables = dict(latched=Obs("bool", "", "whether held by the bolt or the magnetic catch"), open=Obs("bool", "", "whether the door is open (beyond open_tol)"),
                       open_frac=Obs("float", "", "opening as a fraction of full travel"), handle_down=Obs("bool", "", "whether a handle is pressed"),
                       open_count=Obs("int", "times", "total changes from closed to open"))

    def setup(self, info):
        j, p = info["door"], self.p
        self.closed, self.far = travel(j, p["closed"], self.name)
        self.dir = 1.0 if self.far > self.closed else -1.0
        self.h0 = [h["qpos0"] for h in info.get("handles", [])] if isinstance(info.get("handles", []), list) else None
        if self.h0 is None:
            raise BindingError(f"behaviour {self.name} (Latch): handles must be a list of joint names")
        self.bolt = bool(self.h0) and "door_range" in self._bind
        if self.h0 and not self.bolt:
            raise BindingError(f"behaviour {self.name} (Latch): with handles bound, door_range (door joint) must be bound too, otherwise the door cannot be locked")
        lo, hi = j["range"]
        self.locked_range = (lo, self.closed + p["play"]) if self.dir > 0 else (self.closed - p["play"], hi)
        x = (j["pos"] - self.closed) * self.dir
        if p["magnet_torque"] > 0:
            if "door_spring" not in self._bind:
                raise BindingError(f"behaviour {self.name} (Latch): magnet_torque > 0 needs door_spring (door joint) bound")
            need_stable(f"behaviour {self.name} (Latch)", j, p["magnet_torque"] / p["magnet_range"], info["dt"])
        if p["closer_torque"] > 0 and "door_force" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Latch): closer_torque > 0 needs door_force (door joint) bound")
        latched = x < p["tol"] and (self.bolt or p["magnet_torque"] > 0)
        self.s.update(latched=latched, open=x > p["open_tol"], open_frac=x / abs(self.far - self.closed), handle_down=False, open_count=0, _mag=False)
        return dict(door_range=self.locked_range) if self.bolt and latched else None

    def step(self, inp, dt):
        s, p = self.s, self.p
        x = (inp["door"] - self.closed) * self.dir
        out = None
        if self.bolt:
            hs = inp["handles"]
            down = any(abs(h - h0) > p["release_angle"] for h, h0 in zip(hs, self.h0)) and not inp.get("lock", False)
            s["handle_down"] = down
            if s["latched"]:
                if down:
                    s["latched"] = False
                    out = dict(door_range=None)
            elif x < p["tol"] and not down:
                s["latched"] = True
                out = dict(door_range=self.locked_range)
        if p["magnet_torque"] > 0:
            near = x < p["magnet_range"]
            if near != s["_mag"]:
                s["_mag"] = near
                out = out or {}
                out["door_spring"] = (p["magnet_torque"] / p["magnet_range"] if near else 0.0, self.closed)
            if not self.bolt:
                s["latched"] = near
        if p["closer_torque"] > 0:
            out = out or {}
            out["door_force"] = -self.dir * p["closer_torque"] if x > 0.002 else 0.0
        is_open = x > p["open_tol"]
        if is_open and not s["open"]:
            s["open_count"] += 1
        s["open"] = is_open
        s["open_frac"] = x / abs(self.far - self.closed)
        return out


def necked_retained(R, H, r_m, h_n, tilt, n=48):
    """Largest volume (m³) the body of a narrow-necked bottle still holds at tilt (rad, 0 is opening up). The body is a straight cylinder
    of radius R and inner height H; the mouth is on the axis, its rim h_n above the top of the body, mouth radius r_m. The surface is
    the horizontal plane through the lowest point of the rim; water in the neck and shoulder is not counted (1–3% conservative).
    Body coordinates: z along the axis from the bottom, x towards the side the mouth tilts down to. The height of point (x, z) is
    z·cosθ − x·sinθ and the lowest rim point is (r_m, H + h_n), so the wet part of each cross section is the circular segment
    x > x0(z) = (z·cosθ − h0) / sinθ, integrated numerically along z (midpoint rule with n slices; error below 0.2% for n=48)."""
    if tilt <= 1e-4:
        return math.pi * R * R * H
    st, ct = math.sin(tilt), math.cos(tilt)
    if st < 1e-6:
        return 0.0
    h0 = (H + h_n) * ct - r_m * st
    dz = H / n
    v = 0.0
    for i in range(n):
        x0 = ((i + 0.5) * dz * ct - h0) / st
        if x0 <= -R:
            v += math.pi * R * R
        elif x0 < R:
            v += R * R * math.acos(x0 / R) - x0 * math.sqrt(R * R - x0 * x0)
    return v * dz


@register
class NeckedFlask(LiquidContainer):
    """Narrow-necked bottle (vacuum flask liner): holding, keeping warm and pouring go through the liquid and heat fields as in
    LiquidContainer; only the geometry differs:
    · how much it holds follows "straight body + narrow mouth on the axis" (necked_retained): half a bottle pours only when tilted nearly
      horizontal, where the straight-cylinder model pours at 60°;
    · water falls vertically from the lowest point of the rim (mouth radius mouth_radius), and water poured into it from another
      container is caught only within the mouth radius;
    · the flow limit q_max is the average of the glugging pour from a narrow mouth.
    Stoppered (closed true) no water comes out and heat loss uses closed_loss_w_per_k; open it uses loss_w_per_k. Water poured out
    carries the bottle's contents and temperature (the liquid field's stream)."""
    contract = ("The container needs a frame opening: origin at the centre of the rim, z axis pointing out of the mouth. The cavity is "
                "\"straight body (radius, height) + narrow neck (mouth_radius, neck_height)\"; the distance from the top of the body to the "
                "rim is neck_height. The stopper connects through the closed port (seated of SeatedLid / PressFitPlug, engaged of ThreadedCap).")
    params = dict(LiquidContainer.params, capacity_l=(2.0, "L", "capacity (of the body, the neck not counted)"), radius=(0.052, "m", "inner radius of the body"),
                  height=(0.236, "m", "inner height of the body"),
                  mouth_radius=(0.019, "m", "inner radius of the mouth"), neck_height=(0.056, "m", "height from the top of the body to the rim"),
                  c_dry=(380.0, "J/K", "heat capacity of the empty liner"), loss_w_per_k=(0.6, "W/K", "heat loss coefficient with the mouth open"),
                  closed_loss_w_per_k=(0.058, "W/K", "heat loss coefficient when stoppered"),
                  q_max=(0.06, "L/s", "largest outflow"))
    observables = dict(LiquidContainer.observables, pour_start_deg=Obs("float", "°", "tilt at which water starts to pour for the current amount (180 when empty)"))
    FIELD_TILT = math.radians(80.0)        # upper limit of the tilt reported to the liquid field: see the note in setup

    def setup(self, info):
        p = self.p
        if math.pi * p["radius"] ** 2 * p["height"] * 1e3 < p["capacity_l"] * 0.999:
            raise BindingError(f"behaviour {self.name}: capacity {p['capacity_l']} L is larger than the body volume from radius/height "
                               f"{math.pi * p['radius'] ** 2 * p['height'] * 1e3:.3f} L")
        if not 0 < p["mouth_radius"] <= p["radius"]:
            raise BindingError(f"behaviour {self.name}: mouth_radius must be between 0 and radius")
        # The container is registered in the liquid field by its mouth: the radius is the mouth's (catching and pouring points use it), and
        # the inner height is a very large fake value so the liquid field's own straight-cylinder pouring never triggers (it thinks the
        # container holds 3 times its capacity); all pouring is computed here with the necked-bottle geometry. The tilt reported to the
        # liquid field is capped at 80° (beyond 89° its formula would pour everything out).
        h_fake = 3.0 * p["capacity_l"] * 1e-3 / (math.pi * p["mouth_radius"] ** 2)
        self.f["liquid"].add_container(self.name, p["capacity_l"], p["mouth_radius"], h_fake, p["volume_l"], p["temp_c"], p["c_dry"], p["loss_w_per_k"],
                                       p["q_max"], p["drain"], body=info["opening"]["body"])
        self.lid0 = travel(info["lid"], "auto", self.name)[0] if "lid" in info else None
        self.s.update(volume_l=p["volume_l"], fill_frac=p["volume_l"] / p["capacity_l"], temp_c=p["temp_c"], too_hot=p["volume_l"] > 0 and p["temp_c"] > p["hot_c"],
                      tilt_deg=0.0, pouring=False, closed=False, poured_out_l=0.0, received_l=0.0, drunk_l=0.0, pour_start_deg=180.0, _pv=-1.0)
        self._mix()
        self._pose(info["opening"]["pos"], info["opening"]["mat"][:, 2])

    def _pose(self, pos, ax):
        """Report the mouth pose to the liquid field (tilt capped) and to the heat field (position of the bottom). Returns the real tilt (rad)."""
        p = self.p
        tilt = math.acos(max(-1.0, min(1.0, float(ax[2]))))
        axf = ax
        if tilt > self.FIELD_TILT:
            hn = math.hypot(ax[0], ax[1])
            s, c = math.sin(self.FIELD_TILT), math.cos(self.FIELD_TILT)
            axf = (ax[0] / hn * s, ax[1] / hn * s, c) if hn > 1e-9 else (s, 0.0, c)
        self.f["liquid"].set_pose(self.name, pos, axf)
        d = p["height"] + p["neck_height"]
        self.f["heat"].set_pos(self.name, [pos[0] - d * ax[0], pos[1] - d * ax[1], pos[2] - d * ax[2]])
        return tilt

    def _pour_start(self, v):
        """Tilt (degrees) at which water starts to pour for amount v (L): bisection on necked_retained."""
        p = self.p
        if v <= 1e-6:
            return 180.0
        lo, hi = 0.0, math.pi
        for _ in range(18):
            mid = (lo + hi) / 2
            if necked_retained(p["radius"], p["height"], p["mouth_radius"], p["neck_height"], mid, 24) * 1e3 < v:
                hi = mid
            else:
                lo = mid
        return math.degrees(hi)

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        pos, R = inp["opening"]
        ax = R[:, 2]
        tilt = self._pose(pos, ax)
        closed = self._closed(inp)
        if closed != s["closed"]:
            lq.set_closed(self.name, closed)
            self.f["heat"].link(self.name, self.f["heat"].p["ambient"], p["closed_loss_w_per_k"] if closed else p["loss_w_per_k"])
        c = lq.s["c"][self.name]
        pouring = False
        if c["V"] > 0 and not closed and tilt > 0.05:
            excess = c["V"] - necked_retained(p["radius"], p["height"], p["mouth_radius"], p["neck_height"], tilt) * 1e3
            if excess > 1e-7:
                q = min(excess, max(excess * dt / lq.p["tau"], 1e-5), p["q_max"] * dt)
                hn = math.hypot(ax[0], ax[1])
                e = p["mouth_radius"] + 0.005                  # 5 mm beyond the lowest rim point (same convention as the liquid field's straight-cylinder pouring)
                pp = [pos[0] + ax[0] / hn * e * ax[2], pos[1] + ax[1] / hn * e * ax[2], pos[2] - e * hn]
                T = lq.temp(self.name)
                lq.remove(self.name, q)
                c["out_l"] += q
                lq.stream(pp, q, T, source=self.name)
                pouring = True
        c["pouring"] = pouring
        T = lq.temp(self.name)
        if abs(c["V"] - s["_pv"]) > 2e-3:                      # recompute the pour start angle only after the amount changed by more than 2 mL
            s["_pv"] = c["V"]
            s["pour_start_deg"] = round(self._pour_start(c["V"]), 1)
        s.update(volume_l=c["V"], fill_frac=c["V"] / p["capacity_l"], temp_c=T, too_hot=c["V"] > 1e-4 and T > p["hot_c"], tilt_deg=math.degrees(tilt),
                 pouring=pouring, closed=closed, poured_out_l=c["out_l"], received_l=c["in_l"])
        self._mix()
        return dict(level=round(s["fill_frac"], 2), steam=c["V"] > 1e-3 and T > p["steam_c"] and not closed)


TWO_PI = 2.0 * math.pi


@register
class OneWayDrive(Behavior):
    """One-way drive (pedal spin-dryer bucket, ratchet crank of a manual bed, lifebuoy reel): the input drives the output when turning
    forward; when the input stops or turns back, the output coasts on by inertia.
    In the asset the angle of "output relative to input" is a separate joint, clutch; at the moment it starts to go back, this behaviour
    moves its lower limit to the tooth just passed (one tooth is 360°/teeth, leaving backlash of return), and from then on the drive is
    MuJoCo's own joint limit (solved implicitly, hard). While the relative angle keeps growing (freewheeling) nothing is written, so
    with body sleep on it does not keep waking things."""
    every_s = 0.0
    contract = ("Needed: a clutch joint (angle of output relative to input, positive = output ahead; give it a very large travel in the "
                "asset, e.g. -1°…1e9°) and the output's own joint to the frame (for the speed). Optional: a pedal/crank joint (with limits, "
                "to count complete strokes). How the input is coupled to the pedal (gear ratio) is an equality constraint in the asset, not "
                "this behaviour's business.")
    inputs = dict(clutch=In("joint_pos", "joint of the output relative to the input"), output=In("joint_vel", "joint of the output (basket) to the frame"),
                  pedal=In("joint_pos", "pedal joint", required=False), t=In("time"))
    outputs = dict(limit=Out("joint_range", "limits of the clutch joint, bound to the same joint"))
    params = dict(teeth=(24, "teeth/turn", "number of ratchet teeth"), backlash=(0.5, "°", "return play on a tooth when engaged"),
                  press_frac=(0.8, "", "pedal travel fraction above this counts as one full stroke"),
                  release_frac=(0.25, "", "below this counts as released"), spin_rpm=(60.0, "rpm", "output faster than this counts as spinning"),
                  stop_rpm=(3.0, "rpm", "below this counts as stopped"))
    observables = dict(rpm=Obs("float", "rpm", "current speed of the output (basket), positive forward"), peak_rpm=Obs("float", "rpm", "highest speed seen"),
                       spinning=Obs("bool", "", "speed above spin_rpm"), revs=Obs("float", "turns", "total forward turns of the output"),
                       pedal_frac=Obs("float", "", "current pedal travel fraction 0–1"), pedal_count=Obs("int", "times", "number of full strokes"),
                       engaged=Obs("bool", "", "the ratchet is engaged now (the input is driving the output)"),
                       clicks=Obs("int", "times", "total teeth passed by the ratchet (clicks while freewheeling)"),
                       coast_s=Obs("float", "s", "time from the latest pedal release to the basket stopping; while still turning, the time so far; 0 if never pedalled"),
                       last_release_rpm=Obs("float", "rpm", "speed at the moment of the latest pedal release"))

    def setup(self, info):
        j = info["clutch"]
        if j["type"] != "hinge":
            raise BindingError(f"behaviour {self.name} (OneWayDrive): clutch joint {j['name']!r} must be a hinge joint")
        self.pitch = TWO_PI / float(self.p["teeth"])
        self.back = math.radians(self.p["backlash"])
        self.q0 = float(j["pos"])
        self.pd = travel(info["pedal"], "auto", self.name) if "pedal" in info else None
        self.s.update(rpm=0.0, peak_rpm=0.0, spinning=False, revs=0.0, pedal_frac=0.0, pedal_count=0, engaged=False, clicks=0, coast_s=0.0, last_release_rpm=0.0,
                      _tooth=0, _lo=self.q0 - self.back, _prev=self.q0, _down=False, _coast=False, _t0=0.0)
        return dict(limit=(self.q0 - self.back, self.q0 + 1e7))

    def step(self, inp, dt):
        s, p = self.s, self.p
        q, w, t = inp["clutch"], inp["output"], inp["t"]
        rpm = w * 60.0 / TWO_PI
        s["rpm"] = rpm
        s["peak_rpm"] = max(s["peak_rpm"], rpm)
        s["spinning"] = rpm > p["spin_rpm"]
        if w > 0:
            s["revs"] += w * dt / TWO_PI
        k = int(math.floor((q - self.q0) / self.pitch + 1e-9))
        if k > s["_tooth"]:
            s["clicks"] += k - s["_tooth"]
            s["_tooth"] = k
        s["engaged"] = q - s["_lo"] < 1.5e-3
        out = None
        if q < s["_prev"] - 1e-9:                                   # relative angle starts going back: the pawl drops into the tooth just passed
            lo = self.q0 + k * self.pitch - self.back
            if lo > s["_lo"] + 1e-9:
                s["_lo"] = lo
                out = dict(limit=(lo, lo + 1e7))
        s["_prev"] = q
        if self.pd is not None:
            f = _frac(inp["pedal"], self.pd[0], self.pd[1])
            s["pedal_frac"] = f
            if f > p["press_frac"] and not s["_down"]:
                s["_down"] = True
                s["pedal_count"] += 1
            if f < p["release_frac"] and s["_down"]:
                s.update(_down=False, _coast=True, _t0=t, last_release_rpm=rpm)
        if s["_coast"]:
            s["coast_s"] = t - s["_t0"]
            if abs(rpm) < p["stop_rpm"]:
                s["_coast"] = False
        return out

    def command(self, verb, inp, **kw):
        if verb == "reset_counts":
            self.s.update(peak_rpm=0.0, pedal_count=0, revs=0.0, clicks=0)
            return dict(ok=True)
        return super().command(verb, inp)


# Oxygen concentrator
@register
class OxygenConcentrator(Behavior):
    """Household molecular-sieve oxygen concentrator. It runs when switched on: the flow is set by the opening of the needle
    valve knob, and the gas lifts the ball in the flowmeter. The ball is a real body; on every step this only applies the gas's lift to
    its joint, F = m·g·(Q / Q_eq(h))², Q_eq(h) = q_fs·(h + h0)/(H + h0) (the tapered tube widens upwards, so the same flow lifts less);
    the height where the lift balances the ball's weight (real gravity, which changes if the machine tilts) is the reading. After
    power on the tank takes a few seconds to build pressure (the ball rises slowly), and each sieve tower switch every cycle_s makes the
    flow falter slightly (the ball dips with it).
    Oxygen passes the humidifier bottle (which must be seated, water between the two lines) to the nasal cannula. Waste heat goes to
    the heat field, and the humidifier water slowly decreases with the gas delivered."""
    every_s = 0.0
    fields = ("heat", "liquid")
    contract = ("The asset needs: a power rocker (handled by BistableRocker; its on is read here), a flow knob joint (with limits, the lower "
                "limit closed), a slide joint of the ball (with limits, axis up, lower limit at the ball seat). To judge the humidifier: frames "
                "cup_seat on the machine and seat on the cup (coinciding with x axes aligned when seated). For water use, parameter bottle "
                "names the cup's LiquidContainer.")
    inputs = dict(switch=In("observable", "on of the power rocker"), knob=In("joint_pos", "flow knob joint"), ball=In("joint_pos", "ball joint"),
                  body=In("body_pose", "machine body (for tilt)", required=False), seat=In("frame_pose", "cup_seat on the machine", required=False),
                  bottle=In("frame_pose", "seat on the humidifier cup", required=False),
                  tube=In("observable", "whether the nasal cannula is connected to the oxygen outlet (bool)", required=False), t=In("time"))
    outputs = dict(lift=Out("joint_force", "gas lift on the ball, bound to the ball joint"), led_power=Out("emission", "power indicator"),
                   led_low=Out("emission", "low water / low concentration indicator"),
                   led_alarm=Out("emission", "alarm indicator"), rocker_lamp=Out("emission", "illuminated rocker"), lcd=Out("text", "hour meter"),
                   bubbles=Out("visible", "bubbles in the humidifier"))
    params = dict(watts=(350.0, "W", "input power while running (320–400 W for a 5 L machine)"),
                  heat_node=("room_air", "", "heat node the waste heat goes to; None for none"), heat_frac=(0.9, "", "fraction of input power that becomes waste heat in the room"),
                  q_max=(5.5, "L/min", "flow with the knob fully open"), q_fs=(5.5, "L/min", "flow at which the ball reaches the top of its travel"),
                  h0=(0.008, "m", "how far below the ball seat the virtual zero of the tapered tube lies (sets the smallest readable flow)"),
                  ball_mass=(0.001, "kg", "ball mass (same as in the asset)"),
                  lift_cap=(4.0, "", "the lift is at most this many times the ball's weight (capped when the ball is far from equilibrium, so it is not shot away numerically)"),
                  rise_s=(1.5, "s", "time constant of pressure build-up after power on"), fall_s=(0.8, "s", "time constant of pressure release after power off"),
                  cycle_s=(6.0, "s", "sieve tower switching period"),
                  dip=(0.04, "", "fraction by which the flow dips at a switch"),
                  warm_s=(60.0, "s", "time constant of the oxygen concentration rise (real machines take 3–5 minutes to 90%; 60 s here, adjustable)"),
                  purity=(93.0, "%", "steady oxygen concentration"), bottle=(None, "", "name of the humidifier cup's LiquidContainer (container name in the liquid field); None ignores water"),
                  min_l=(0.09, "L", "minimum water line"), max_l=(0.18, "L", "maximum water line"), evap_ml_per_l=(0.042, "mL/L", "water carried away per litre of gas (about 5 mL/h at 2 L/min)"),
                  seat_tol=(0.003, "m", "cup rim centre within this distance of the seat counts as aligned"), seat_z=([-0.0012, 0.0016], "m", "allowed height of the cup rim relative to the seat"),
                  seat_turn=(-10.0, "°", "the cup counts as screwed tight only beyond this angle (0 is fully home)"),
                  period=(120.0, "°", "repeat period of the bayonet (120° for three starts)"), turn_lo=(-102.5, "°", "the angle is normalised to [turn_lo, turn_lo + period)"),
                  hours0=(0.0, "h", "initial value of the hour meter"), slow=(25, "steps", "logic other than the flow runs once every this many physics steps"),
                  tilt_max=(30.0, "°", "body tilted beyond this counts as not standing straight"))
    observables = dict(on=Obs("bool", "", "whether the power switch is on"), powered=Obs("bool", "", "always true: appliances are always powered"),
                       running=Obs("bool", "", "whether the compressor runs (switched on)"),
                       flow_set_lpm=Obs("float", "L/min", "flow set by the knob opening (whether running or not)"), flow_lpm=Obs("float", "L/min", "flow actually passing the flowmeter now"),
                       reading_lpm=Obs("float", "L/min", "scale reading at the ball's height (the number people and cameras see)"), ball_mm=Obs("float", "mm", "height of the ball above its seat"),
                       bottle_seated=Obs("bool", "", "whether the humidifier cup is screwed tight on its cap (always true without a humidifier bound)"),
                       bottle_turn_deg=Obs("float", "°", "angle of the cup from the screwed-tight position (-999 when not near the seat)"),
                       water_l=Obs("float", "L", "amount of water in the humidifier (-1 when unbound)"), water_level=Obs("str", "", "none / empty / low / ok / over"),
                       bubbling=Obs("bool", "", "whether gas is passing through the water (seated, water, flow)"),
                       tube_connected=Obs("bool", "", "whether the nasal cannula is connected (always true when unbound)"),
                       delivering=Obs("bool", "", "whether oxygen goes to the nasal cannula: running, flow ≥ 0.4, humidifier screwed tight, tube connected"),
                       delivered_l=Obs("float", "L", "total gas delivered to the nasal cannula"),
                       purity_pct=Obs("float", "%", "oxygen concentration of the output"),
                       alarm=Obs("str", "", "the most important alarm: '' / no_bottle / low_water / no_tube / over_fill / warming"),
                       alarms=Obs("list", "", "all current alarms"), hours=Obs("float", "h", "total running time"), run_s=Obs("float", "s", "how long it has run since this power on"),
                       tilt_deg=Obs("float", "°", "body tilt"), tilted=Obs("bool", "", "tilt beyond tilt_max"), start_count=Obs("int", "times", "total power-ons"),
                       log=Obs("list", "", "events: [time s, event name] (start / stop / alarm name / clear)"))

    def setup(self, info):
        p = self.p
        self.k0, self.k1 = info["knob"]["range"]
        if not info["knob"]["limited"]:
            raise BindingError(f"behaviour {self.name} (OxygenConcentrator): flow knob joint {info['knob']['name']!r} needs limits")
        self.b0, self.b1 = info["ball"]["range"]
        self.H = self.b1 - self.b0
        if ("seat" in info) != ("bottle" in info):
            raise BindingError(f"behaviour {self.name} (OxygenConcentrator): bind both seat and bottle or neither")
        self.s.update(on=False, powered=False, running=False, flow_set_lpm=0.0, flow_lpm=0.0, reading_lpm=0.0, ball_mm=0.0, bottle_seated="seat" not in info,
                      bottle_turn_deg=-999.0, water_l=-1.0, water_level="none", bubbling=False, tube_connected=True, delivering=False, delivered_l=0.0, purity_pct=21.0,
                      alarm="", alarms=[], hours=float(p["hours0"]), run_s=0.0, tilt_deg=0.0, tilted=False, start_count=0, log=[],
                      _p=0.0, _k=0, _led=[-1.0, -1.0, -1.0, -1.0], _lcd="", _bub=None)

    # ---- ball reading and lift
    def _reading(self, h):
        p = self.p
        q = p["q_fs"] * (h + p["h0"]) / (self.H + p["h0"])
        return q if h > 2e-4 else 0.0

    def _seated(self, inp):
        p = self.p
        ps, Rs = inp["seat"]
        pb, Rb = inp["bottle"]
        d = Rs.T @ (pb - ps)
        if d[0] * d[0] + d[1] * d[1] > 0.02 ** 2 or abs(d[2]) > 0.03:
            return False, -999.0
        Rr = Rs.T @ Rb
        yaw = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
        yaw = (yaw - p["turn_lo"]) % p["period"] + p["turn_lo"]
        ok = (d[0] * d[0] + d[1] * d[1] < p["seat_tol"] ** 2 and p["seat_z"][0] < d[2] < p["seat_z"][1] and Rr[2, 2] > 0.996 and yaw >= p["seat_turn"])
        return bool(ok), float(yaw)

    def step(self, inp, dt):
        s, p = self.s, self.p
        s["_k"] += 1
        slow = s["_k"] % p["slow"] == 0 or s["_k"] == 1
        out = {}
        if slow:
            out = self._slow(inp, dt * p["slow"])
        # Pressure (0–1): first-order build-up and release; flow = valve opening × pressure × dip at tower switch
        tgt = 1.0 if s["running"] else 0.0
        s["_p"] += (tgt - s["_p"]) * min(dt / (p["rise_s"] if tgt else p["fall_s"]), 1.0)
        ph = (inp["t"] % p["cycle_s"]) / p["cycle_s"]
        dipf = 1.0 - p["dip"] * math.exp(-((ph - 0.5) / 0.035) ** 2)
        q = s["flow_set_lpm"] * s["_p"] * dipf
        if q < 1e-3:
            q = 0.0
        s["flow_lpm"] = q
        h = inp["ball"] - self.b0
        mg = p["ball_mass"] * G
        f = 0.0
        if q > 0:
            qe = p["q_fs"] * (max(h, 0.0) + p["h0"]) / (self.H + p["h0"])
            f = min(mg * (q / qe) ** 2, p["lift_cap"] * mg)
        s["ball_mm"] = h * 1000.0
        s["reading_lpm"] = self._reading(h)
        out["lift"] = f
        return out

    def _slow(self, inp, dt):
        s, p = self.s, self.p
        t = inp["t"]
        on = bool(inp["switch"])
        running = on
        if running != s["running"]:
            s["log"].append([round(t, 2), "start" if running else "stop"])
            if running:
                s["start_count"] += 1
                s["run_s"] = 0.0
        s.update(on=on, powered=True, running=running)
        s["flow_set_lpm"] = p["q_max"] * _frac(inp["knob"], self.k0, self.k1)
        if p["heat_node"]:
            self.f["heat"].set_power(p["heat_node"], p["watts"] * p["heat_frac"] if running else 0.0, self.name)
        if running:
            s["run_s"] += dt
            s["hours"] += dt / 3600.0
        # Oxygen concentration: rises towards purity while running, returns to air's 21% after stopping
        tgt = p["purity"] - 2.0 * max(s["flow_lpm"] - 5.0, 0.0) if running else 21.0
        s["purity_pct"] += (tgt - s["purity_pct"]) * min(dt / (p["warm_s"] if running else 2 * p["warm_s"]), 1.0)
        if "body" in inp:
            s["tilt_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, float(inp["body"][1][2, 2])))))
            s["tilted"] = s["tilt_deg"] > p["tilt_max"]
        if "seat" in inp:
            s["bottle_seated"], s["bottle_turn_deg"] = self._seated(inp)
        if "tube" in inp:
            s["tube_connected"] = bool(inp["tube"])
        # Humidifier water
        flowing = running and s["flow_lpm"] >= 0.2
        if p["bottle"]:
            lq = self.f["liquid"]
            v = lq.volume(p["bottle"])
            bub = flowing and s["bottle_seated"] and v > 0.01
            if bub:
                lq.remove(p["bottle"], min(v, s["flow_lpm"] * dt / 60.0 * p["evap_ml_per_l"] * 1e-3))
                v = lq.volume(p["bottle"])
            s["water_l"] = v
            s["water_level"] = "empty" if v < 0.005 else "low" if v < p["min_l"] else "over" if v > p["max_l"] + 1e-6 else "ok"
        else:
            bub = flowing and s["bottle_seated"]
        s["bubbling"] = bub
        s["delivering"] = bool(flowing and s["flow_lpm"] >= 0.4 and s["bottle_seated"] and s["tube_connected"])
        if s["delivering"]:
            s["delivered_l"] += s["flow_lpm"] * dt / 60.0
        # Alarms (ordered by importance)
        al = []
        if running and not s["bottle_seated"]:
            al.append("no_bottle")
        if running and s["water_level"] in ("empty", "low"):
            al.append("low_water")
        if running and not s["tube_connected"]:
            al.append("no_tube")
        if running and s["water_level"] == "over":
            al.append("over_fill")
        if running and s["purity_pct"] < 82.0:
            al.append("warming")
        if al != s["alarms"]:
            for a in al:
                if a not in s["alarms"]:
                    s["log"].append([round(t, 2), a])
            if not al:
                s["log"].append([round(t, 2), "clear"])
            del s["log"][:-60]
            s["alarms"] = al
        s["alarm"] = al[0] if al else ""
        # Indicators: green = running; yellow = low water / not seated / no tube / concentration not up yet; red (power failure) stays
        # dark: appliances are always powered
        led = [1.0 if running else 0.0, 1.0 if any(a in al for a in ("no_bottle", "low_water", "no_tube", "over_fill", "warming")) else 0.0,
               0.0, 1.0 if running else 0.0]
        out = {}
        for i, key in enumerate(("led_power", "led_low", "led_alarm", "rocker_lamp")):
            if led[i] != s["_led"][i]:
                s["_led"][i] = led[i]
                out[key] = led[i]
        txt = f"{s['hours']:07.1f}" if s["on"] else ""      # dark while switched off
        if txt != s["_lcd"]:
            s["_lcd"] = txt
            out["lcd"] = txt
        if bub != s["_bub"]:
            s["_bub"] = bub
            out["bubbles"] = bub
        return out


@register
class PinLatch(Behavior):
    """Spring-pin telescopic tube (cane, walker legs, bath chair legs). The pin in its hole is real contact; this only reads the state:
    pin out with the telescopic joint at a hole position counts as locked, and the step is published.
    With a locking collar bound, turning the collar beyond collar_tight raises the telescopic joint's dry friction to friction_tight
    (the clamping effect of the thread), and loosening restores it.
    With body bound it also publishes whether the whole thing is upright."""
    every_s = 0.004
    contract = ("Telescopic slide joint (0 is step 0, pitch per step); pin slide joint (0 is out, towards the other limit is pressed); "
                "optional locking collar hinge joint and root body.")
    inputs = dict(slide=In("joint_pos", "telescopic joint"), pin=In("joint_pos", "spring pin joint"), collar=In("joint_pos", "locking collar joint", required=False),
                  body=In("body_pose", "root body (to judge upright)", required=False), t=In("time"))
    outputs = dict(slide_friction=Out("joint_frictionloss", "dry friction of the telescopic joint, bound to the same telescopic joint (only needed with a collar)", required=False))
    params = dict(pitch=(0.0254, "m", "hole spacing"), n_holes=(10, "", "number of holes"),
                  tol=(0.002, "m", "this close to a hole position counts as at a step (the hole is 0.6 mm wider than the pin, and gives 1 mm more under load)"),
                  engaged_frac=(0.3, "", "pin travel fraction below this counts as out"),
                  pressed_frac=(0.75, "", "pin travel fraction above this counts as pressed"), collar_tight=(3.5, "rad", "collar turned beyond this angle counts as tight (200°)"),
                  friction_loose=(1.2, "N", "dry friction of the telescopic joint with the collar loose"), friction_tight=(60.0, "N", "the same with the collar tight"),
                  upright_deg=(10.0, "°", "vertical axis within this of vertical counts as upright"),
                  grip_height0=(0.0, "m", "height of the grip top above the floor at step 0 (only for reporting height_m)"))
    observables = dict(height_idx=Obs("int", "", "step the pin is at 0…n-1; -1 when at no step (being adjusted, not engaged)"),
                       pin_engaged=Obs("bool", "", "pin out and engaged in a hole"),
                       pin_pressed=Obs("bool", "", "pin pressed"), height_m=Obs("float", "m", "height of the grip top (when upright)"),
                       collar_tight=Obs("bool", "", "whether the locking collar is tight"),
                       upright=Obs("bool", "", "whether upright"), tilt_deg=Obs("float", "°", "angle of the vertical axis from vertical"),
                       adjust_count=Obs("int", "times", "number of step changes"),
                       last_idx=Obs("int", "", "step it was most recently engaged at"))

    def setup(self, info):
        p = self.p
        # Step zero is the first hole. A room may reset qpos0 to an extended opening pose.
        self.pr = travel(info["pin"], "auto", self.name)
        if "collar" in info and "slide_friction" not in self._bind:
            raise BindingError(f"behaviour {self.name} (PinLatch): with collar bound, slide_friction (telescopic joint) must be bound too, otherwise tightening has no effect")
        i = int(round(info["slide"]["pos"] / p["pitch"]))
        self.s.update(height_idx=i, pin_engaged=True, pin_pressed=False, height_m=p["grip_height0"] + i * p["pitch"], collar_tight=False, upright=True,
                      tilt_deg=0.0, adjust_count=0, last_idx=i)
        return dict(slide_friction=p["friction_loose"]) if "collar" in info else None

    def step(self, inp, dt):
        s, p = self.s, self.p
        x = inp["slide"]
        pf = _frac(inp["pin"], self.pr[0], self.pr[1])
        i = int(round(x / p["pitch"]))
        on = 0 <= i < p["n_holes"] and abs(x - i * p["pitch"]) < p["tol"]
        eng = on and pf < p["engaged_frac"]
        s.update(pin_engaged=eng, pin_pressed=pf > p["pressed_frac"], height_idx=i if eng else -1, height_m=p["grip_height0"] + x)
        if eng and i != s["last_idx"]:
            s["last_idx"] = i
            s["adjust_count"] += 1
        if "body" in inp:
            s["tilt_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, float(inp["body"][1][2, 2])))))
            s["upright"] = s["tilt_deg"] < p["upright_deg"]
        if "collar" in inp:
            tight = inp["collar"] > p["collar_tight"]
            if tight != s["collar_tight"]:
                s["collar_tight"] = tight
                return dict(slide_friction=p["friction_tight"] if tight else p["friction_loose"])


@register
class PressFitPlug(_Attach):
    """Press-fit stopper (cork, rubber plug): the stopper is a free body; in the mouth a weld constraint acts as the "friction fit";
    pulled out with more than release_force it comes off; put back in the mouth (within tolerance) and still for settle_s seconds, it is
    stoppered again at the pose of that moment.

    It differs from DetachableLid in how it re-joins: DetachableLid requires being taken rearm away first and locks the moment it is back
    within tolerance, so it locks while a gripper still pushes the stopper down; the next millimetre or two of pushing drives the
    constraint past the threshold, it comes off again and does not lock again afterwards. Here it locks only once it rests still in the
    mouth: a gripper holding still, or the stopper settling by itself after release, both count.
    seated is the geometric "stopper in the mouth" (regardless of the constraint), for the closed port of LiquidContainer."""
    contract = ("The stopper is a separate body with a freejoint; the scene has a weld constraint (body1=container, body2=stopper). Frame lid "
                "(on the stopper) and seat (on the container mouth) coincide with z axes aligned when stoppered. The collision shapes of "
                "stopper and mouth need a 0.2–0.5 mm gap (otherwise constraint and contact push against each other, and the constraint force "
                "read is not the pulling force).")
    inputs = dict(force=In("constraint_force", "weld constraint"), lid=In("frame_pose", "frame on the stopper"), seat=In("frame_pose", "frame on the container mouth"))
    params = dict(release_force=(8.0, "N", "comes off when the constraint force exceeds this (a cork takes a few to a dozen or so newtons)"),
                  hold_s=(0.02, "s", "the threshold must be exceeded this long to come off"),
                  tol=(0.010, "m", "stopper this close to the seat counts as in the mouth"), tol_deg=(15.0, "°", "tilt tolerance"),
                  still_speed=(0.01, "m/s", "speed relative to the container below this counts as still"),
                  settle_s=(0.3, "s", "still in the mouth this long, it is stoppered again"))
    observables = dict(attached=Obs("bool", "", "whether the stopper is in tight (constraint on)"), seated=Obs("bool", "", "whether the stopper is in the mouth (tight or not)"),
                       detach_count=Obs("int", "times", "total pull-outs"), attach_count=Obs("int", "times", "total times put back"))

    def setup(self, info):
        on = self._setup(info, "lid", [info["seat"]])
        self.s.update(attached=on, seated=on, detach_count=0, attach_count=0, _over=0.0, _grace=0.0, _still=0.0, _lastrel=None)

    def refresh_seat(self, inp):
        """Read the seat and relative position without advancing timers or changing the weld."""
        s, p = self.s, self.p
        (pl, Rl), (ps, Rs) = inp["lid"], inp["seat"]
        key = (geometry_key(pl), geometry_key(Rl), geometry_key(ps), geometry_key(Rs),
               None if self.rel is None else geometry_key(self.rel))
        last = getattr(self, "_seat_measurement", None)
        if last is None or last[0] != key:
            # stopper position in the seat frame (speed relative to the container, so carrying the flask does not matter)
            r = np.asarray(Rs).T @ (np.asarray(pl) - np.asarray(ps))
            if self.rel is not None:
                r = r - self.rel
            dist = float(np.linalg.norm(r))
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(np.asarray(Rl)[:, 2], np.asarray(Rs)[:, 2]))))))
            self._seat_measurement = last = key, r, dist, ang
        _, r, dist, ang = last
        s["_lastrel"] = r.tolist()
        s["seated"] = dist < p["tol"] and ang < p["tol_deg"]

    def step(self, inp, dt):
        s, p = self.s, self.p
        last = s["_lastrel"]
        self.refresh_seat(inp)
        if s["attached"]:
            fx, fy, fz = inp["force"]
            if s["_grace"] > 0:
                s["_grace"] -= dt
            elif fx * fx + fy * fy + fz * fz > p["release_force"] ** 2:
                s["_over"] += dt
                if s["_over"] >= p["hold_s"]:
                    s.update(attached=False, detach_count=s["detach_count"] + 1, _over=0.0, _still=0.0)
                    return dict(weld=False)
            else:
                s["_over"] = 0.0
            return None
        still = last is not None and math.dist(last, s["_lastrel"]) < p["still_speed"] * dt
        s["_still"] = s["_still"] + dt if (s["seated"] and still) else 0.0
        if s["_still"] >= p["settle_s"]:
            s.update(attached=True, attach_count=s["attach_count"] + 1, _grace=0.1, _still=0.0)
            return dict(capture=True, weld=True) if "capture" in self._bind else dict(weld=True)
        return None


@register
class PushLatch(Behavior):
    """Push-to-open door: press once and it springs open a gap; push it back and press again to latch."""
    contract = ("The asset needs a cabinet door joint with limits (hinge or slide). The closed position defaults to the limit nearest "
                "qpos0; the behaviour widens that limit by over so the door can be pressed in a little (door and cabinet are parent and child "
                "bodies that do not collide, so the few millimetres of pressing in are not stopped by the cabinet).")
    inputs = dict(door=In("joint_pos", "door joint"))
    outputs = dict(door_range=Out("joint_range", "door limits (the closed end widened by the overtravel), bound to the door joint"),
                   door_spring=Out("joint_spring", "spring of the push latch, bound to the door joint"))
    params = dict(over=(0.012, "rad or m", "overtravel of the plunger: how far the door can be pressed in (0.012 rad is about 3.7 mm on a 0.3 m wide door)"),
                  trigger_frac=(0.8, "", "pressed beyond this fraction of the overtravel, it switches (latched ↔ released)"),
                  rearm_frac=(0.35, "", "after a switch the door must come back within this fraction of the overtravel before the next press counts"),
                  push_torque=(1.2, "N·m or N", "torque to press a latched door to the end of the overtravel (about 4 N at the door edge, about 8 N in the middle)"),
                  hold_torque=(1.5, "N·m or N", "pulled hard outwards while latched, it lets go beyond this torque"),
                  eject=(0.13, "rad or m", "how far the plunger pushes the door out (0.13 rad is a gap of about 4 cm on a 0.3 m wide door)"),
                  eject_torque=(0.30, "N·m or N", "torque of the plunger spring with the door at the closed position; closing must overcome it"),
                  tol=(0.006, "rad or m", "at the start, a door this close to the closed position counts as latched"),
                  open_tol=(0.05, "rad or m", "opened this far counts as \"open\""), closed=("auto", "", "closed position: auto / lo / hi / a number"))
    observables = dict(latched=Obs("bool", "", "whether latched"), open=Obs("bool", "", "whether the door is open (beyond open_tol)"),
                       open_frac=Obs("float", "", "opening as a fraction of full travel"), pushed_in=Obs("float", "", "how much of the overtravel the door is pressed in (0–1)"),
                       release_count=Obs("int", "times", "total press-opens"), open_count=Obs("int", "times", "total changes from closed to open"))

    def setup(self, info):
        j, p = info["door"], self.p
        self.closed, self.far = travel(j, p["closed"], self.name)
        self.dir = 1.0 if self.far > self.closed else -1.0
        lo, hi = j["range"]
        self.range = (self.closed - p["over"], hi) if self.dir > 0 else (lo, self.closed + p["over"])
        if not (0 < p["rearm_frac"] < p["trigger_frac"] <= 1):
            raise BindingError(f"behaviour {self.name} (PushLatch): requires 0 < rearm_frac < trigger_frac <= 1")
        self.k_hold = p["push_torque"] / p["over"]
        self.k_eject = p["eject_torque"] / p["eject"]
        self.ref_eject = self.closed + self.dir * p["eject"]
        need_stable(f"behaviour {self.name} (PushLatch)", j, self.k_hold, info["dt"])
        x = (j["pos"] - self.closed) * self.dir
        latched = x < p["tol"]
        self.s.update(latched=latched, open=x > p["open_tol"], open_frac=x / abs(self.far - self.closed), pushed_in=max(0.0, -x / p["over"]),
                      release_count=0, open_count=0, _armed=True, _spr=1 if latched else (2 if x < p["eject"] else 0))
        return dict(door_range=self.range, door_spring=self._spring(self.s["_spr"]))

    def _spring(self, mode):
        """0 no spring (the door has left the plunger); 1 latched (stiff spring pulling to the closed position); 2 plunger pushing out."""
        if mode == 1:
            return (self.k_hold, self.closed)
        if mode == 2:
            return (self.k_eject, self.ref_eject)
        return (0.0, self.closed)

    def step(self, inp, dt):
        s, p = self.s, self.p
        x = (inp["door"] - self.closed) * self.dir
        inward = -x / p["over"]                                   # how much of the overtravel the door is pressed in
        s["pushed_in"] = min(max(inward, 0.0), 1.0)
        if not s["_armed"] and inward < p["rearm_frac"]:
            s["_armed"] = True
        mode = s["_spr"]
        if s["latched"]:
            if s["_armed"] and inward >= p["trigger_frac"]:       # pressed home: release, the plunger starts pushing out
                s["latched"], s["_armed"] = False, False
                s["release_count"] += 1
                mode = 2
            elif x * self.k_hold > p["hold_torque"]:               # pulled open by force
                s["latched"] = False
                mode = 2 if x < p["eject"] else 0
        else:
            if s["_armed"] and inward >= p["trigger_frac"]:       # door pushed home when closing: latch
                s["latched"], s["_armed"] = True, False
                mode = 1
            else:
                mode = 2 if x < p["eject"] else 0                  # the plunger pushes the door only within its travel
        is_open = x > p["open_tol"]
        if is_open and not s["open"]:
            s["open_count"] += 1
        s["open"] = is_open
        s["open_frac"] = x / abs(self.far - self.closed)
        if mode != s["_spr"]:
            s["_spr"] = mode
            return dict(door_spring=self._spring(mode))
        return None


def _in_region(shape, q):
    """q is the point in the region's frame. shape: dict(box=[lo, hi]) or dict(sector=[r0, r1, a0, a1, z0, z1]) (angles in degrees,
    about the z axis, a0→a1 counterclockwise)."""
    if "box" in shape:
        lo, hi = shape["box"]
        return lo[0] <= q[0] <= hi[0] and lo[1] <= q[1] <= hi[1] and lo[2] <= q[2] <= hi[2]
    r0, r1, a0, a1, z0, z1 = shape["sector"]
    r = math.hypot(q[0], q[1])
    if not (r0 <= r <= r1 and z0 <= q[2] <= z1):
        return False
    return (math.degrees(math.atan2(q[1], q[0])) - a0) % 360.0 <= (a1 - a0) % 360.0 or abs(a1 - a0) >= 360.0


@register
class RegionCount(Behavior):
    """Region count: in which named region each of a set of small bodies (beans, pills) lies. A region is a box or a sector cylinder
    attached to a frame and moves with it (when a drawer is carried away, the beans in it still count for that drawer). Something in
    several regions at once counts for the one written first in regions."""
    every_s = 0.05
    contract = ("Each region needs a frame (a name in the frames table, a site or a body name); each counted thing is a body. Kinds come "
                "from params.classes or from the name prefix class_prefix.")
    inputs = dict(frames=In("frame_pose", "{frame code: frame}; frame in regions refers to these codes", many=True),
                  items=In("body_pose", "{item name: body} (or a list of body names, the item name being the body name)", many=True), t=In("time"))
    params = dict(regions=({}, "", "{region: {frame: code, box: [lo, hi]} or {frame: code, sector: [r0, r1, a0°, a1°, z0, z1]}}, sizes in metres"),
                  classes=({}, "", "{item name: kind}"),
                  class_prefix=({}, "", "{fragment in the name: kind}, used for items not in classes; kinds matching nothing count as other"),
                  settle_speed=(0.05, "m/s", "settled only when all counted things move slower than this (checked only with vel_bodies given, otherwise always True)"))
    observables = dict(counts=Obs("dict", "items", "{region: {kind: count}}"), totals=Obs("dict", "items", "{region: count}"),
                       where=Obs("dict", "", "{item name: region}, empty for items in no region"), outside=Obs("int", "items", "number of items in no region"),
                       purity=Obs("dict", "", "{region: fraction of the most numerous kind}, 1.0 for an empty region"),
                       changed_time=Obs("float", "s", "simulation time something last changed region, -1 if never"))

    def setup(self, info):
        p = self.p
        if not p["regions"]:
            raise BindingError(f"behaviour {self.name} (RegionCount): parameter regions must not be empty")
        fr = self._bind.get("frames", {})
        for rn, sh in p["regions"].items():
            if sh.get("frame") not in fr:
                raise BindingError(f"behaviour {self.name} (RegionCount): region {rn!r} has frame={sh.get('frame')!r}, which is not in the bound frames ({sorted(fr)})")
            if "box" not in sh and "sector" not in sh:
                raise BindingError(f"behaviour {self.name} (RegionCount): region {rn!r} needs box or sector")
        items = self._bind.get("items", {})
        self.names = list(items) if isinstance(items, dict) else list(items)
        cls = {}
        for n in self.names:
            c = p["classes"].get(n)
            if c is None:
                c = next((v for k, v in p["class_prefix"].items() if k in n), "other")
            cls[n] = c
        self.cls = cls
        self.kinds = sorted(set(cls.values()))
        self.s.update(counts={r: {k: 0 for k in self.kinds} for r in p["regions"]}, totals={r: 0 for r in p["regions"]},
                      where={n: "" for n in self.names}, outside=len(self.names), purity={r: 1.0 for r in p["regions"]}, changed_time=-1.0)

    def step(self, inp, dt):
        p, s = self.p, self.s
        fr = inp["frames"]
        items = inp["items"]
        poses = items if isinstance(items, dict) else dict(zip(self.names, items))
        counts = {r: {k: 0 for k in self.kinds} for r in p["regions"]}
        out = 0
        changed = False
        for n in self.names:
            x = poses[n][0]
            hit = ""
            for rn, sh in p["regions"].items():
                fp, fR = fr[sh["frame"]]
                if _in_region(sh, fR.T @ (x - fp)):
                    hit = rn
                    break
            if hit:
                counts[hit][self.cls[n]] += 1
            else:
                out += 1
            if s["where"][n] != hit:
                s["where"][n] = hit
                changed = True
        s["counts"], s["outside"] = counts, out
        s["totals"] = {r: sum(c.values()) for r, c in counts.items()}
        s["purity"] = {r: (max(c.values()) / sum(c.values()) if sum(c.values()) else 1.0) for r, c in counts.items()}
        if changed:
            s["changed_time"] = inp["t"]


@register
class RemoteControl(Behavior):
    """Remote control: each physical key is a button behaviour; a press sends a signal from the remote's front end. Keys
    in repeat auto-repeat while held (volume)."""
    every_s = 0.01
    fields = ("signal",)
    contract = ("Each key of the remote needs its own button joint (each with a SpringReturnButton); the front end should have a frame "
                "emitter, where the signal starts. Remote aiming is not checked; without emitter, range is not checked either.")
    inputs = dict(buttons=In("observable", "{command name: pressed of the button}", many=True),
                  emitter=In("frame_pose", "emitter frame at the front end (its position is used)", required=False), t=In("time"))
    params = dict(channel=("tv", "", "signal channel, the same as the receiving appliance's"),
                  repeat=(["vol_up", "vol_down", "temp_up", "temp_down"], "", "commands that auto-repeat while held"),
                  repeat_s=(0.3, "s", "repeat interval"))
    observables = dict(last_command=Obs("str", "", "latest command sent"), command_count=Obs("int", "times", "total commands sent"),
                       log=Obs("list", "", "send log: [time s, command]"))

    watch = ("buttons",)
    _demand_frames = {"emitter": ("buttons", lambda keys: any(keys.values()))}

    def _active(self):
        # Held repeat keys still advance their timer and recheck range.
        return any(self.s["_prev"].values())

    def setup(self, info):
        if not isinstance(self._bind["buttons"], dict):
            raise BindingError(f"behaviour {self.name} (RemoteControl): buttons must be a dict {{command name: 'button_behaviour.pressed'}}")
        self.s.update(last_command="", command_count=0, log=[], _prev={}, _held={})

    def step(self, inp, dt):
        s, p = self.s, self.p
        for cmd, v in inp["buttons"].items():
            fire = False
            if v and not s["_prev"].get(cmd, False):
                fire, s["_held"][cmd] = True, 0.0
            elif v and cmd in p["repeat"]:
                s["_held"][cmd] = s["_held"].get(cmd, 0.0) + dt
                if s["_held"][cmd] >= p["repeat_s"]:
                    fire, s["_held"][cmd] = True, 0.0
            s["_prev"][cmd] = bool(v)
            if fire:
                self.f["signal"].emit(p["channel"], cmd, inp["emitter"][0] if "emitter" in inp else None, self.name)
                s.update(last_command=cmd, command_count=s["command_count"] + 1)
                s["log"].append([inp["t"], cmd])


@register
class SealedCap(Behavior):
    """A cap never opened: the rotary friction starts tight (vacuum, tamper ring, seized thread); once turned past loosen from the
    tightened stop it becomes loose and an opening is logged (the "pop").
    After opening, turning it back near the stop (within retighten) counts as retightened and the friction returns to hand_tight (the
    torque of hand tightening, lower than the factory's). Only the dry friction of the rotary joint changes; how far it turns and whether
    it comes off is handled by another behaviour (ThreadedCap)."""
    every_s = 0.0
    contract = ("The cap's rotary joint (0 is the tightened stop, positive unscrews). Optional engaged: whether the cap is still on the bottle "
                "(engaged of ThreadedCap); once off, the friction is no longer changed.")
    inputs = dict(turn=In("joint_pos", "cap rotary joint"), engaged=In("observable", "whether the cap is still on the bottle", required=False), t=In("time"))
    outputs = dict(friction=Out("joint_frictionloss", "dry friction of the cap rotary joint (bound to the same joint)"),
                   damping=Out("joint_damping", "damping added while tight (bound to the same joint)", required=False),
                   pop=Out("visible", "the moment of opening (for sound/cue)"))
    params = dict(tight=(1.0, "N·m", "breakaway torque while sealed"), loose=(0.05, "N·m", "rotary friction once loosened"),
                  hand_tight=(0.35, "N·m", "torque when retightened after opening"),
                  loosen=(0.21, "rad", "turned this far counts as loosened (12°)"),
                  tight_damping=(0.02, "N·m·s/rad", "a little damping added while tight (so the cap is not flung at the moment of opening); creep below "
                                                     "the breakaway torque is held mainly by the equivalent inertia the asset adds to the rotary joint"),
                  retighten=(0.035, "rad", "back this close to the stop counts as retightened (2°)"), sealed=(True, "", "whether it starts never opened"))
    observables = dict(sealed=Obs("bool", "", "whether never opened"), tight_now=Obs("bool", "", "whether tight now"),
                       loosened=Obs("bool", "", "whether loosened now (also when not yet removed)"),
                       turn_deg=Obs("float", "°", "angle the cap has turned from the tightened stop"), pop_time=Obs("float", "s", "time of opening, -1 if not opened"),
                       loosen_count=Obs("int", "times", "number of changes from tight to loose"), friction_nm=Obs("float", "N·m", "current rotary friction"))

    def setup(self, info):
        p = self.p
        self.q0 = info["turn"]["range"][0] if info["turn"]["limited"] else info["turn"]["qpos0"]
        f = p["tight"] if p["sealed"] else p["hand_tight"]
        self.s.update(sealed=bool(p["sealed"]), tight_now=True, loosened=False, turn_deg=0.0, pop_time=-1.0, loosen_count=0, friction_nm=f)
        return dict(friction=f, pop=False, damping=p["tight_damping"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = inp["turn"] - self.q0
        s["turn_deg"] = math.degrees(a)
        if not bool(inp.get("engaged", True)):
            return None
        if s["tight_now"] and a > p["loosen"]:
            was_sealed = s["sealed"]
            s.update(tight_now=False, loosened=True, sealed=False, loosen_count=s["loosen_count"] + 1, friction_nm=p["loose"])
            if was_sealed:
                s["pop_time"] = round(float(inp["t"]), 3)
            return dict(friction=p["loose"], pop=was_sealed, damping=None)
        if not s["tight_now"] and a < p["retighten"]:
            s.update(tight_now=True, loosened=False, friction_nm=p["hand_tight"])
            return dict(friction=p["hand_tight"], pop=False, damping=p["tight_damping"])


@register
class SeatedLid(Behavior):
    """A loose lid: counts as on when frame lid on the lid matches frame seat on the container mouth (position difference below tol,
    z-axis angle below tol_deg)."""
    every_s = 0.01
    contract = ("The lid is a separate body with a freejoint, with only contact (no constraint) to the container. Frame lid (on the lid) and "
                "seat (on the container mouth) coincide with z axes aligned when the lid is on; if the object's description lacks these frames, "
                "the two body names can be bound directly (their origins must coincide when the lid is on).")
    inputs = dict(lid=In("frame_pose", "frame lid on the lid"), seat=In("frame_pose", "frame seat on the container mouth"))
    params = dict(tol=(0.006, "m", "position tolerance when on"), tol_deg=(12.0, "°", "tilt tolerance when on"),
                  off=(0.02, "m", "counts as removed only this far from the seat (hysteresis, so it does not flicker at the boundary)"))
    observables = dict(seated=Obs("bool", "", "whether the lid sits on the container mouth"), distance=Obs("float", "m", "distance of the lid from the seat"),
                       remove_count=Obs("int", "times", "total removals"), replace_count=Obs("int", "times", "total times put back"))

    def _measure(self, lid, seat):
        (pl, Rl), (ps, Rs) = lid, seat
        dist = float(np.linalg.norm(np.asarray(pl) - np.asarray(ps)))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(np.asarray(Rl)[:, 2], np.asarray(Rs)[:, 2]))))))
        return dist, ang

    def setup(self, info):
        dist, ang = self._measure((info["lid"]["pos"], info["lid"]["mat"]), (info["seat"]["pos"], info["seat"]["mat"]))
        self.s.update(seated=dist < self.p["tol"] and ang < self.p["tol_deg"], distance=dist, remove_count=0, replace_count=0)

    def step(self, inp, dt):
        s, p = self.s, self.p
        dist, ang = self._measure(inp["lid"], inp["seat"])
        s["distance"] = dist
        if s["seated"]:
            if dist > p["off"] or ang > 3 * p["tol_deg"]:
                s.update(seated=False, remove_count=s["remove_count"] + 1)
        elif dist < p["tol"] and ang < p["tol_deg"]:
            s.update(seated=True, replace_count=s["replace_count"] + 1)
        return None


# Sheets pulled one by one
@register
class SheetDispenser(Inventory):
    """Sheets pulled one by one (wet wipes pack, tissue box, soft tissue pack, pocket tissues). A subclass of Inventory: compartments
    holds a single cell (e.g. {"pack": {"wipe": 72}}); count left, take log, lids, and the take / put commands are as in Inventory. What
    it adds is the sheet sticking out:
    the scene places n sheets (each a small body with a freejoint), each fixed at the slot by a weld constraint (body1 = dispenser,
    body2 = sheet). Only one sheet sticks out at a time (collision on, visible); the others rest at the same position with collision and
    display off. When the exposed sheet is pulled outwards with a constraint force above release_force for hold_s, its constraint
    breaks: it becomes a free body, the count drops by one and it is logged under taken["pull"]. Once it is rearm away from the slot,
    the next sheet sticks out. After all n are pulled no new sheet sticks out (pool_left = 0); the count remains and take works as
    usual; the command restock brings pulled sheets back for reuse (e.g. after they went into the bin).
    With the lid (lids bound) closed nothing comes off; the take command takes a sheet "without the physical sheet" (for when the
    resident's hand has no grasping physics) and only changes the count.
    It computes every step (every = 1): the gripper is a very stiff position servo, and while a sheet is held the pull can grow by
    several tenths of a newton per step; sampling every other step would let the force at release overshoot the threshold more."""
    every_s = 0.0
    contract = ("The dispenser needs a frame slot (centre of the slot, z outward); each sheet is a separate free body with one weld "
                "constraint (body1 = dispenser, body2 = sheet, relpose the pose of the sheet in the slot). The four lists forces / welds / "
                "collide / sheets are written in the same order; park is written {index string: freejoint of the sheet}.")
    # Only the entry index is consumed, including with a closed lid or a just-emptied
    # inventory. Neither commands nor rearming need other weld forces (possibly None).
    _demand_welds = {"forces": "exposed_sheet"}
    inputs = dict(Inventory.inputs, forces=In("constraint_force", "weld constraint of each sheet", many=True), sheets=In("body_pose", "body of each sheet", many=True),
                  slot=In("frame_pose", "frame slot of the slot"))
    outputs = dict(welds=Out("equality_active", "weld constraint of each sheet", many=True),
                   collide=Out("body_collide", "body of each sheet (collision and display switched together)", many=True),
                   park=Out("joint_qpos", "{index: freejoint of the sheet}, puts sheets back into the slot on restock", required=False, many=True))
    params = dict(Inventory.params, release_force=(0.8, "N", "pull needed to take one sheet (when nearly empty)"),
                  release_force_full=(0.0, "N", "pull needed when full (sheets packed tight); 0 means the same as release_force"),
                  full_count=(100, "sheets", "number of sheets when full (only for interpolating between the two pulls)"),
                  lateral=(0.5, "", "fraction of a sideways yank counted into the pull"),
                  hold_s=(0.001, "s", "the pull must exceed the threshold this long to release (one simulation step; longer and a fast gripper overshoots the threshold several times)"),
                  rearm=(0.05, "m", "the next sheet sticks out once the pulled one (its origin) is this far from the slot; must exceed the sheet length, "
                                    "otherwise the new sheet overlaps the previous one and is pushed out (the binding template uses sheet length + 1 cm)"))
    observables = dict(Inventory.observables, exposed=Obs("bool", "", "whether a sheet sticks out now"),
                       exposed_sheet=Obs("int", "", "index of the physical sheet sticking out, -1 if none"),
                       pulled=Obs("int", "sheets", "total sheets actually pulled out"),
                       pool_left=Obs("int", "sheets", "physical sheets still at the slot, not pulled out (including the one sticking out)"),
                       pull_force=Obs("float", "N", "outward pull on the exposed sheet now (0 if none sticks out)"),
                       release_now=Obs("float", "N", "pull needed to take one sheet at the current count"),
                       last_pull_time=Obs("float", "s", "time of the latest pull-out, -1 if none"),
                       last_release_force=Obs("float", "N", "pull at the moment of the latest release (with the sideways part), 0 if none"),
                       lifted=Obs("bool", "", "whether the dispenser was dragged more than 5 mm from its place during the latest pull (cleared when the next pull starts)"))

    def setup(self, info):
        super().setup(info)
        comps = self.p["compartments"]
        if len(comps) != 1 or len(next(iter(comps.values()))) != 1:
            raise BindingError(f"behaviour {self.name} (SheetDispenser): compartments may hold only one cell with one kind of thing, e.g. "
                               f"{{'pack': {{'tissue': 60}}}}, got {comps}")
        self.comp = next(iter(comps))
        self.item = next(iter(comps[self.comp]))
        n = len(info["forces"]) if isinstance(info["forces"], list) else -1
        for r in ("welds", "collide", "sheets"):
            if not isinstance(self._bind.get(r), (list, tuple)) or len(self._bind[r]) != n:
                raise BindingError(f"behaviour {self.name} (SheetDispenser): forces, welds, collide and sheets must be lists of the same length (one entry per "
                                   f"physical sheet), now {r} is {self._bind.get(r)!r}")
        if "park" in self._bind and (not isinstance(self._bind["park"], dict) or set(self._bind["park"]) != {str(i) for i in range(n)}):
            raise BindingError(f"behaviour {self.name} (SheetDispenser): park must be written {{'0': joint, …, '{n - 1}': joint}} (the freejoint of each sheet)")
        self.n = n
        left = self.s["counts"][self.comp][self.item]
        cur = 0 if left > 0 and n > 0 else -1
        self.s.update(exposed=cur >= 0, exposed_sheet=cur, pulled=0, pool_left=n, pull_force=0.0, release_now=self._thr(left), last_pull_time=-1.0, last_release_force=0.0, lifted=False,
                      _out=[False] * n, _over=0.0, _wait=-1, _restock=[], _p0=None, _pulling=False)
        return dict(welds=[True] * n, collide=[i == cur for i in range(n)])

    def _thr(self, left):
        p = self.p
        hi = p["release_force_full"] or p["release_force"]
        return p["release_force"] + (hi - p["release_force"]) * min(max(left / max(p["full_count"], 1), 0.0), 1.0)

    def _outputs(self):
        s = self.s
        return dict(welds=[not o for o in s["_out"]], collide=[o or i == s["exposed_sheet"] for i, o in enumerate(s["_out"])])

    def step(self, inp, dt):
        super().step(inp, dt)
        s, p = self.s, self.p
        left = s["counts"][self.comp].get(self.item, 0)
        cur = s["exposed_sheet"]
        ps, Rs = inp["slot"]
        out = {}
        changed = False
        if s["_restock"]:                                # restock command: put pulled sheets back at the slot (collision off, waiting their turn)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.asarray(Rs, float).flatten())
            pose = [float(ps[0]), float(ps[1]), float(ps[2]), *q.tolist()]
            park = {}
            for i in s["_restock"]:
                if s["_out"][i]:
                    s["_out"][i] = False
                    park[str(i)] = pose
                    if s["_wait"] == i:
                        s["_wait"] = -1
            s["_restock"] = []
            if park:
                changed = True
                if "park" in self._bind:
                    out["park"] = park
        thr = self._thr(left)
        s["release_now"] = thr
        if cur >= 0:
            f = inp["forces"][cur]
            ax = Rs[:, 2]
            pull = -(f[0] * ax[0] + f[1] * ax[1] + f[2] * ax[2])                 # how hard the constraint pulls the sheet in is how hard the sheet is pulled out
            lat = math.sqrt(max(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - pull * pull, 0.0))
            s["pull_force"] = pull
            here = [float(ps[0]), float(ps[1]), float(ps[2])]
            if pull < 0.3 * thr or s["_p0"] is None:     # when not pulling, record the dispenser's position; moving 5 mm from it during a pull means it was dragged along
                s["_p0"], s["_pulling"] = here, False
            else:
                if not s["_pulling"]:                    # a new pull: lifted starts over
                    s["_pulling"], s["lifted"] = True, False
                if math.dist(s["_p0"], here) > 0.005:
                    s["lifted"] = True
            if left <= 0:                                # count emptied by take commands: the exposed sheet is put away too
                s.update(exposed=False, exposed_sheet=-1, pull_force=0.0, _over=0.0)
                changed = True
            elif s["open"][self.comp] and pull + p["lateral"] * lat > thr and pull > -0.2 * thr:
                s["_over"] += dt
                if s["_over"] >= p["hold_s"]:
                    s["_out"][cur] = True
                    box = s["counts"][self.comp]
                    box[self.item] = left - 1
                    s["taken"].setdefault("pull", {})[self.item] = s["taken"].get("pull", {}).get(self.item, 0) + 1
                    s["total"] = sum(sum(v.values()) for v in s["counts"].values())
                    s["log"].append([inp.get("t", 0.0), "pull", "take", self.comp, self.item, 1, True, ""])
                    s.update(exposed=False, exposed_sheet=-1, pulled=s["pulled"] + 1, pull_force=0.0, last_pull_time=inp.get("t", 0.0), last_release_force=pull + p["lateral"] * lat,
                             _over=0.0, _wait=cur)
                    changed = True
            else:
                s["_over"] = 0.0
        elif left > 0:
            if s["_wait"] >= 0:
                pw = inp["sheets"][s["_wait"]][0]
                if (pw[0] - ps[0]) ** 2 + (pw[1] - ps[1]) ** 2 + (pw[2] - ps[2]) ** 2 > p["rearm"] ** 2:
                    s["_wait"] = -1
            if s["_wait"] < 0:
                nxt = next((i for i, o in enumerate(s["_out"]) if not o), -1)
                if nxt >= 0:
                    s.update(exposed=True, exposed_sheet=nxt, _p0=None, _pulling=False)
                    changed = True
        s["pool_left"] = sum(1 for o in s["_out"] if not o)
        if changed:
            out.update(self._outputs())
        return out or None

    def command(self, verb, inp, which=None, count=None, **kw):
        if verb == "restock":                            # bring pulled physical sheets back for reuse; with count, also set the count to it (a new pack)
            s = self.s
            ids = [i for i in (range(self.n) if which is None else which) if 0 <= i < self.n and s["_out"][i]]
            if ids and "park" not in self._bind:
                return dict(ok=False, reason="no_park_binding", n=0)
            s["_restock"] = ids
            if count is not None:
                s["counts"][self.comp][self.item] = int(count)
                s["total"] = int(count)
            return dict(ok=True, reason="", n=len(ids))
        return super().command(verb, inp, **kw)


def _lens(d, r1, r2):
    """Overlap area of two circles (radii r1, r2, centre distance d)."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return math.pi * min(r1, r2) ** 2
    a = (d * d + r1 * r1 - r2 * r2) / (2 * d)
    b = d - a
    return (r1 * r1 * math.acos(max(-1.0, min(1.0, a / r1))) - a * math.sqrt(max(r1 * r1 - a * a, 0.0))
            + r2 * r2 * math.acos(max(-1.0, min(1.0, b / r2))) - b * math.sqrt(max(r2 * r2 - b * b, 0.0)))


@register
class SpinMop(Behavior):
    """Wetness of a spin mop head and its effects (all through the liquid field). wetness is a fraction 0–1, 1 = saturated (capacity_l
    litres of water); above 0.6 (sat) water comes out when squeezed by hand.
      soaking   the middle of the strands is below the water surface in the wash area: absorbs towards 1 with time constant soak_s,
                taking the water from the wash container.
      spinning  with the head faster than rpm_min, wetness approaches the equilibrium for that speed, w_eq = floor + (1 − floor)·exp(−speed/rpm_ref),
                closing per_rev of the gap per turn; with the head seated in the basket the water spun out goes into the sump
                container, otherwise it falls right below the head. Spinning too slowly or for too few turns does not dry it.
      dripping  out of the water with wetness above drip_above: it drips down (back into a bucket right below, otherwise forming a wet
                patch on the floor).
      mopping   strands pressed open (mean spread angle above floor_deg), head not spinning, neither in the basket nor in the water:
                it counts as pressed on a surface, and the radius of the contact circle follows from the strands' actual spread.
                Wetness below sat: wet patches covered by the contact circle are absorbed, up to sat (if it cannot take everything,
                it must go back and spin); above sat: the extra water is left on the floor along the distance mopped, and the wet
                patch grows instead.
    Wetness also sets the spread of the hanging strand bundles (dry ones fluff out, wet ones cling together): it writes the spring
    rest angle of the strand bundle joints."""
    every_s = 0.004
    fields = ("liquid",)
    contract = ("The mop needs: frames pad (centre of the head's underside, z towards the strands) and head (middle of the hanging strands); "
                "the head's spin joint; the strand bundle hinges (0 = vertical, positive = outward). Optional: frame seat on the head and frame "
                "basket_seat on the bucket (seated in the basket or not); frame wash on the bucket (centre of the wash area's inner bottom, "
                "z up) and the names of the two LiquidContainers of the wash and sump areas.")
    inputs = dict(pad=In("frame_pose", "centre of the head's underside"), head=In("frame_pose", "middle of the strands"), spin=In("joint_vel", "spin joint of the head"),
                  strands=In("joint_pos", "strand bundle hinges (list)", many=True), seat=In("frame_pose", "frame seat on the head", required=False),
                  basket=In("frame_pose", "frame basket_seat of the bucket", required=False), wash=In("frame_pose", "frame wash of the bucket", required=False), t=In("time"))
    outputs = dict(springs=Out("joint_spring", "strand bundle hinges (the same joints as strands)", required=False, many=True),
                   wet=Out("value", "strand wetness 0–1 (rendering: wetter is darker and shinier)"), drip=Out("visible", "strands dripping"))
    params = dict(capacity_l=(0.30, "L", "water in the strands when saturated (Φ160 microfibre head 0.25–0.4 L, common-sense estimate)"),
                  wetness0=(0.0, "", "initial wetness"),
                  wash=("", "", "name of the wash container in the liquid field (no soaking without it)"),
                  sump=("", "", "name of the sump container (without it water spun out falls right below the head)"),
                  wash_half=([0.095, 0.115], "m", "half sizes of the wash area's horizontal extent (x, y in the wash frame)"),
                  wash_area=(0.0497, "m²", "water surface area of the wash area (depth = volume ÷ area)"),
                  wash_depth=(0.225, "m", "depth of the wash area (inner bottom to bucket rim)"),
                  soak_s=(0.4, "s", "time constant to saturate when soaked"), sat=(0.6, "", "above this counts as \"too wet\": mopping leaves water; below it absorbs water"),
                  floor=(0.2, "", "spinning never dries below this"), rpm_ref=(150.0, "rpm", "scale of the equilibrium wetness drop with speed"),
                  rpm_min=(60.0, "rpm", "below this does not count as spinning"),
                  per_rev=(0.10, "", "fraction of the gap to equilibrium closed per turn"),
                  seat_tol=(0.015, "m", "head seat this close to the basket's basket_seat counts as in the basket"), seated_tol=(0.004, "m", "this close counts as fully seated"),
                  drip_above=(0.85, "", "drips above this wetness"), drip_s=(4.0, "s", "dripping time constant"),
                  floor_deg=(20.0, "°", "mean strand spread above this counts as pressed on a surface"),
                  absorb_s=(0.10, "s", "time constant for absorbing the water covered by the contact circle"),
                  trail_m=(1.0, "m", "a too-wet mop leaves 63% of its extra water per this distance mopped"),
                  press_s=(8.0, "s", "time constant of water seeping out of a too-wet mop pressed in place"),
                  r_hinge=(0.040, "m", "radius of the strand hinges"), strand_len=(0.11, "m", "strand length"), k_spring=(0.004, "N·m/rad", "strand bundle spring stiffness"),
                  ref_dry=(24.0, "°", "spring rest angle when dry (actual hanging angle about 4°)"), ref_wet=(14.0, "°", "when wet (actual hanging angle about 0°)"),
                  dry_per_h=(0.15, "/h", "wetness lost per hour while hanging to dry"),
                  half_dry=(0.45, "", "below this counts as half dry"))
    observables = dict(wetness=Obs("float", "", "wetness 0–1"), water_l=Obs("float", "L", "water in the strands"), state=Obs("str", "", "dry / damp (half dry) / wet / soaked (dripping)"),
                       half_dry=Obs("bool", "", "wetness below half_dry and not fully dry (right for mopping up water on the floor)"),
                       too_wet=Obs("bool", "", "wetness above sat (mopping leaves water)"),
                       in_wash=Obs("bool", "", "strands soaking in the water of the wash area"),
                       in_basket=Obs("bool", "", "mop head in the spin basket opening (within seat_tol of the seat; water spun out goes into the sump)"),
                       seated=Obs("bool", "", "mop head fully seated (within seated_tol of the seat)"),
                       seat_offset_mm=Obs("float", "mm", "distance from the head's seat to the basket seat (-1 when unbound)"),
                       spin_rpm=Obs("float", "rpm", "speed of the mop head (absolute)"), spin_revs=Obs("float", "turns", "turns spun in the basket since the last soaking"),
                       spread=Obs("float", "", "mean spread of the strands 0 (hanging) – 1 (flat)"), on_surface=Obs("bool", "", "strands pressed open on a surface"),
                       footprint_m=Obs("float", "m", "radius of the strands' contact circle"), absorbed_l=Obs("float", "L", "total water absorbed from the floor"),
                       deposited_l=Obs("float", "L", "total water left on the floor (mop trails)"),
                       dripped_l=Obs("float", "L", "total water dripped outside the bucket"), wrung_l=Obs("float", "L", "total water spun out"),
                       soaked_l=Obs("float", "L", "total water absorbed from the wash area"),
                       dunk_count=Obs("int", "times", "number of soakings"), wring_count=Obs("int", "times", "number of spins from too wet to half dry"),
                       wiped_m=Obs("float", "m", "distance mopped while pressed on a surface"),
                       log=Obs("list", "", "events: [time s, event name, wetness], at most 60"))

    def setup(self, info):
        p, lq = self.p, self.f["liquid"]
        for k in ("wash", "sump"):
            if p[k] and p[k] not in lq.s["c"]:
                raise BindingError(f"behaviour {self.name} (SpinMop): the liquid field has no container {p[k]!r}; the bucket's two LiquidContainers must come before "
                                   f"this behaviour. Existing: {sorted(lq.s['c'])}")
        if p["wash"] and "wash" not in info:
            raise BindingError(f"behaviour {self.name} (SpinMop): with a wash container {p['wash']!r} given, the wash frame must be bound")
        if ("seat" in info) != ("basket" in info):
            raise BindingError(f"behaviour {self.name} (SpinMop): bind both seat and basket or neither")
        self.n = len(info["strands"])
        self.hi = max(max(j["range"]) for j in info["strands"])
        w = min(max(float(p["wetness0"]), 0.0), 1.0)
        ref = self._ref(w)
        if "springs" in info:
            for j in info["strands"]:
                need_stable(f"behaviour {self.name} (SpinMop)", j, p["k_spring"], info["dt"])
        self.s.update(wetness=w, water_l=w * p["capacity_l"], state=self._state(w), half_dry=False, too_wet=w > p["sat"], in_wash=False, in_basket=False, seated=False, seat_offset_mm=-1.0,
                      spin_rpm=0.0, spin_revs=0.0, spread=0.0, on_surface=False, footprint_m=p["r_hinge"], absorbed_l=0.0, deposited_l=0.0, dripped_l=0.0, wrung_l=0.0,
                      soaked_l=0.0, dunk_count=0, wring_count=0, wiped_m=0.0, log=[], _ref=ref, _xy=None, _wet_peak=w > p["sat"])
        return dict(springs=[(p["k_spring"], ref)] * self.n, wet=round(w, 2), drip=False)

    def _ref(self, w):
        return math.radians(self.p["ref_dry"] + (self.p["ref_wet"] - self.p["ref_dry"]) * w)

    def _state(self, w):
        return "dry" if w < 0.08 else "damp" if w < self.p["half_dry"] else "wet" if w <= self.p["drip_above"] else "soaked"

    def _log(self, t, what):
        self.s["log"].append([round(t, 2), what, round(self.s["wetness"], 3)])
        del self.s["log"][:-60]

    def step(self, inp, dt):
        s, p, lq = self.s, self.p, self.f["liquid"]
        cap, t = p["capacity_l"], inp["t"]
        w = s["wetness"]
        pad, padR = inp["pad"]
        head = inp["head"][0]
        rpm = abs(inp["spin"]) * 60.0 / TWO_PI
        ang = float(np.mean(inp["strands"]))
        s["spin_rpm"] = rpm
        s["spread"] = _frac(ang, 0.0, self.hi)
        foot = p["r_hinge"] + p["strand_len"] * math.sin(max(ang, 0.0))
        s["footprint_m"] = foot
        # ---- where it is
        in_basket = False
        if "seat" in inp:
            d = inp["seat"][0] - inp["basket"][0]
            off = float(np.linalg.norm(d))
            s["seat_offset_mm"] = off * 1e3
            in_basket = off < p["seat_tol"]
            s["seated"] = off < p["seated_tol"]
        in_wash = over_wash = False
        if p["wash"]:
            o, R = inp["wash"]
            loc = (head - o) @ R
            level = lq.volume(p["wash"]) * 1e-3 / p["wash_area"]
            inside = abs(loc[0]) < p["wash_half"][0] and abs(loc[1]) < p["wash_half"][1] and R[2, 2] > 0.7
            in_wash = inside and -0.01 < loc[2] < level
            over_wash = inside and -0.01 < loc[2] < p["wash_depth"]             # inside the wash area but not yet in the water (or just lifted out): drips go straight back
        if in_wash and not s["in_wash"]:
            s["dunk_count"] += 1
            s["spin_revs"] = 0.0
            self._log(t, "dunk")
        if in_basket != s["in_basket"]:
            self._log(t, "seated" if in_basket else "unseated")
        s["in_wash"], s["in_basket"] = in_wash, in_basket
        spinning = rpm > p["rpm_min"]
        on = (not in_wash) and (not in_basket) and (not spinning) and ang > math.radians(p["floor_deg"])
        s["on_surface"] = on
        dripping = False
        # ---- soaking
        if in_wash:
            want = (1.0 - w) * (1.0 - math.exp(-dt / p["soak_s"])) * cap
            got = lq.remove(p["wash"], want) if want > 0 else 0.0
            w += got / cap
            s["soaked_l"] += got
        # ---- spinning
        elif spinning:
            revs = rpm / 60.0 * dt
            if in_basket:
                s["spin_revs"] += revs
            weq = p["floor"] + (1.0 - p["floor"]) * math.exp(-rpm / p["rpm_ref"])
            if w > weq:
                out = (w - weq) * (1.0 - math.exp(-p["per_rev"] * revs)) * cap
                w -= out / cap
                s["wrung_l"] += out
                over = lq.add(p["sump"], out, 22.0) if (in_basket and p["sump"]) else out
                if over > 1e-9:
                    lq.stream(pad, over, 22.0)
        else:
            # ---- dripping
            if w > p["drip_above"]:
                out = (w - p["drip_above"]) * (1.0 - math.exp(-dt / p["drip_s"])) * cap
                w -= out / cap
                dripping = True
                if over_wash:
                    over = lq.add(p["wash"], out, 22.0)
                elif in_basket and p["sump"]:
                    over = lq.add(p["sump"], out, 22.0)
                else:
                    over = out
                if over > 1e-9 and lq.stream(head, over, 22.0) is None:
                    s["dripped_l"] += over
            # ---- mopping
            if on:
                xy = (float(pad[0]), float(pad[1]))
                ds = math.hypot(xy[0] - s["_xy"][0], xy[1] - s["_xy"][1]) if s["_xy"] else 0.0
                s["_xy"] = xy
                s["wiped_m"] += ds
                if w > p["sat"]:
                    out = (w - p["sat"]) * (1.0 - math.exp(-(ds / p["trail_m"] + dt / p["press_s"]))) * cap
                    if out > 1e-7:
                        w -= out / cap
                        s["deposited_l"] += out
                        lq.spill(pad, out)
                else:
                    room = (p["sat"] - w) * cap
                    fr = 1.0 - math.exp(-dt / p["absorb_s"])
                    for q in lq.s["patches"]:                      # read only; absorbing goes through the liquid field's interface (contents shrink with it)
                        if room <= 1e-7:
                            break
                        if abs(q["z"] - pad[2]) > 0.12 or q["r"] <= 0:
                            continue
                        a = _lens(math.hypot(q["x"] - xy[0], q["y"] - xy[1]), q["r"], foot)
                        if a <= 0:
                            continue
                        take = min(q["l"] * a / (math.pi * q["r"] ** 2) * fr, room, q["l"])
                        if q["l"] - take < 3e-4:                   # take along what would leave less than 0.3 mL
                            take = min(q["l"], room + 3e-4)
                        take = lq.absorb_patch(q, take)[0]
                        room -= take
                        w += take / cap
                        s["absorbed_l"] += take
                    lq.prune_patches()
            else:
                s["_xy"] = None
            if w > 0 and p["dry_per_h"] > 0 and not on:
                w = max(w - p["dry_per_h"] * dt / 3600.0, 0.0)
        w = min(max(w, 0.0), 1.0)
        # ---- bookkeeping
        if w > p["sat"]:
            s["_wet_peak"] = True
        elif s["_wet_peak"] and w < p["half_dry"]:
            s["_wet_peak"] = False
            s["wring_count"] += 1
            s["wetness"] = w
            self._log(t, "half_dry")
        st = self._state(w)
        if st != s["state"]:
            s["wetness"] = w
            self._log(t, st)
        s.update(wetness=w, water_l=w * cap, state=st, half_dry=0.08 <= w < p["half_dry"], too_wet=w > p["sat"])
        out = dict(wet=round(w, 2), drip=dripping)
        ref = self._ref(w)
        if abs(ref - s["_ref"]) > math.radians(0.5):
            s["_ref"] = ref
            out["springs"] = [(p["k_spring"], ref)] * self.n
        return out

    def command(self, verb, inp, **kw):
        if verb == "set_wetness":                                   # for scene setup (e.g. the mop starts wet)
            w = min(max(float(kw.get("value", 0.0)), 0.0), 1.0)
            self.s.update(wetness=w, water_l=w * self.p["capacity_l"], state=self._state(w), too_wet=w > self.p["sat"], _wet_peak=w > self.p["sat"])
            self._log(inp.get("t", 0.0), "set")
            return dict(ok=True, wetness=w)
        return super().command(verb, inp)


@register
class SpringReturnButton(Behavior):
    """Spring-return button: springs back when released; a press past press_frac of the travel counts once, and only back within
    release_frac counts as released (hysteresis)."""
    bind_defaults = dict(frictionloss="spring")   # it owns the joint's spring, so it owns its dry friction too: a fitted joint friction comparable to the
                                                  # spring torque would hold the joint anywhere (oxygen concentrator rocker: 0.018 N·m friction vs 0.018 N·m snap)
    contract = ("The asset needs a button joint with limits (slide or small-angle hinge). The rest position defaults to qpos0; pressing "
                "goes towards the farther end.")
    inputs = dict(joint=In("joint_pos", "button joint"), t=In("time"))
    outputs = dict(spring=Out("joint_spring", "return spring, bound to the same joint", required=False),
                   damping=Out("joint_damping", "overrides the joint damping (when the original is too large to spring back), bound to the same joint", required=False),
                   frictionloss=Out("joint_frictionloss", "overrides the joint dry friction, bound to the same joint", required=False))
    params = dict(force=(2.5, "N or N·m", "force to press fully (torque for a hinge joint)"),
                  preload=(0.0, "", "preload at rest as a fraction of force. A light part pressed against a limit sinks into it (MuJoCo limits are "
                                    "soft), so there is no preload by default"),
                  press_frac=(0.6, "", "travel fraction above this counts as pressed"), release_frac=(0.3, "", "travel fraction below this counts as released"),
                  rest=("auto", "", "rest position: auto / lo / hi / a number"), zeta=(1.0, "", "damping ratio (only with the damping output bound)"))
    observables = dict(pressed=Obs("bool", "", "whether pressed now"), press_count=Obs("int", "times", "total presses"),
                       last_press_time=Obs("float", "s", "simulation time of the latest press, -1 if never pressed"),
                       held_s=Obs("float", "s", "how long the current press has been held"), travel_frac=Obs("float", "", "current travel fraction 0–1"))

    def setup(self, info):
        p = self.p
        self.rest, self.end = travel(info["joint"], p["rest"], self.name)
        span = abs(self.end - self.rest)
        k = p["force"] * (1 - p["preload"]) / span
        ref = self.rest - (self.end - self.rest) / span * p["preload"] * p["force"] / k        # without preload the equilibrium is the rest position
        self.s.update(pressed=False, press_count=0, last_press_time=-1.0, held_s=0.0, travel_frac=0.0)
        if "spring" not in self._bind:                 # the asset has its own return spring: only read the state
            return None
        c = max(2 * p["zeta"] * math.sqrt(k * info["joint"]["inertia"]), 2 * k * info["dt"])
        need_stable(f"behaviour {self.name} (SpringReturnButton)", info["joint"], k, info["dt"], c if "damping" in self._bind else None)
        return dict(spring=(k, ref), damping=c, frictionloss=0.01 * p["force"])

    def step(self, inp, dt):
        s = self.s
        f = (inp["joint"] - self.rest) / (self.end - self.rest)
        s["travel_frac"] = f
        if s["pressed"]:
            if f < self.p["release_frac"]:
                s["pressed"] = False
                s["held_s"] = 0.0
            else:
                s["held_s"] += dt
        elif f > self.p["press_frac"]:
            s["pressed"] = True
            s["press_count"] += 1
            s["last_press_time"] = inp["t"]


# Knob detents
@register
class StopDetent(Behavior):
    """Detents of a knob (or lever): a number of stops; a spring pulls the joint to the nearest stop; past the midpoint between two
    neighbouring stops the equilibrium moves to the next stop and the joint falls into it.
    The spring stiffness follows from "torque needed past the midpoint": k = torque ÷ (half the smallest stop spacing). There is no pawl
    contact (a real pawl jitters and jams)."""
    bind_defaults = dict(frictionloss="spring")   # it owns the joint's spring, so it owns its dry friction too: a fitted joint friction comparable to the
                                                  # spring torque would hold the joint anywhere (oxygen concentrator rocker: 0.018 N·m friction vs 0.018 N·m snap)
    contract = ("A hinge or slide joint with limits; the stops are given in parameter stops (in the joint's own unit, rad or m) and must lie "
                "within the travel. The joint damping must be able to hold this spring (setup checks it).")
    inputs = dict(joint=In("joint_pos", "knob joint"), t=In("time"))
    outputs = dict(spring=Out("joint_spring", "detent spring, bound to the same joint"),
                   damping=Out("joint_damping", "overrides the joint damping (zeta times critical damping), bound to the same joint", required=False),
                   frictionloss=Out("joint_frictionloss", "overrides the joint dry friction (1% of torque: the detent, not friction, gives the "
                                    "feel; a role band's friction would hold the knob between stops), bound to the same joint", required=False))
    params = dict(stops=([0.0], "rad or m", "position of each stop, ascending"), labels=([], "", "name of each stop (optional)"),
                  torque=(0.04, "N·m or N", "largest torque to overcome at the midpoint between two stops"),
                  hyst=(0.04, "", "hysteresis of the stop change as a fraction of the stop spacing"),
                  settle_tol=(0.12, "", "this close to a stop (as a fraction of the spacing) counts as settled"), zeta=(0.7, "", "damping ratio with damping bound"))
    observables = dict(index=Obs("int", "", "current stop (counting from 0)"), label=Obs("str", "", "name of this stop, empty if not given"),
                       settled=Obs("bool", "", "whether the knob has settled at a stop (not resting between two)"),
                       change_count=Obs("int", "times", "total stop changes"), last_change_time=Obs("float", "s", "simulation time of the latest stop change, -1 if none"))

    def setup(self, info):
        j, p = info["joint"], self.p
        st = [float(x) for x in p["stops"]]
        if len(st) < 2 or any(b <= a for a, b in zip(st[:-1], st[1:])):
            raise BindingError(f"behaviour {self.name} (StopDetent): stops needs at least two stops in ascending order, got {p['stops']}")
        lo, hi = j["range"]
        if not j["limited"] or st[0] < lo - 1e-6 or st[-1] > hi + 1e-6:
            raise BindingError(f"behaviour {self.name} (StopDetent): stops {st} lie outside the travel of joint {j['name']!r}, {j['range']} (or the joint has no limits)")
        if p["labels"] and len(p["labels"]) != len(st):
            raise BindingError(f"behaviour {self.name} (StopDetent): labels must have as many entries as stops")
        self.stops = st
        self.gap = min(b - a for a, b in zip(st[:-1], st[1:]))
        self.k = p["torque"] / (self.gap / 2)
        c = 2 * p["zeta"] * math.sqrt(self.k * j["inertia"])
        need_stable(f"behaviour {self.name} (StopDetent)", j, self.k, info["dt"], c if "damping" in self._bind else None)
        i = int(np.argmin([abs(j["pos"] - x) for x in st]))
        self.s.update(index=i, label=self._label(i), settled=True, change_count=0, last_change_time=-1.0)
        return dict(spring=(self.k, st[i]), damping=c, frictionloss=0.01 * p["torque"])

    def _label(self, i):
        return str(self.p["labels"][i]) if self.p["labels"] else ""

    def step(self, inp, dt):
        s, st, x = self.s, self.stops, inp["joint"]
        i = s["index"]
        h = self.p["hyst"]
        new = i
        while new + 1 < len(st) and x > (st[new] + st[new + 1]) / 2 + h * (st[new + 1] - st[new]):
            new += 1
        while new > 0 and x < (st[new] + st[new - 1]) / 2 - h * (st[new] - st[new - 1]):
            new -= 1
        s["settled"] = abs(x - st[new]) < self.p["settle_tol"] * self.gap
        if new != i:
            s.update(index=new, label=self._label(new), change_count=s["change_count"] + 1, last_change_time=inp["t"])
            return dict(spring=(self.k, st[new]))


class _ReceiverTV(_Receiver):
    """Television: remote signals within range change power, channel and volume. The channel number maps to a picture key, recorded in
    the visual timeline for the renderer to swap the texture."""
    fields = ("signal",)
    contract = "The TV should have a frame receiver (infrared window); without it, range is not checked. Remote aiming is not checked."
    inputs = dict(receiver=In("frame_pose", "receiver window frame", required=False))
    outputs = dict(screen=Out("image", "screen name; the value is a picture key, 'off' is a black screen"), led=Out("emission", "standby indicator"),
                   osd=Out("text", "text overlaid on the screen (channel, volume)"))
    params = dict(channel=("tv", "", "remote signal channel"), channels=(["ch1", "ch2", "ch3"], "", "picture key of each channel"),
                  start_on=(False, "", "whether on at the start"), start_channel=(1, "", "initial channel number (from 1)"), volume=(12, "", "initial volume"), max_volume=(30, "", "largest volume"),
                  range=(8.0, "m", "remote range"))
    observables = dict(on=Obs("bool", "", "whether it is on"), powered=Obs("bool", "", "always true: appliances are always powered"), channel=Obs("int", "", "channel number (from 1)"),
                       image=Obs("str", "", "picture key shown on the screen now, off when off"), volume=Obs("int", "", "volume"), muted=Obs("bool", "", "whether muted"),
                       command_count=Obs("int", "times", "number of commands received and executed"), last_command=Obs("str", "", "latest command executed"))

    def setup(self, info):
        p = self.p
        self.s.update(on=bool(p["start_on"]), powered=False, channel=int(p["start_channel"]), image="off", volume=int(p["volume"]), muted=False,
                      command_count=0, last_command="", _dirty=True)

    def _select(self, c, n):
        s, p = self.s, self.p
        if c == "power":
            s["on"] = not s["on"]
        elif not s["on"]:
            return False
        elif c == "ch_up":
            s["channel"] = s["channel"] % n + 1
        elif c == "ch_down":
            s["channel"] = (s["channel"] - 2) % n + 1
        elif c == "vol_up":
            s["volume"] = min(s["volume"] + 1, p["max_volume"])
        elif c == "vol_down":
            s["volume"] = max(s["volume"] - 1, 0)
        elif c == "mute":
            s["muted"] = not s["muted"]
        elif c.isdigit() and 1 <= int(c) <= n:
            s["channel"] = int(c)
        else:
            return False
        return True

    def step(self, inp, dt):
        s, p = self.s, self.p
        cmds = self._commands(inp)
        if not cmds and s["powered"] and not s["_dirty"]:
            return None
        n = len(p["channels"])
        for c in cmds:
            if self._select(c, n):
                s.update(command_count=s["command_count"] + 1, last_command=c)
        s.update(powered=True, image=p["channels"][s["channel"] - 1] if s["on"] else "off", _dirty=False)
        return dict(screen=s["image"], led=[1.0, 1.0, 0.1, 0.1] if not s["on"] else 0.0,
                    osd=f"CH {s['channel']}  VOL {'MUTE' if s['muted'] else s['volume']}" if s["on"] else "")


@register
class Television(_ReceiverTV):
    """A receiver with a channel guide for the installed programmes and one TV input."""

    observables = dict(_ReceiverTV.observables, guide=Obs("str", "", "active list: channels, input, or empty"),
                       cursor=Obs("int", "", "highlighted channel number"), notice=Obs("str", "", "last navigation notice"))

    _read_if = {"receiver": ((), _signal_pending)}

    def setup(self, info):
        super().setup(info)
        self.s.update(guide="", cursor=self.s["channel"], notice="")

    watch = ()

    def _active(self):
        return (self.s["_dirty"] or not self.s["powered"] or self._inp.get("receiver") is not None
                or _signal_pending(self, None))

    def _select(self, c, n):
        s = self.s
        s["notice"] = ""
        if c == "power" or c in ("ch_up", "ch_down") or c.isdigit() and 1 <= int(c) <= n:
            s["guide"] = ""
            return super()._select(c, n)
        if not s["on"]:
            return False
        if c.isdigit():
            s.update(guide="", notice=f"CH {c} unavailable")
        elif c in ("home", "menu", "input"):
            view = "input" if c == "input" else "channels"
            s.update(guide="" if c == "menu" and s["guide"] == view else view, cursor=s["channel"])
        elif c in ("up", "down", "left", "right"):
            if s["guide"] == "input":
                s["notice"] = "Input: TV only"
            else:
                start = s["cursor"] if s["guide"] else s["channel"]
                delta = 1 if c in ("right", "down") else -1
                s.update(guide="channels", cursor=1 + (start - 1 + delta) % n)
        elif c == "back":
            s.update(guide="", cursor=s["channel"])
        elif c == "ok":
            if s["guide"] == "channels":
                s["channel"] = s["cursor"]
            s["guide"] = ""
        else:
            return super()._select(c, n)
        return True

    def step(self, inp, dt):
        out = super().step(inp, dt)
        s = self.s
        if out and s["on"]:
            if s["notice"]:
                out["osd"] = s["notice"]
            elif s["guide"] == "input":
                out["osd"] = "Input: TV"
            elif s["guide"] == "channels":
                i = s["cursor"]
                out["osd"] = f"> CH {i} / {len(self.p['channels'])}"
            else:
                s["cursor"] = s["channel"]
        return out


@register
class ThreadedCap(Behavior):
    """Threaded cap: after the jointed cap has turned `turns` turns in total it comes off and is replaced by a free "twin" cap (the
    position carries over); putting the twin back on the bottle mouth (position and axis aligned) engages it again, back at a quarter
    turn before release, so it must be tightened again."""
    contract = ("The asset needs: a bottle body; a cap body attached to the bottle with a rotary joint turn (no limits) and a slide joint "
                "rise along the same axis (with rise_spring bound, this behaviour pushes it up by the thread pitch; do not use an MJCF joint "
                "constraint for this coupling, it is very soft for a light cap); and a free twin cap body (same shape, with a freejoint). "
                "Until needed, this behaviour parks the twin at its initial position with collision off.")
    inputs = dict(turn=In("joint_pos", "cap rotary joint"), cap=In("body_pose", "jointed cap body"), base=In("body_pose", "bottle body"),
                  free=In("body_pose", "twin cap body"),
                  rise=In("joint_pos", "cap slide joint rise (defaults to the rise_spring joint)", required=False))
    outputs = dict(cap_collide=Out("body_collide", "jointed cap body"), free_collide=Out("body_collide", "twin cap body"),
                   free_qpos=Out("joint_qpos", "free joint of the twin cap"), turn_qpos=Out("joint_qpos", "cap rotary joint (sets the angle when re-engaging)"),
                   rise_spring=Out("joint_spring", "cap slide joint rise: a spring pulls it to the height pitch × turns", required=False),
                   rise_range=Out("joint_range", "cap slide joint rise: the upper limit follows the thread (thread height + rise_margin), so it cannot be pulled "
                                                 "off while screwed on", required=False),
                   parts=Out("body_collide", "other bodies hanging below the jointed cap that come off/engage with it (the pump head's press head): "
                                             "switched together with cap_collide", many=True, required=False),
                   rise_qpos=Out("joint_qpos", "cap slide joint rise: its velocity is zeroed on release (defaults to the rise_spring joint)",
                                 required=False))
    # On release the jointed cap (collision off, mass still on the bottle) is stopped: turn and rise are written at their current
    # position, which zeroes their velocity. A torque-driven cap reaches 110-170 rad/s over the release turns, and that spin kicked the
    # bottle 8-34 mm through the turn joint once the hand let go.
    bind_defaults = dict(rise="rise_spring", rise_qpos="rise_spring")
    params = dict(turns=(1.5, "turns", "turns until it comes off"), pitch=(0.003, "m/turn", "thread pitch"),
                  rise_stiffness=(500.0, "N/m", "stiffness of the spring pushing the cap to the thread height"),
                  tol=(0.008, "m", "position tolerance when put back"), tol_deg=(25.0, "°", "axis tolerance when put back"),
                  rearm=(0.03, "m", "after coming off, it must be taken this far away before it can engage again"),
                  rise_margin=(0.0003, "m", "with rise_range bound, the slide joint's upper limit is this much above the thread height"))
    observables = dict(engaged=Obs("bool", "", "whether the cap is still screwed on the bottle mouth"), turns=Obs("float", "turns", "turns unscrewed so far (while engaged)"),
                       release_count=Obs("int", "times", "total times unscrewed off"), attach_count=Obs("int", "times", "total times put back"))

    def setup(self, info):
        self.parked = list(info["free_qpos"]["pos"])
        self.axis = np.array(info["turn"]["axis"])
        self.release = self.p["turns"] * 2 * math.pi
        self.s.update(engaged=True, turns=0.0, release_count=0, attach_count=0, _away=False, _rel=None, _sign=1.0, _rise=0.0)
        if "rise_spring" in self._bind:
            need_stable(f"behaviour {self.name} (ThreadedCap)", info["rise_spring"], self.p["rise_stiffness"], info["dt"])
        out = dict(free_collide=False, free_qpos=self.parked, rise_spring=(self.p["rise_stiffness"], 0.0))
        if "rise_range" in self._bind:
            out["rise_range"] = (0.0, self.p["rise_margin"])
        return out

    def step(self, inp, dt):
        s, p = self.s, self.p
        pb, Rb = inp["base"]
        if s["engaged"]:
            a = inp["turn"]
            s["turns"] = abs(a) / (2 * math.pi)
            out = dict(free_qpos=self.parked)
            rise = p["pitch"] * s["turns"]
            if "rise_spring" in self._bind and abs(rise - s["_rise"]) > 2e-5:
                s["_rise"] = rise
                out["rise_spring"] = (p["rise_stiffness"], rise)
                if "rise_range" in self._bind:
                    out["rise_range"] = (0.0, rise + p["rise_margin"])
            if abs(a) < self.release:
                return out
            pc, Rc = inp["cap"]
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, np.ascontiguousarray(Rc).flatten())
            s.update(engaged=False, release_count=s["release_count"] + 1, _away=False, _sign=1.0 if a > 0 else -1.0,
                     _rel=[(Rb.T @ (pc - pb)).tolist(), (Rb.T @ Rc).tolist()])
            out = dict(free_qpos=list(pc) + list(q), free_collide=True, cap_collide=False, turn_qpos=a)
            if "rise_qpos" in self._bind and "rise" in self._bind:
                out["rise_qpos"] = inp["rise"]
            if "parts" in self._bind:
                out["parts"] = [False] * len(self._bind["parts"])
            return out
        pf, Rf = inp["free"]
        rp, rR = np.array(s["_rel"][0]), np.array(s["_rel"][1])
        dist = float(np.linalg.norm(pf - (pb + Rb @ rp)))
        if not s["_away"]:
            s["_away"] = dist > p["rearm"]
        elif dist < p["tol"] and min(_angle(Rf @ self.axis, Rb @ rR @ self.axis), 180.0) < p["tol_deg"]:
            s.update(engaged=True, attach_count=s["attach_count"] + 1)
            out = dict(turn_qpos=s["_sign"] * (self.release - math.pi / 2), cap_collide=True, free_collide=False, free_qpos=self.parked)
            if "parts" in self._bind:
                out["parts"] = [True] * len(self._bind["parts"])
            return out


@register
class TwistLock(Behavior):
    """Telescopic pole locked by a twist collar (mop handle, selfie stick, clothes pole): a collar angle within tight_frac counts as
    tight and raises the telescopic joint's dry friction to friction_tight; loosening restores friction_loose."""
    every_s = 0.01
    contract = ("The collar is a hinge joint with limits; which end is tight is given by tight_end ('lo' or 'hi'); the telescope is a slide "
                "joint with limits.")
    inputs = dict(collar=In("joint_pos", "locking collar joint"), slide=In("joint_pos", "telescopic joint"))
    outputs = dict(slide_friction=Out("joint_frictionloss", "dry friction of the telescopic joint, bound to the same telescopic joint"))
    params = dict(tight_end=("lo", "", "which end of the collar travel is tight"), tight_frac=(0.3, "", "this close to the tight end (travel fraction) counts as tight"),
                  friction_loose=(2.0, "N", "dry friction of the telescopic joint when loose"),
                  friction_tight=(90.0, "N", "the same when tight"), length0=(1.02, "m", "total length fully retracted (only for reporting length_m)"))
    observables = dict(locked=Obs("bool", "", "whether the locking collar is tight"), collar_frac=Obs("float", "", "travel fraction of the collar from the tight end 0–1"),
                       extension_m=Obs("float", "m", "extended length"),
                       length_m=Obs("float", "m", "total length"), lock_count=Obs("int", "times", "number of tightenings"))

    def setup(self, info):
        lo, hi = info["collar"]["range"]
        if not info["collar"]["limited"]:
            raise BindingError(f"behaviour {self.name} (TwistLock): the collar joint needs limits")
        self.a, self.b = (lo, hi) if self.p["tight_end"] == "lo" else (hi, lo)
        self.s0 = info["slide"]["range"][0]
        f = _frac(info["collar"]["pos"], self.a, self.b)
        locked = f < self.p["tight_frac"]
        self.s.update(locked=locked, collar_frac=f, extension_m=info["slide"]["pos"] - self.s0, length_m=self.p["length0"] + info["slide"]["pos"] - self.s0, lock_count=0)
        return dict(slide_friction=self.p["friction_tight"] if locked else self.p["friction_loose"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        f = _frac(inp["collar"], self.a, self.b)
        ext = inp["slide"] - self.s0
        s.update(collar_frac=f, extension_m=ext, length_m=p["length0"] + ext)
        locked = f < p["tight_frac"] if not s["locked"] else f < p["tight_frac"] + 0.15        # hysteresis
        if locked != s["locked"]:
            s["locked"] = locked
            s["lock_count"] += 1 if locked else 0
            return dict(slide_friction=p["friction_tight"] if locked else p["friction_loose"])


@register
class WalkerFoldLatch(Behavior):
    """Reads whether the side frame is aligned and the lock pin is in its slot; latched only when both hold."""
    contract = "fold is the side frame's folding hinge, 0 unfolded. pin is the lock pin's vertical slide joint, 0 in the slot."
    inputs = dict(fold=In("joint_pos", "side frame hinge"), pin=In("joint_pos", "mechanical lock pin"))
    observables = dict(locked=Obs("bool", "", "side frame unfolded and lock pin pressed into the mechanical slot"),
                       unfolded=Obs("bool", "", "this side frame is unfolded"),
                       pin_m=Obs("float", "m", "upward retraction of the lock pin"),
                       fold_deg=Obs("float", "°", "fold angle of this side frame (absolute)"))

    def setup(self, info):
        self.step({name: info[name]["pos"] for name in self.inputs}, 0.0)

    def step(self, inp, dt):
        angle_deg = abs(math.degrees(float(inp["fold"])))
        pin = float(inp["pin"])
        opened = angle_deg <= WALKER_LOCK_OPEN_TOL_DEG
        self.s.update(locked=opened and pin <= WALKER_LOCK_PIN_SEATED_M, unfolded=opened,
                      pin_m=pin, fold_deg=angle_deg)


@register
class WheelBrake(Behavior):
    """Wheel brake (one behaviour per wheel): with the lever past engage_deg, the wheel joint gets high damping and dry friction (the
    brake shoe presses on the tyre). The lever is over-centre (a detent, as on a real push-lock brake): a spring holds it at the end of
    the side it is on, pushed past engage_deg it snaps to the other end. It stays because of the spring, not because of friction."""
    contract = "The asset needs a brake lever joint with limits (engage_deg between them) and its wheel joint."
    inputs = dict(lever=In("joint_pos", "brake lever joint"), wheel=In("joint_vel", "wheel joint (reads the speed)", required=False))
    outputs = dict(wheel_damping=Out("joint_damping", "wheel joint"), wheel_frictionloss=Out("joint_frictionloss", "wheel joint"),
                   lever_spring=Out("joint_spring", "lever joint: over-centre spring, its rest at the end of the current side", required=False))
    params = dict(engage_deg=(18.0, "°", "lever past this angle counts as braked (the dead point of the detent)"), damping=(40.0, "N·m·s/rad", "wheel damping when braked"),
                  frictionloss=(25.0, "N·m", "wheel dry friction when braked"),
                  lever_torque=(1.0, "N·m", "torque to push the lever over its dead point (either way)"),
                  over=(0.2, "", "how far the spring rest lies beyond the end, as a fraction of the longer side: the torque holding the lever at its end"))
    observables = dict(locked=Obs("bool", "", "whether this wheel is braked"), lever_deg=Obs("float", "°", "lever angle"),
                       wheel_speed=Obs("float", "rad/s", "wheel speed (0 when wheel is unbound)"))

    def setup(self, info):
        on = math.degrees(info["lever"]["pos"]) > self.p["engage_deg"]
        self.s.update(locked=on, lever_deg=math.degrees(info["lever"]["pos"]), wheel_speed=0.0)
        out = dict(wheel_damping=self.p["damping"], wheel_frictionloss=self.p["frictionloss"]) if on else {}
        if "lever_spring" in self._bind:
            j = info["lever"]
            travel(j, "lo", self.name)
            self.lo, self.hi = (float(x) for x in j["range"])
            e = math.radians(self.p["engage_deg"])
            if not self.lo < e < self.hi:
                raise BindingError(f"behaviour {self.name} (WheelBrake): engage_deg {self.p['engage_deg']} is not inside the lever range")
            self.side = max(e - self.lo, self.hi - e)
            self.k = self.p["lever_torque"] / ((1 + self.p["over"]) * self.side)
            need_stable(f"behaviour {self.name} (WheelBrake)", j, self.k, info["dt"])
            out["lever_spring"] = self._spring(on)
        return out

    def _spring(self, on):
        o = self.p["over"] * self.side
        return self.k, (self.hi + o) if on else (self.lo - o)

    def step(self, inp, dt):
        s = self.s
        s["lever_deg"] = deg = math.degrees(inp["lever"])
        if "wheel" in inp:
            s["wheel_speed"] = inp["wheel"]
        on = deg > self.p["engage_deg"]
        if on != s["locked"]:
            s["locked"] = on
            out = dict(wheel_damping=self.p["damping"], wheel_frictionloss=self.p["frictionloss"]) if on else dict(wheel_damping=None, wheel_frictionloss=None)
            if "lever_spring" in self._bind:
                out["lever_spring"] = self._spring(on)
            return out


@register
class PinLock(Behavior):
    """A spring-loaded pin locks a hinge when aligned. Wheelchair anti-tip bars lock at either end, the folding reacher's
    sleeve only when straight. Returning the pin between stops does not drag the hinge to an end. The model uses a narrow
    joint limit for the lock because the chair pins miss the bars by 28 mm and the reacher excludes sleeve-to-shaft contact."""
    every_s = 0.0
    contract = "A hinge with limits (the locked part) and the slide of its push-button pin (0 = out, pressed toward the upper limit)."
    inputs = dict(part=In("joint_pos", "hinge of the locked part"), pin=In("joint_pos", "slide of the push-button pin"))
    outputs = dict(part_range=Out("joint_range", "limits of the locked part, bound to the same hinge"))
    params = dict(release_frac=(0.5, "", "pin travel fraction past which the part is free"),
                  lock_hi=(True, "", "also lock the hinge at the upper end"),
                  engage_deg=(3.0, "°", "how near the end the hinge must be for the pin to engage"),
                  play_deg=(0.5, "°", "play of the locked part at its end"))
    observables = dict(locked=Obs("bool", "", "the pin holds the part"), at_hi=Obs("bool", "", "locked at the upper end (stowed)"))

    def setup(self, info):
        self.lo, self.hi = (float(x) for x in info["part"]["range"])
        self.pin = travel(info["pin"], "lo", self.name)
        self.play = math.radians(self.p["play_deg"])
        self.engage = math.radians(self.p["engage_deg"])
        self.s.update(locked=False, at_hi=False)
        self._update(info["part"]["pos"], info["pin"]["pos"])
        return dict(part_range=self._range())

    def _update(self, part, pin):
        if _frac(pin, *self.pin) >= self.p["release_frac"]:
            self.s.update(locked=False, at_hi=False)
        elif not self.s["locked"]:
            hi = self.p["lock_hi"] and part > self.hi - self.engage
            self.s.update(locked=bool(hi or part < self.lo + self.engage), at_hi=bool(hi))

    def _range(self):
        if not self.s["locked"]:
            return (self.lo, self.hi)
        return (self.hi - self.play, self.hi) if self.s["at_hi"] else (self.lo, self.lo + self.play)

    def step(self, inp, dt):
        locked = self.s["locked"]
        self._update(inp["part"], inp["pin"])
        if locked != self.s["locked"]:
            return dict(part_range=self._range())


@register
class WheelchairState(Behavior):
    """State summary of a manual folding wheelchair. Every mechanism is real; this only reads joint angles and the cushion position.
    "Safe to transfer" (transfer_ready) = both brakes locked + cushion in place + the armrest on the transfer side flipped up + both
    footplates flipped up or both hangers swung aside + not folded."""
    every_s = 0.01
    contract = ("Hinge joints of the two brake push levers (0 released, positive pushes to lock); hinge joints of the two armrests, two "
                "footrest hangers, two footplates and two anti-tip bars; the push-button lock plungers (slide) of the two anti-tip bars; "
                "the folding slide joint; poses of the right side frame body (root) and the cushion body.")
    inputs = dict(brake_l=In("joint_pos", "left brake lever"), brake_r=In("joint_pos", "right brake lever"), arm_l=In("joint_pos", "left armrest"), arm_r=In("joint_pos", "right armrest"),
                  hanger_l=In("joint_pos", "left footrest hanger"), hanger_r=In("joint_pos", "right footrest hanger"), plate_l=In("joint_pos", "left footplate"),
                  plate_r=In("joint_pos", "right footplate"),
                  antitip_l=In("joint_pos", "left anti-tip bar"), antitip_r=In("joint_pos", "right anti-tip bar"), fold=In("joint_pos", "folding slide joint"),
                  frame=In("body_pose", "right side frame (root body)"), cushion=In("body_pose", "cushion body", required=False),
                  wheel_l=In("joint_vel", "left rear wheel", required=False), wheel_r=In("joint_vel", "right rear wheel", required=False), t=In("time"))
    params = dict(brake_on_deg=(50.0, "°", "lever pushed beyond this angle counts as locked (travel 53°, over centre at about 48°)"),
                  arm_up_deg=(60.0, "°", "armrest flipped beyond this angle counts as up"),
                  plate_up_deg=(60.0, "°", "footplate flipped beyond this angle counts as up"), hanger_out_deg=(45.0, "°", "hanger swung out beyond this angle counts as clear"),
                  antitip_down_deg=(3.0, "°", "anti-tip bar within this angle counts as down"), open_m=(0.004, "m", "fold travel below this counts as unfolded"),
                  folded_m=(0.20, "m", "above this counts as folded"),
                  cushion_tol=(0.025, "m", "cushion this close to the seat centre counts as in place"),
                  transfer_side=("either", "", "transfer side: l, r or either (an armrest up on either side is enough)"),
                  wheel_r_m=(0.305, "m", "rear wheel radius (only to turn wheel speed into speed)"))
    observables = dict(brake_l=Obs("bool", "", "left brake locked"), brake_r=Obs("bool", "", "right brake locked"), brakes_locked=Obs("bool", "", "both brakes locked"),
                       armrest_l=Obs("bool", "", "left armrest up"), armrest_r=Obs("bool", "", "right armrest up"),
                       footplate_l=Obs("str", "", "left footrest: down (feet can rest on it) / up (flipped up) / swung (hanger swung aside)"),
                       footplate_r=Obs("str", "", "right footrest"),
                       feet_clear=Obs("bool", "", "both footrests up or swung aside (nothing in front of the feet when standing up or sitting down)"),
                       antitip_down=Obs("bool", "", "both anti-tip bars down"), folded=Obs("bool", "", "folded"), unfolded=Obs("bool", "", "fully unfolded"),
                       fold_m=Obs("float", "m", "fold travel (how far the two side frames have moved together)"), cushion_seated=Obs("bool", "", "cushion on the seat"),
                       transfer_ready=Obs("bool", "", "safe to transfer (see the class description)"), tilt_deg=Obs("float", "°", "angle of the frame's vertical axis from vertical"),
                       speed=Obs("float", "m/s", "mean linear speed of the two rear wheels"), brake_l_deg=Obs("float", "°", ""), brake_r_deg=Obs("float", "°", ""))

    def setup(self, info):
        _init(self, footplate_l="down", footplate_r="down", unfolded=True)

    def step(self, inp, dt):
        s, p = self.s, self.p
        bl, br = _deg(inp["brake_l"]) > p["brake_on_deg"], _deg(inp["brake_r"]) > p["brake_on_deg"]
        al, ar = _deg(inp["arm_l"]) > p["arm_up_deg"], _deg(inp["arm_r"]) > p["arm_up_deg"]

        def foot(sd):
            if _deg(inp[f"hanger_{sd}"]) > p["hanger_out_deg"]:
                return "swung"
            return "up" if _deg(inp[f"plate_{sd}"]) > p["plate_up_deg"] else "down"
        fl, fr = foot("l"), foot("r")
        fold = inp["fold"]
        pos, R = inp["frame"]
        seated = False
        if "cushion" in inp:
            cp, cR = inp["cushion"]
            rel = R.T @ (np.asarray(cp) - np.asarray(pos))
            seated = bool(np.linalg.norm(rel) < p["cushion_tol"] and (R.T @ cR)[2, 2] > 0.97)
        side = p["transfer_side"]
        arm_ok = (al or ar) if side == "either" else (al if side == "l" else ar)
        clear = fl != "down" and fr != "down"
        sp = 0.0
        if "wheel_l" in inp and "wheel_r" in inp:
            sp = 0.5 * (inp["wheel_l"] + inp["wheel_r"]) * p["wheel_r_m"]
        s.update(brake_l=bl, brake_r=br, brakes_locked=bl and br, armrest_l=al, armrest_r=ar, footplate_l=fl, footplate_r=fr, feet_clear=clear,
                 antitip_down=abs(_deg(inp["antitip_l"])) < p["antitip_down_deg"] and abs(_deg(inp["antitip_r"])) < p["antitip_down_deg"],
                 folded=fold > p["folded_m"], unfolded=fold < p["open_m"], fold_m=float(fold), cushion_seated=seated,
                 transfer_ready=bool(bl and br and seated and arm_ok and clear and fold < p["open_m"]), tilt_deg=_tilt(R), speed=float(sp),
                 brake_l_deg=_deg(inp["brake_l"]), brake_r_deg=_deg(inp["brake_r"]))


@register
class Zipper(Behavior):
    """Zipper: the position of the slider joint (slide or hinge) sets the limits of the hinges along the bag's opening edges."""
    contract = ("The asset needs a slider joint (slide or hinge, with limits, one end is closed) and one or more hinges along the opening "
                "edges (with limits, the lower limit closed).")
    inputs = dict(slider=In("joint_pos", "slider joint (slide: metres; hinge: radians)"))
    outputs = dict(lips=Out("joint_range", "limits of the opening edge (or top flap) hinges; several may be bound", many=True))
    params = dict(closed=("lo", "", "which end of the slider counts as closed: lo / hi"),
                  play=(math.radians(0.5), "rad", "play left at the opening edges when closed"),
                  closed_tol=(0.003, "joint unit", "slider this close to the closed end counts as closed (metres for a slide joint, radians for a hinge)"),
                  unlock=(0.0, "", "opening edges start to loosen only when the open fraction exceeds this (0 = loosen in proportion from the start)"))
    observables = dict(zipped=Obs("bool", "", "whether the zipper is closed"), open_frac=Obs("float", "", "open length as a fraction of the full length"),
                       open_count=Obs("int", "times", "total changes from closed to open"))

    def setup(self, info):
        j = info["slider"]
        if not j["limited"] or j["range"][1] - j["range"][0] <= 0:
            raise BindingError(f"behaviour {self.name} (Zipper): slider joint {j['name']!r} needs a travel range")
        if j["type"] not in ("slide", "hinge"):
            raise BindingError(f"behaviour {self.name} (Zipper): slider joint {j['name']!r} must be a slide or hinge joint, got {j['type']}")
        if not 0.0 <= float(self.p["unlock"]) < 1.0:
            raise BindingError(f"behaviour {self.name} (Zipper): unlock must be in [0, 1), got {self.p['unlock']}")
        lo, hi = j["range"]
        self.zero = lo if self.p["closed"] == "lo" else hi
        self.length = hi - lo
        self.dir = 1.0 if self.p["closed"] == "lo" else -1.0
        self.lips = []
        for lj in info["lips"]:
            if not lj["limited"]:
                raise BindingError(f"behaviour {self.name} (Zipper): opening edge joint {lj['name']!r} needs limits (lower limit closed)")
            self.lips.append((float(lj["range"][0]), float(lj["range"][1])))
        frac = self._frac(j["pos"])
        self.s.update(zipped=frac * self.length < self.p["closed_tol"], open_frac=frac, open_count=0, _last=-1.0)
        return dict(lips=self._ranges(frac))

    def _frac(self, x):
        return min(1.0, max(0.0, (x - self.zero) * self.dir / self.length))

    def _ranges(self, frac):
        play, u = self.p["play"], float(self.p["unlock"])
        g = min(1.0, max(0.0, (frac - u) / (1.0 - u)))
        return [(lo, lo + play + g * max(0.0, (hi - lo) - play)) for lo, hi in self.lips]

    def step(self, inp, dt):
        s = self.s
        frac = self._frac(inp["slider"])
        zipped = frac * self.length < self.p["closed_tol"]
        if s["zipped"] and not zipped:
            s["open_count"] += 1
        s["zipped"], s["open_frac"] = zipped, frac
        if abs(frac - s["_last"]) < 1e-4:
            return None
        s["_last"] = frac
        return dict(lips=self._ranges(frac))


# ======================================================================== binding helpers S01 calls, alphabetically


def bindings_blister(card, press="blister_box", fingers=None, name=None):
    """BlisterPop of one blister card. fingers: {name: (body name, tip frame name)}, e.g. a robot's finger or the resident's thumb."""
    press_ = {}
    tips = {}
    if press:
        press_["press"] = [f"{press}_plunger", f"{card}_card"]
        tips["press"] = f"{press}_pin_tip"
    for k, (body, frame) in (fingers or {}).items():
        press_[k] = [body, f"{card}_card"]
        tips[k] = frame
    bind = dict(press=press_, tips=tips, cells=[f"{card}_cell{i}" for i in range(10)], welds=[f"{card}_w{i}" for i in range(10)],
                domes=[f"{card}_dome{i}" for i in range(10)], dents=[f"{card}_dent{i}" for i in range(10)],
                foils=[f"{card}_foil{i}" for i in range(10)], torns=[f"{card}_torn{i}" for i in range(10)])
    return [dict(name=name or f"{card}_pop", type="BlisterPop", bind=bind)]


# Binding tables (used directly by the scene; P is the asset's prefix in the scene)
def bindings_bucket(P="mop_bucket", wash_l=4.0, sump_l=0.0, name="bucket"):
    """Mop bucket. Frames must be registered first as '<P>_<name>' (frames in the description). Public quantities: <name>_wash.volume_l,
    <name>_sump.volume_l (water in the bucket), <name>_drive.rpm / pedal_count / coast_s, <name>_drain.open."""
    B = [dict(name=f"{name}_wash", type="LiquidContainer", bind=dict(opening=f"{P}_wash_opening", level=f"{P}_wash_level"),
              params=dict(capacity_l=8.3, radius=0.1115, height=0.215, volume_l=wash_l, temp_c=22.0, c_dry=900.0, loss_w_per_k=3.0, q_max=0.6)),
         dict(name=f"{name}_sump", type="LiquidContainer", bind=dict(opening=f"{P}_sump_opening", level=f"{P}_sump_level"),
              params=dict(capacity_l=7.1, radius=0.1115, height=0.185, volume_l=sump_l, temp_c=22.0, c_dry=900.0, loss_w_per_k=3.0, q_max=0.6)),
         dict(name=f"{name}_drive", type="OneWayDrive", bind=dict(clutch=f"{P}_clutch", output=f"{P}_basket", pedal=f"{P}_pedal", limit=f"{P}_clutch")),
         dict(name=f"{name}_drain", type="DrainValve", bind=dict(plug=f"{P}_drain", outlet=f"{P}_drain_outlet", stream=f"{P}_drain_stream"),
              params=dict(source=f"{name}_sump")),
         dict(name=f"{name}_surface", type="FollowValue", bind=dict(value=f"{name}_wash.volume_l", joint=f"{P}_wash_level", spring=f"{P}_wash_level"),
              params=dict(lo=0.0, hi=6.71, stiffness=200.0))]                        # the wash area's water surface follows the amount of water
    return B


FEET = ("fl", "fr", "rl", "rr")


def bindings_commode(P="commode", pail="commode_pail", pail_lid="commode_pail_lid", floor="world", name="commode", volume_l=0.0, kind="water", temp_c=22.0):
    """The complete bedside commode chair. floor is the body the floor belongs to (on the test rig the floor is the world plane; in the
    room asset it is the floor body). pail=None: no pail; pail_lid=None: pail without a lid.
    Returns (binding table, initial liquid); for the initial liquid see bindings_pail. Behaviour names: <name> (CommodeChair),
    <name>_leg_fl/fr/rl/rr (PinLatch), <name>_pail (LiquidContainer), <name>_pail_lid (SeatedLid)."""
    b = [dict(name=f"{name}_leg_{f}", type="PinLatch", bind=dict(slide=f"{P}_foot_{f}", pin=f"{P}_pin_{f}"), params=dict(pitch=0.0254, n_holes=5, grip_height0=0.420)) for f in FEET]
    init = []
    bind = dict(seat=f"{P}_seat", lid=f"{P}_lid", body=f"{P}_frame", arms=[f"{P}_arm_l", f"{P}_arm_r"], arm_pins=[f"{P}_arm_pin_l", f"{P}_arm_pin_r"],
                feet=[[f"{P}_foot_{f}", floor] for f in FEET], pins=[f"{name}_leg_{f}.pin_engaged" for f in FEET], idx=[f"{name}_leg_{f}.height_idx" for f in FEET])
    if pail:
        pb, init = bindings_pail(pail, pail_lid, f"{name}_pail", volume_l, kind, temp_c)
        b += pb
        bind.update(pail=f"{pail}_base", pail_seat=f"{P}_pail_seat")
        if pail_lid:
            bind["pail_lid"] = f"{name}_pail_lid.seated"
    b.append(dict(name=name, type="CommodeChair", bind=bind))
    return b, init


# Binding templates
def _meta(asset):
    from roboaide.physics.asset import description
    return description(asset)


def bindings_dispenser(asset, P=None, name=None, count=None, n=None, takers=None, **params):
    """Wet wipes pack / tissue box / pocket tissues. asset is one of wet_wipes, tissue_box, fx_tissue_soft, fx_tissue_pocket; P is its
    prefix in the scene (the asset name by default).
    count: initial number of sheets (default_count from the asset meta by default; if the scene uses a different mass the two must
    match). takers: {who: frame on the hand or gripper}, used by the take command to check reach."""
    P = P or asset
    name = name or P
    d = _meta(asset)["dispenser"]
    n = n or d["pool"]
    count = d["default_count"] if count is None else count
    bind = dict(forces=[f"{P}_hold{i}" for i in range(n)], welds=[f"{P}_hold{i}" for i in range(n)], collide=[f"{P}_s{i}_sheet" for i in range(n)],
                sheets=[f"{P}_s{i}_sheet" for i in range(n)], park={str(i): f"{P}_s{i}_sheet_free" for i in range(n)}, slot=f"{P}_slot", access={"pack": f"{P}_slot"})
    out = []
    if d.get("lid"):
        bind["lids"] = {"pack": f"{P}_{d['lid']}"}
        out.append(dict(name=f"{name}_lid", type="CaseLid", bind=dict(lid=f"{P}_{d['lid']}", catch=f"{P}_catch")))
    if takers:
        bind["takers"] = dict(takers)
    sh = _meta(d["sheet_asset"])["sheet"]
    pr = dict(compartments={"pack": {d["item"]: int(count)}}, release_force=d["release_force"], release_force_full=d["release_force_full"], full_count=d["full_count"],
              open_frac=0.2, rearm=round(sh["up"] + sh["down"] + 0.01, 4))          # the next sheet appears only once the pulled one has fully left the slot
                                                                                      # (sheet length + 1 cm): otherwise two sheets overlap and the new one is pushed out by the old
    pr.update(params)
    return out + [dict(name=name, type="SheetDispenser", bind=bind, params=pr)]


def bindings_drawer_count(pills, drawer="blister_box_drawer", name="blister_drawer"):
    """Counts pills in the pill catch drawer (RegionCount). pills: list of pill body names."""
    reg = _meta("blister_box_drawer")["regions"]["inside"]
    fr = _meta("blister_box_drawer")["frames"]["inside"]["pos"]
    lo = [reg[0][i] - fr[i] for i in range(3)]
    hi = [reg[1][i] - fr[i] for i in range(3)]
    return [dict(name=name, type="RegionCount", bind=dict(frames=dict(d=f"{drawer}_inside"), items=list(pills)), params=dict(regions=dict(drawer=dict(frame="d", box=[lo, hi]))))]


# Binding tables of the three vacuum flasks
KITS = dict(iron=("thermos_flask", "thermos_flask_cork", "thermos_flask_cap"))


LINER = dict(capacity_l=2.0, radius=0.052, height=0.236, mouth_radius=0.019, c_dry=380.0, loss_w_per_k=0.60, closed_loss_w_per_k=0.058, q_max=0.06)


NECK = dict(iron=0.056, plastic=0.042, bamboo=0.056)


CUP = dict(iron=dict(capacity_l=0.17, radius=0.0310, height=0.0577, c_dry=40.0, loss_w_per_k=0.5, q_max=0.15),
           plastic=dict(capacity_l=0.22, radius=0.0345, height=0.0617, c_dry=75.0, loss_w_per_k=0.6, q_max=0.2),
           bamboo=dict(capacity_l=0.16, radius=0.0310, height=0.0537, c_dry=38.0, loss_w_per_k=0.5, q_max=0.15))


PLUG = dict(turns=1.5, pitch=0.004)


# Stoppered / capped judgement (SeatedLid, observe only): merely set on without pressing, a cork sits about 7 mm high, an aluminium cap
# about 9 mm, a plastic cup lid about 14 mm, all outside the tolerance
SEAT = dict(cork=dict(tol=0.003, tol_deg=8.0, off=0.005), cap=dict(tol=0.004, tol_deg=10.0, off=0.006))


def bindings_flask(kind, P=None, stopper=None, cap=None, volume_l=1.6, temp_c=88.0, name=None, cup=True):
    """Binding table of one vacuum flask. kind: 'iron', 'plastic', 'bamboo'. P, stopper and cap are the prefixes of the three assets
    flask, stopper and cup lid (the asset names by default); stopper=False or cap=False means that piece is not in the scene (a flask
    without stopper stays open; the screw stopper of the plastic one belongs to the flask and must be present).
    Frames must be registered first (frames in the description, registered as '<prefix>_<name>'): opening, neck_seat and shoulder_seat on the
    flask, seat on the stopper, seat and opening on the cup lid.
    The tight fits are real contact; the scene needs no constraint. The liquid and heat fields must be on (liquid and heat in World's
    fields, default configuration is fine).
    Behaviour names: <name> (NeckedFlask), <name>_cork (SeatedLid) or <name>_plug (ThreadedCap), <name>_cap (SeatedLid), <name>_cup
    (the cup lid as a cup, LiquidContainer)."""
    a, b, c = KITS[kind]
    P = P or a
    stopper = b if stopper is None else stopper
    cap = c if cap is None else cap
    name = name or P
    out, closed = [], None
    if kind == "plastic":
        if not stopper:
            raise BindingError("the screw stopper of the plastic flask is a jointed part of the flask asset; the twin asset fx_flask_plastic_plug must be "
                               "placed too (stopper gives its prefix). For an open flask, unscrew the stopper and take it away at the start")
        out.append(dict(name=f"{name}_plug", type="ThreadedCap",
                        bind=dict(turn=f"{P}_plug_turn", cap=f"{P}_plug", base=f"{P}_shell", free=f"{stopper}_plug", cap_collide=f"{P}_plug", free_collide=f"{stopper}_plug",
                                  free_qpos=f"{stopper}_plug_free", turn_qpos=f"{P}_plug_turn", rise_spring=f"{P}_plug_rise"),
                        params=dict(turns=PLUG["turns"], pitch=PLUG["pitch"], rise_stiffness=500.0, tol=0.0025, tol_deg=20.0)))
        closed = f"{name}_plug.engaged"
    elif stopper:
        out.append(dict(name=f"{name}_cork", type="SeatedLid", bind=dict(lid=f"{stopper}_seat", seat=f"{P}_neck_seat"), params=dict(SEAT["cork"])))
        closed = f"{name}_cork.seated"
    out.append(dict(name=name, type="NeckedFlask", bind=dict(opening=f"{P}_opening", **(dict(closed=closed) if closed else {})),
                    params=dict(LINER, neck_height=NECK[kind], volume_l=volume_l, temp_c=temp_c)))
    if cap:
        out.append(dict(name=f"{name}_cap", type="SeatedLid", bind=dict(lid=f"{cap}_seat", seat=f"{P}_shoulder_seat"), params=dict(SEAT["cap"])))
        if cup:
            out.append(dict(name=f"{name}_cup", type="LiquidContainer", bind=dict(opening=f"{cap}_opening"), params=dict(CUP[kind], volume_l=0.0)))
    return out


def bindings_glasses_case(P="glasses_case", name="glasses_case", glasses=None):
    """Glasses case. glasses: {name: body name of the glasses}; if given, an extra RegionCount publishes whether the glasses are in the
    case (<name>_in.where)."""
    out = [dict(name=name, type="CaseLid", bind=dict(lid=f"{P}_lid"), params=dict(closed_deg=1.5, open_deg=60.0))]
    if glasses:
        import roboaide.behaviors.devices  # noqa: F401  (RegionCount)
        half = _meta("glasses_case")["regions"]["inside"]
        out.append(dict(name=f"{name}_in", type="RegionCount", bind=dict(frames={"in": f"{P}_inside"}, items=dict(glasses)),
                        params=dict(regions={"case": dict(frame="in", box=[[-half[0], -half[1], -half[2]], half])}, classes={k: "glasses" for k in glasses})))
    return out


def bindings_hearing_case(P="hearing_aid_case", name="hearing_case", aids=None):
    """Hearing aid case. aids: {"l": body name of the left aid, "r": body name of the right aid} (default: the default prefixes of
    hearing_aid_left / _r).
    <name>_slots.where publishes the slot each aid is in (slot_l / slot_r / empty)."""
    import roboaide.behaviors.devices  # noqa: F401  (RegionCount)
    aids = aids or {"l": "hearing_aid_left_aid", "r": "hearing_aid_right_aid"}
    half = _meta("hearing_aid_case")["regions"]["slot"]
    box = [[-half[0], -half[1], 0.0], [half[0], half[1], 2 * half[2]]]
    return [dict(name=name, type="CaseLid", bind=dict(lid=f"{P}_lid", catch=f"{P}_catch")),
            dict(name=f"{name}_slots", type="RegionCount", bind=dict(frames={"l": f"{P}_slot_l", "r": f"{P}_slot_r"}, items=dict(aids)),
                 params=dict(regions={"slot_l": dict(frame="l", box=box), "slot_r": dict(frame="r", box=box)}, classes={k: f"aid_{k}" for k in aids}))]


def bindings_heater(P="fan_heater", name="heater", **params):
    """Binding table of the fan heater (always powered: no cords or plugs)."""
    st = [math.radians(a) for a in (0.0, 50.0, 100.0, 150.0)]
    b = [dict(name=f"{name}_mode", type="StopDetent", bind=dict(joint=f"{P}_mode", spring=f"{P}_mode"), params=dict(stops=st, labels=["off", "fan", "low", "high"], torque=0.045)),
         dict(name=f"{name}_thermo_hold", type="JointFriction", bind=dict(frictionloss=[f"{P}_thermo"]), params=dict(value=0.08)),   # without it the thermostat knob turned at <0.025 N m
         dict(name=name, type="FanHeater", bind=dict(mode=f"{name}_mode.index", thermo=f"{P}_thermo", tip=f"{P}_tip", outlet=f"{P}_outlet", filter=f"{P}_filter",
                                                     glow=f"{P}_glow", lamp=f"{P}_lamp"), params=dict(params))]      # airflow unbound: no airflow
    # mesh in the asset (the visual timeline still has the key '<name>.airflow')
    return b


def bindings_mop(P="mop", bucket_P="mop_bucket", bucket="bucket", wetness0=0.0, name="mop", n_strands=18):
    """Mop. With bucket_P/bucket given, it connects to that bucket (soaking, seating in the basket, water spun out into the sump); with
    both None the mop only drips and mops.
    Public quantities: <name>.wetness, half_dry, too_wet, in_basket, spin_rpm, spin_revs, absorbed_l, deposited_l…; <name>_pole.locked,
    length_m."""
    strands = [f"{P}_s{i:02d}" for i in range(n_strands)]
    bind = dict(pad=f"{P}_pad", head=f"{P}_head", spin=f"{P}_spin", strands=strands, springs=strands, wet=f"{P}_wet_value", drip=f"{P}_dripping")
    params = dict(wetness0=wetness0)
    if bucket_P:
        bind.update(seat=f"{P}_seat", basket=f"{bucket_P}_basket_seat", wash=f"{bucket_P}_wash")
        params.update(wash=f"{bucket}_wash", sump=f"{bucket}_sump")
    return [dict(name=name, type="SpinMop", bind=bind, params=params),
            dict(name=f"{name}_pole", type="TwistLock", bind=dict(collar=f"{P}_lock", slide=f"{P}_telescope", slide_friction=f"{P}_telescope")),
            dict(name=f"{name}_look", type="FollowValue", bind=dict(value=f"{name}.wetness", joint=f"{P}_wetness", spring=f"{P}_wetness"),
                 params=dict(lo=0.0, hi=1.0, stiffness=200.0))]                       # wetness indicator joint: the renderer switches the strands' dry/damp/wet look by it


def bindings_mug(P="enamel_mug_lidded", L="enamel_mug_lid", name="mug", volume_l=0.35, temp_c=45.0):
    """Enamel mug: <name>_lid (SeatedLid) and <name> (LiquidContainer)."""
    MG = MUG
    b = [] if L is None else [_lid(f"{name}_lid", P, L, 0.005, 10.0)]
    bind = dict(opening=f"{P}_opening", level=f"{P}_water")
    if L is not None:
        bind["closed"] = f"{name}_lid.seated"
    b.append(dict(name=name, type="LiquidContainer", bind=bind,
                  params=dict(capacity_l=MG["CAP"], radius=MG["R_IN"], height=MG["H"] - MG["Z_FLOOR"], volume_l=volume_l, temp_c=temp_c, c_dry=95.0, loss_w_per_k=1.0, closed_loss_w_per_k=0.5, q_max=0.20)))
    return b


def bindings_oximeter(fingers=None, values=None, P="oximeter", name="oximeter", **params):
    bind = dict(lid=f"{P}_lid", button=f"{P}_button", mouth=f"{P}_mouth", screen=f"{P}_screen", backlight=f"{P}_backlight", text=f"text:{P}_screen_text")
    if fingers:
        bind["fingers"] = dict(fingers)
    return [dict(name=name, type="FingerOximeter", bind=bind, params=dict(values=dict(values or {}), **params))]


def bindings_oxygen(P="oxygen_concentrator", bottle="oxygen_humidifier_bottle", cannula="nasal_cannula", name="oxy", water_l=0.15, water_c=22.0, on=False,
                    hours=1263.4, **params):
    """Binding table of the oxygen concentrator. Frames must be registered first as '<prefix>_<name>' (frames in the description). bottle /
    cannula None means that piece is not in the scene. Always powered: no cords or plugs."""
    b = [dict(name=f"{name}_switch", type="BistableRocker", bind=dict(joint=f"{P}_rocker", spring=f"{P}_rocker", damping=f"{P}_rocker"),
              params=dict(torque=0.018, on_side="hi", initial="on" if on else "off"))]      # 0.018 N·m past the middle: about 3.3 N on the key face,
    # below the machine's rolling resistance (about 5 N), so pressing the switch does not push the machine away
    bind = dict(switch=f"{name}_switch.on", knob=f"{P}_knob", ball=f"{P}_ball", lift=f"{P}_ball", body=f"{P}_body",
                led_power=f"{P}_led_power", led_low=f"{P}_led_low", led_alarm=f"{P}_led_alarm", rocker_lamp=f"{P}_rocker_lamp", lcd=f"{P}_lcd", bubbles=f"{P}_bubbles")
    if bottle:
        bind.update(seat=f"{P}_cup_seat", bottle=f"{bottle}_seat")
    if cannula:
        bind["tube"] = f"{name}_tube.attached"
    b.append(dict(name=name, type="OxygenConcentrator", bind=bind, params=dict(bottle=f"{name}_bottle" if bottle else None, hours0=hours, **params)))
    if bottle:
        b.append(dict(name=f"{name}_bottle", type="LiquidContainer", bind=dict(opening=f"{bottle}_opening", closed=f"{name}.bottle_seated", level=f"{bottle}_water"),
                      params=dict(capacity_l=0.25, radius=0.0285, height=0.098, volume_l=water_l, temp_c=water_c, c_dry=60.0, loss_w_per_k=0.5, closed_loss_w_per_k=0.3, q_max=0.12)))
    if cannula:
        b.append(dict(name=f"{name}_tube", type="DetachableLid", bind=dict(force=f"{cannula}_hold", lid=f"{cannula}_connector", seat=f"{P}_outlet", weld=f"{cannula}_hold", capture=f"{cannula}_hold"),
                      params=dict(release_force=6.0, tol=0.008, tol_deg=30.0, rearm=0.025, max_speed=0.12)))
    return b


def bindings_pail(P="commode_pail", lid="commode_pail_lid", name="pail", volume_l=0.0, kind="water", temp_c=22.0):
    """Commode pail (usable alone). Frames '<P>_opening', '<P>_cover_seat', '<lid>_seat' must be registered first (frames in the description).
    lid=None: no pail lid.
    Returns (binding table, initial liquid). The initial liquid is [dict(container, liters, kind, temp_c)]: after the World is built,
    fill_initial(world, initial liquid) adds it to the liquid field (the volume_l parameter of LiquidContainer can only add plain water;
    liquid with a kind goes through the liquid field's add; kind is the content label, e.g. 'urine', 'wash_water')."""
    b = []
    if lid:
        b.append(dict(name=f"{name}_lid", type="SeatedLid", bind=dict(lid=f"{lid}_seat", seat=f"{P}_cover_seat"), params=dict(tol=0.008, tol_deg=10.0)))
    b.append(dict(name=name, type="LiquidContainer", bind=dict(opening=f"{P}_opening", **(dict(closed=f"{name}_lid.seated") if lid else {})),
                  params=dict(capacity_l=8.0, radius=0.117, height=0.196, volume_l=0.0, temp_c=temp_c, c_dry=900.0, q_max=0.6)))
    b.append(dict(name=f"{name}_surface", type="FollowValue", bind=dict(value=f"{name}.volume_l", joint=f"{P}_level", spring=f"{P}_level"), params=dict(lo=0.0, hi=8.171, stiffness=200.0)))
    return b, [dict(container=name, liters=float(volume_l), kind=kind, temp_c=temp_c)]


def bindings_spittoon(P="spittoon", L="spittoon_lid", name="spittoon", volume_l=0.3, temp_c=22.0):
    """Spittoon: <name>_lid (SeatedLid) and <name> (LiquidContainer)."""
    SP = SPITTOON
    b = [] if L is None else [_lid(f"{name}_lid", P, L, 0.008, 12.0)]
    bind = dict(opening=f"{P}_opening", level=f"{P}_water")
    if L is not None:
        bind["closed"] = f"{name}_lid.seated"
    b.append(dict(name=name, type="LiquidContainer", bind=bind,
                  params=dict(capacity_l=SP["CAP"], radius=SP["LQ_R"], height=SP["LQ_H"], volume_l=volume_l, temp_c=temp_c, c_dry=350.0, loss_w_per_k=1.8, closed_loss_w_per_k=0.9, q_max=0.5)))
    return b


def bindings_thermo(targets, P="forehead_thermometer", dock="forehead_thermometer_dock", name="thermo", values=None, kinds=None, sources=None, covers=None, **params):
    """Forehead thermometer. targets: {target name: frame name} (the resident's forehead, the water surface in a cup..., registered by the
    scene); values: {target name: temperature}; sources: {target name: 'behaviour.key'}."""
    bind = dict(trigger=f"{P}_trigger", probe=f"{P}_probe", targets=dict(targets), mode=f"{P}_mode", screen=f"{P}_screen_text", backlight=f"{P}_backlight",
                screen_image=f"{P}_screen")           # the screen object takes the seven-segment picture; the text goes to text:<P>_screen_text (no render target, timeline only)
    if covers:
        bind["covers"] = dict(covers)
    if sources:
        bind["sources"] = dict(sources)
    if dock:
        bind.update(seat=f"{P}_seat", dock=f"{dock}_seat")
    return [dict(name=f"{name}_mode", type="BistableRocker", bind=dict(joint=f"{P}_mode", spring=f"{P}_mode", damping=f"{P}_mode"), params=dict(torque=2.5, on_side="hi", snap_s=0.04)),      # torque 1.2 switched at 1-2 N (rule 2-4 N)
            dict(name=name, type="AimThermometer", bind=bind, params=dict(values=dict(values or {}), kinds=dict(kinds or {}), **params))]


def bindings_walker_lock(prefix="walker"):
    return [dict(name=f"{prefix}_latch_{side}", type="WalkerFoldLatch",
                 bind=dict(fold=f"{prefix}_{side}_fold", pin=f"{prefix}_{side}_fold_lock"))
            for side in WALKER_LOCK_SIDES]


# Home-wide call system (functional plan step 3). The call keys of the shared assets, by the joint name after the row's prefix:
CALL_KEYS = (("_panel_call", "call"), ("_pull_cord", "call"), ("_call_press", "call"), ("_panel_cancel", "cancel"))


def bindings_call_system(model, name="call", indicators=(), cords=(), extra_calls=None, exclude=()):
    """Bindings of one call system over every call key in the model: a list of (binding, joints).
    - call_panel rows (<P>_panel_call, <P>_pull_cord, <P>_panel_cancel) give call keys, a cancel key and the indicator <P>_led_call.
    - call_button rows (<P>_call_press) give pendant keys: the bedside pendant and the wearable alarm pendant.
    - cords: instance names of pull cords whose joint is <cord>_pull (S04's cord_wc, cord_shower).
    - extra_calls: {source: observable} of keys bound elsewhere (the phone's SOS key).
    - indicators: more emission targets lit during a call (corridor door light, bed head unit LED).
    - exclude: row prefixes to leave out.
    The keys are read only (the assets carry their own return springs). Each key's SpringReturnButton is named after its joint, and
    the call source is the row prefix plus the key (s02_call_panel/call). Named "call" by default, so the harness logs nurse_call
    events from it; in a whole-home world it replaces the per-room CallSystems."""
    J = mujoco.mjtObj.mjOBJ_JOINT
    # a room's view of the home model (roboaide.room_view.RoomView) shows other rooms' joints under a name starting with "\x00":
    # they are not this room's keys (the home-wide call system binds them by their real names), so they are left out
    names = sorted(n for n in (model.joint(i).name for i in range(model.njnt)) if n and not n.startswith("\x00"))
    out, call, cancel, leds = [], {}, {}, []
    for jn in names:
        for suf, role in CALL_KEYS:
            if not jn.endswith(suf):
                continue
            P = jn[:-len(suf)]
            if not P or P in exclude:
                continue
            key = suf.lstrip("_")
            out.append((dict(name=jn, type="SpringReturnButton", bind=dict(joint=jn)), [jn]))
            (call if role == "call" else cancel)[f"{P}/{key}"] = f"{jn}.pressed"
            if suf == "_panel_call":
                leds.append(f"{P}_led_call")
    for c in cords:
        jn = f"{c}_pull"
        if room_view.name2id(model, J, jn) >= 0 and c not in exclude:
            out.append((dict(name=jn, type="SpringReturnButton", bind=dict(joint=jn)), [jn]))
            call[f"{c}/pull"] = f"{jn}.pressed"
    call.update(extra_calls or {})
    if not call:
        return out
    bind = dict(call=call)
    if cancel:
        bind["cancel"] = cancel
    if leds or indicators:
        bind["indicators"] = leds + list(indicators)
    out.append((dict(name=name, type="CallSystem", bind=bind), []))
    return out


# Window locks (functional plan step 2). The shared window assets lock by contact: a casement's handle turned to 90° puts its cam into
# the jamb pocket, a slider's bolt pushed down enters its hole in the sill, and the child-safety restrictor / stop catches the sash after
# about 100 mm. Here those parts get two-position detents (they stay where they are put, and their state is readable), and every sash gets
# an open-state reader (Latch with only the door bound, as S01 does for its window).
WINDOW_PARTS = (
    # (joint, kind): kind decides the detent; sashes get a reader
    *[(f"sash{i}", "sash") for i in range(4)], *[(f"handle{i}", "handle") for i in range(4)], *[(f"restrictor{i}", "restrictor") for i in range(4)],
    ("sash_in", "sash"), ("sash_out", "sash"), ("lock_in", "bolt"), ("lock_out", "bolt"), ("stop", "restrictor"),
)
WINDOW_DETENTS = {   # stops (joint units), labels, torque at the midpoint (N·m, or N for the slide bolt)
    "handle": ([0.0, math.pi / 2], ["unlocked", "locked"], 0.15),
    "bolt": ([0.0, 0.01], ["unlocked", "locked"], 2.0),
    "restrictor": ([0.0, math.pi / 2], ["engaged", "folded"], 0.05),
}


def bindings_window(model, P, name=None):
    """Bindings for the window placed with prefix P (the row's name): a list of (binding, joints).
    - <name>_<sash> (Latch, reader only): open, open_frac, open_count of each sash.
    - <name>_<handle|lock_in|lock_out> (StopDetent, labels unlocked / locked): casement lever handles (0 and 90°) and slider bolts
      (0 and 10 mm down). Locked, the part itself holds the sash shut by contact.
    - <name>_<restrictor|stop> (StopDetent, labels engaged / folded): the child-safety restrictor; engaged it stops the sash after about
      100 mm, folded it lies clear. A slider's stop catches only the inner sash (sash_in).
    Everything starts at the asset's rest pose: shut, unlocked, restrictor engaged. To start locked, set the handle / bolt qpos to its
    locked stop in the room state (the detent keeps it there).
    S01's window_sliding (crescent lock, already read by S01's bindings) has none of these joints and gets nothing.
    Joints that are not in the model are skipped, so the same call works for every variant."""
    J = mujoco.mjtObj.mjOBJ_JOINT
    name = name or P
    out = []
    if room_view.name2id(model, J, f"{P}_lock") >= 0 and room_view.name2id(model, J, f"{P}_lock_in") < 0:
        return out                                                               # window_sliding: S01's own readers
    for part, kind in WINDOW_PARTS:
        j = f"{P}_{part}"
        if room_view.name2id(model, J, j) < 0:
            continue
        if kind == "sash":
            out.append((dict(name=f"{name}_{part}", type="Latch", bind=dict(door=j)), [j]))
        else:
            stops, labels, torque = WINDOW_DETENTS[kind]
            out.append((dict(name=f"{name}_{part}", type="StopDetent", bind=dict(joint=j, spring=j, damping=j),
                             params=dict(stops=list(stops), labels=list(labels), torque=torque)), [j]))
    return out


# Binding table (P is the asset's prefix in the scene)
# The wheelchair's push-to-lock brake is a real toggle: the lever drives a shoe arm through a cam onto a sprung pad that presses on
# the tyre. Locked (lever at its 53 deg stop): the shoe arm angle (rad) and the pad compression (m) measured on a brake bench (the
# 2-D design gives 19.24 deg and 12.5 mm less the contacts' give).
WHEELCHAIR_BRAKE_LOCK = dict(shoearm=0.33325, shoe=0.01085)


def put_wheelchair_brake(model, data, lever_joint, locked):
    """Set one wheelchair brake locked or released the way a hand leaves it: the lever (`<P>_brake_<s>`) at its locked stop or at 0,
    and with it the shoe arm and the pad of the same side at their locked values (WHEELCHAIR_BRAKE_LOCK) or at 0; velocities 0.
    Writing only the lever does not lock: the shoe arm then starts on its open stop with the cam inside its face, the contact throws
    it back to the far side, and the chair rolls freely (1.2 m under a 30 N pull for 2 s in the S01 room). Joint values are absolute
    angles and lengths, so this works whatever the model's qpos0 is. Returns the lever's new value."""
    P, s = lever_joint.rsplit("_brake_", 1)
    j = model.joint(lever_joint)
    lever = float(j.range[1]) if locked else 0.0
    for name, v in ((lever_joint, lever), (f"{P}_shoearm_{s}", WHEELCHAIR_BRAKE_LOCK["shoearm"] if locked else 0.0),
                    (f"{P}_shoe_{s}", WHEELCHAIR_BRAKE_LOCK["shoe"] if locked else 0.0)):
        jj = model.joint(name)
        data.qpos[jj.qposadr[0]] = v
        data.qvel[jj.dofadr[0]] = 0.0
    return lever


def wheelchair_brake_levers(sim):
    """{lever joint name: WheelchairState behaviour name} for every wheelchair bound in this world (its brake_l / brake_r inputs)."""
    out = {}
    for n, b in sim.behaviors.items():
        if type(b).__name__ == "WheelchairState":
            for k in ("brake_l", "brake_r"):
                out[b._bind[k]] = n
    return out


def bindings_wheelchair(P="wheelchair", cushion="wheelchair_cushion", name="wheelchair", transfer_side="either"):
    b = {k: f"{P}_{k}" for k in ("brake_l", "brake_r", "arm_l", "arm_r", "hanger_l", "hanger_r", "plate_l", "plate_r", "antitip_l", "antitip_r", "fold", "wheel_l", "wheel_r")}
    b["frame"] = f"{P}_frame_r"
    if cushion:
        b["cushion"] = f"{cushion}_cushion"
    return [dict(name=name, type="WheelchairState", bind=b, params=dict(transfer_side=transfer_side))] + [
        dict(name=f"{name}_antitip_{s}_lock", type="PinLock", bind=dict(part=f"{P}_antitip_{s}", pin=f"{P}_latch_antitip_{s}",
                                                                         part_range=f"{P}_antitip_{s}")) for s in "lr"]


# Templates of bindings and constraints
def blister_equality(card, pills, kind="a", solref=None):
    """Welds between a blister card and its 10 pills. card: the card's prefix in the scene; pills: the prefixes of the 10 pills (by cell
    index). A pill's body name is '<prefix>_pill'."""
    return "".join(f'<weld name="{card}_w{i}" body1="{card}_card" body2="{pp}_pill"{f' solref="{solref}"' if solref else ""} solimp="0.99 0.999 0.001 0.5 2"/>' for i, pp in enumerate(pills))


def dispenser_equality(asset, P, n=None):
    """Equality constraints of a dispenser (one weld per physical sheet). P is the dispenser's prefix; the sheets' prefixes must be
    <P>_s0 …. Without n, the sheet count defined in the asset is used."""
    d = _meta(asset)["dispenser"]
    return "".join(f'<weld name="{P}_hold{i}" body1="{P}_{d["root"]}" body2="{P}_s{i}_sheet" relpose="0 0 {d["slot_z"]:.5f} 1 0 0 0" '
                   'solref="0.005 1" solimp="0.99 0.999 0.001 0.5 2"/>' for i in range(n or d["pool"]))


def fill_initial(world, init):
    """Add the initial liquid returned by bindings_commode to the liquid field (with its kind)."""
    lq = world.fields["liquid"]
    for it in init:
        if it["liters"] > 0:
            lq.add(it["container"], it["liters"], it["temp_c"], kind=it["kind"])


def set_folded_start(model, data, prefix="walker"):
    """Put the fold angle and the retracted pin into the task's starting state. Normal operation goes through real contact."""
    for side, degrees in WALKER_FOLDED_DEGREES.items():
        for suffix, value in (("fold", math.radians(degrees)), ("fold_lock", WALKER_LOCK_PIN_TRAVEL_M)):
            joint = model.joint(f"{prefix}_{side}_{suffix}")
            data.qpos[model.jnt_qposadr[joint.id]] = value
            data.qvel[model.jnt_dofadr[joint.id]] = 0


def tune_keys(rows, force=4.5, keep=("pull",)):
    """Read-only SpringReturnButtons (bind only `joint`, the asset's own key spring) pressed at 0.5-2 N on most assets
    (TV remotes 0.5-1 N; rule 2-5 N). This gives each such row the return spring, damping and friction outputs on its own joint with a
    full press of `force` (counted pressed at 60 % travel, ~2.7 N at 4.5 N). Rows whose name contains a `keep` word (pull cords) are
    left reading the asset. Returns rows (changed in place)."""
    for b in rows:
        if b.get("type") != "SpringReturnButton" or set(b.get("bind", {})) != {"joint"} or any(k in b.get("name", "") for k in keep):
            continue
        j = b["bind"]["joint"]
        b["bind"].update(spring=j, damping=j, frictionloss=j)
        b.setdefault("params", {})["force"] = force
    return rows
