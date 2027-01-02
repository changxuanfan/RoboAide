"""Mechanical for physical devices."""

import math

import mujoco
import numpy as np

from robocare.physics.materials import HAND_REACH, ROLES

from ..core import (
    Behavior,
    BindingError,
    In,
    Obs,
    Out,
    _frac,
    geometry_key,
    need_stable,
    register,
    travel,
)
from .constants import TWO_PI, WALKER_LOCK_OPEN_TOL_DEG, WALKER_LOCK_PIN_SEATED_M


def _angle(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b))))))


class _Attach(Behavior):
    """Shared by DetachableLid and Hanging: a weld constraint joins the "item" and the "seat"; it breaks by constraint force, and joins
    again when the item's frame comes back close to the seat's frame."""

    every_s = 0.004
    outputs = dict(
        weld=Out("equality_active", "weld constraint joining item and seat"),
        capture=Out(
            "equality_capture",
            "the same weld: on re-joining, locks the relative pose of that moment so nothing jumps",
            required=False,
        ),
    )

    def _setup(self, info, item, seats):
        e = info["force"]
        if (
            info[item].get("body") == e["body1"] and e["body1"] != e["body2"]
        ):  # the constraint force port gives the force on body2, so the item must be body2
            raise BindingError(
                f"behaviour {self.name} ({type(self).__name__}): constraint {e['name']!r} must be written body1=seat/hook side, body2=item; "
                f'now the item {e["body1"]!r} is body1 (in S01 too, only "world first" is stable)'
            )
        self.keys = list(seats) if isinstance(seats, dict) else list(range(len(seats)))
        self.seat_info = [seats[k] for k in self.keys]
        self.rel = None
        if (
            e["active"] and len(self.keys) == 1
        ):  # joined from the start: seat and item frames need not coincide, use the current relative position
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
            if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] < tol * tol and (
                tol_deg >= 180 or _angle(Ri[:, 2], Rs[:, 2]) < tol_deg
            ):
                return i
        return None

    def _dist(self, item, seats):
        pi = item[0]
        return min(float(np.linalg.norm(pi - (ps if self.rel is None else ps + Rs @ self.rel))) for ps, Rs in seats)


@register
class BistableRocker(Behavior):
    """Rocker switch with two stable positions. The spring's equilibrium sits on the limit of the current side; once the rocker is pushed
    past the middle the equilibrium moves to the other side and the rocker snaps to the end."""

    bind_defaults = dict(
        frictionloss="spring"
    )  # it owns the joint's spring, so it owns its dry friction too: a fitted joint friction comparable to the
    # spring torque would hold the joint anywhere (oxygen concentrator rocker: 0.018 N·m friction vs 0.018 N·m snap)
    contract = "The asset needs a rocker joint with limits; the two limits are the two stable positions."
    inputs = dict(joint=In("joint_pos", "rocker joint"), t=In("time"))
    outputs = dict(
        spring=Out("joint_spring", "bistable spring, bound to the same joint"),
        damping=Out("joint_damping", "overrides the joint damping, bound to the same joint", required=False),
        frictionloss=Out(
            "joint_frictionloss", "overrides the joint dry friction, bound to the same joint", required=False
        ),
    )
    params = dict(
        torque=(
            0.05,
            "N·m or N",
            'largest torque to overcome to push past the middle; "band": the middle of the press band times the '
            "hand's lever on a hinge (band x HAND_REACH x the rocker's reach)",
        ),
        role=(
            "rocker",
            "",
            "the joint's force role (materials.ROLES): its band in N is checked at the hand's lever on a hinge, a band "
            "in N m against the torque itself; outside it is a binding error (a lock lever is 'lever', a twist head 'knob')",
        ),
        over=(
            0.0,
            "",
            "how far the equilibrium lies beyond the limit, as a fraction of half the travel. Above 0 there is a holding "
            "torque torque·over/(1+over) at the limit, but a light rocker sinks into the soft limit, so the default is 0",
        ),
        on_side=("hi", "", "which end counts as on: hi / lo"),
        hyst=(0.1, "", "hysteresis of the side change as a fraction of half the travel"),
        initial=(
            "auto",
            "",
            "initial state: auto (from the side the joint is on now) / on / off (the spring pulls the rocker to that side)",
        ),
        snap_s=(
            0.03,
            "s",
            "nominal snap time. Bound damping starts at torque·snap_s / full travel and rises near the stops",
        ),
    )
    observables = dict(
        on=Obs("bool", "", 'whether the switch is on the "on" side'),
        toggle_count=Obs("int", "times", "total number of side changes"),
        last_toggle_time=Obs("float", "s", "simulation time of the latest side change, -1 if none"),
    )

    idle_inputs = ("joint", "t")
    idle_output = "damping"

    def _idle(self):
        return self.s["_armed"] and all(
            type(x) in (int, float) for x in (self.mid, self.half, self.base_damping, self.stop_damping)
        )

    def setup(self, info):
        j, p = info["joint"], self.p
        travel(j, "lo", self.name)
        lo, hi = j["range"]
        self.mid, self.half = (lo + hi) / 2, (hi - lo) / 2
        if p["role"] not in ROLES or "band" not in ROLES[p["role"]]:
            raise BindingError(
                f"behaviour {self.name} (BistableRocker): role {p['role']!r} has no force band in materials.ROLES"
            )
        b_lo, b_hi, unit = ROLES[p["role"]]["band"]
        lever = HAND_REACH * j["reach"] if j.get("reach") and unit == "N" else (1.0 if unit != "N" else None)
        if p["torque"] == "band":
            if not lever:
                raise BindingError(f"behaviour {self.name} (BistableRocker): torque 'band' needs a hinge with a reach")
            p["torque"] = (b_lo + b_hi) / 2 * lever
        if lever and not b_lo <= p["torque"] / lever <= b_hi:
            raise BindingError(
                f"behaviour {self.name} (BistableRocker): torque {p['torque']} needs {p['torque'] / lever:.3g} {unit} at the hand's "
                f"lever ({lever * 1000:.1f} mm), outside the {p['role']} band {b_lo}-{b_hi} {unit}; use torque 'band' or the joint's role"
            )
        self.k = p["torque"] / ((1 + p["over"]) * self.half)
        if p["initial"] not in ("auto", "on", "off"):
            raise BindingError(f"behaviour {self.name} (BistableRocker): initial must be auto / on / off")
        self.hi = j["pos"] > self.mid if p["initial"] == "auto" else (p["initial"] == "on") == (p["on_side"] == "hi")
        # When an initial state is given and the rocker is not on that side now, wait for the spring to pull it over first (no side
        # change counts while _armed is false)
        self.s.update(
            on=self.hi == (p["on_side"] == "hi"),
            toggle_count=0,
            last_toggle_time=-1.0,
            _hi=self.hi,
            _armed=self.hi == (j["pos"] > self.mid),
        )
        c = max(p["torque"] * p["snap_s"] / (2 * self.half), 2 * self.k * info["dt"])
        need_stable(
            f"behaviour {self.name} (BistableRocker)", j, self.k, info["dt"], c if "damping" in self._bind else None
        )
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


@register
class CoupledJoints(Behavior):
    """Coupling of two joints.
    follow: a spring pulls the follower joint to "leader travel fraction × follower travel" (pedal -> bin lid). One way: the follower
    does not push back on the leader.
    release: when the leader joint (a lever) passes threshold_frac, the position actuator holding the follower joint follows the joint
    (i.e. lets go); on release it locks at the position of that moment (lever -> height unlock)."""

    contract = (
        "follow: leader and follower joints, both with limits. release: a lever joint with limits, and a position actuator on "
        "the follower joint (the kind S.hold adds)."
    )
    inputs = dict(
        leader=In("joint_pos", "leader joint (pedal, lever)"),
        follower=In("joint_pos", "follower joint (bin lid, lift column)"),
    )
    outputs = dict(
        follower_spring=Out("joint_spring", "required in follow mode: bind the follower joint", required=False),
        follower_actuator=Out(
            "actuator_target", "required in release mode: position actuator holding the follower joint", required=False
        ),
    )
    params = dict(
        mode=("follow", "", "follow or release"),
        deadband_frac=(0.1, "", "follow: this first part of the leader's travel does not move the follower"),
        stiffness=(20.0, "N·m/rad or N/m", "follow: stiffness of the spring pulling the follower"),
        threshold_frac=(0.5, "", "release: beyond this fraction of travel counts as released"),
    )
    observables = dict(
        leader_frac=Obs("float", "", "leader joint travel fraction 0–1"),
        engaged=Obs("bool", "", "follow: the follower is lifted; release: released"),
        follower_target=Obs("float", "rad or m", "position the follower joint is pulled to / locked at now"),
    )

    def setup(self, info):
        p = self.p
        need = {"follow": "follower_spring", "release": "follower_actuator"}.get(p["mode"])
        if need is None or need not in self._bind:
            raise BindingError(
                f"behaviour {self.name} (CoupledJoints): mode={p['mode']!r} needs a bound output {need!r}"
            )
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
            # Numerical creep of a dial can otherwise restart the sleep
            # countdown of an entire loaded cabinet on every tick. Compare
            # with the last commanded target so real slow travel accumulates.
            # Keep endpoints exact. Bound the omitted load as well as travel.
            delta = abs(tgt - s["follower_target"])
            if delta and (
                fr in (0.0, 1.0) or delta > 1e-9 * abs(self.f1 - self.f0) or delta * abs(p["stiffness"]) > 1e-8
            ):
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
    params = dict(
        zones=(
            {},
            "",
            "{zone: daylight factor (indoor/outdoor illuminance) of the part of the window this panel covers}",
        ),
        closed=("auto", "", "closed position: auto / lo / hi / a number"),
    )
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

    contract = (
        "The lid is a separate body with a freejoint; the scene has a weld constraint joining container and lid. Frame lid (on the "
        "lid) and frame seat (on the container mouth) should coincide with z axes aligned when the lid is on; if the asset lacks these "
        "frames, the two body names can be bound directly (using the relative position at binding)."
    )
    inputs = dict(
        force=In("constraint_force", "weld constraint"),
        lid=In("frame_pose", "frame lid on the lid (or the lid body)"),
        seat=In("frame_pose", "frame seat on the container mouth (or the container body)"),
    )
    # While attached, release depends only on the weld force. Read fresh
    # geometry when the next update starts detached, including after restore.
    _read_if = dict.fromkeys(("lid", "seat"), ((), lambda b, inp: not b.s["attached"]))
    params = dict(
        release_force=(4.0, "N", "detaches when the constraint force exceeds this (must exceed the lid's weight)"),
        tol=(0.008, "m", "position tolerance when put back"),
        tol_deg=(15.0, "°", "tilt tolerance when put back"),
        rearm=(0.02, "m", "after detaching, it must be taken this far away before it can lock again"),
        hold_s=(0.02, "s", "the threshold must be exceeded this long to detach"),
        max_speed=(0.15, "m/s", "the lid must move slower than this when put back"),
    )
    observables = dict(
        attached=Obs("bool", "", "whether the lid is on the container"),
        detach_count=Obs("int", "times", "total removals"),
        attach_count=Obs("int", "times", "total times put back"),
    )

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
    inputs = dict(
        joint=In("joint_pos", "indexing rotary joint"),
        vel=In(
            "joint_vel", "the same joint (only when given is the speed condition of settled checked)", required=False
        ),
    )
    params = dict(
        count=(7, "detents", "detents per turn"),
        offset=(0.0, "°", "angle of detent 0"),
        labels=([], "", "name of each detent (e.g. Mon…Sun); the index is used if not given"),
        tol=(4.0, "°", 'how close to a detent centre counts as "in position"'),
        sign=(1, "", "whether the detent index increases (1) or decreases (-1) when the joint turns positive"),
    )
    observables = dict(
        index=Obs("int", "", "index of the nearest detent 0…count-1"),
        label=Obs("str", "", "name of this detent"),
        error_deg=Obs("float", "°", "deviation from this detent's centre"),
        seated=Obs("bool", "", "whether in position (deviation below tol, and with vel given, speed below 0.05 rad/s)"),
        clicks=Obs("int", "times", "total number of detent changes"),
        angle_deg=Obs("float", "°", "joint angle"),
    )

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
class Hanging(_Attach):
    """Something hanging on hooks, held by a breakable constraint. A hook can only hold up: when the constraint has to pull the item
    down (someone lifts it) by more than lift_force, or the total constraint force exceeds break_force (yanked), it comes off.
    Bringing the item's loop frame to any hook frame (within tolerance) hangs it again, locked at the pose of that moment."""

    contract = (
        "The item is a body with a freejoint; the scene has a weld constraint (written body1=body carrying the hook or world, "
        "body2=item). Frame loop is on the item's hanging loop, hook on the hook; to hang on several hooks, all of them must be on "
        "the constraint's body1, and capture must be bound."
    )
    inputs = dict(
        force=In("constraint_force", "weld constraint"),
        loop=In("frame_pose", "frame loop on the item's hanging loop (or the item body)"),
        hooks=In("frame_pose", "hook frames (one or more)", many=True),
    )
    # While attached, release depends only on the weld force. Read fresh
    # geometry when the next update starts detached, including after restore.
    _read_if = dict.fromkeys(("loop", "hooks"), ((), lambda b, inp: not b.s["hanging"]))
    params = dict(
        lift_force=(0.5, "N", "comes off when the constraint pulls the item down harder than this (lifted)"),
        break_force=(25.0, "N", "comes off when the total constraint force exceeds this (yanked off)"),
        tol=(0.015, "m", "distance tolerance between loop and hook when hung back"),
        rearm=(0.04, "m", "after coming off, it must be taken this far away before it can hang again"),
        hold_s=(0.02, "s", "the threshold must be exceeded this long to come off"),
        max_speed=(0.15, "m/s", "the item must move slower than this when hung back"),
    )
    observables = dict(
        hanging=Obs("bool", "", "whether it hangs"),
        hook=Obs("str", "", "hook it hangs on (key or index in the binding), empty if not hanging"),
        release_count=Obs("int", "times", "total removals"),
        hang_count=Obs("int", "times", "total times hung back"),
    )

    def setup(self, info):
        on = self._setup(info, "loop", info["hooks"])
        if len(self.keys) > 1 and "capture" not in self._bind:
            raise BindingError(
                f"behaviour {self.name} (Hanging): with several hooks bound, capture (the same weld constraint) must be bound too, "
                f"otherwise hanging it back pulls it to the original hook"
            )
        self.s.update(
            hanging=on,
            hook=str(self.keys[0]) if on else "",
            release_count=0,
            hang_count=0,
            _over=0.0,
            _away=False,
            _grace=0.0,
            _last=None,
        )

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
class Latch(Behavior):
    """Door latch / magnetic catch / door closer.
    Bolt (handles and door_range bound): when the door is shut and the handles are released, the door's limits are narrowed to the
    closed position and it cannot be pushed open; it opens only when a handle is pressed beyond release_angle.
    Magnetic catch (magnet_torque > 0, door_spring bound): within magnet_range a spring pulls the door back to closed; the largest
    holding torque is magnet_torque, and pulled past it, it lets go.
    Door closer (closer_torque > 0, door_force bound): while the door is open there is a constant closing torque."""

    contract = (
        "The asset needs a door (or cabinet door, drawer) joint; with a bolt also handle joints (one each inside and outside is "
        "fine). The closed position defaults to the limit nearest qpos0."
    )
    inputs = dict(
        door=In("joint_pos", "door joint"),
        handles=In(
            "joint_pos", "handle joints (one or more; any pressed releases the bolt)", required=False, many=True
        ),
        lock=In("observable", "deadlock state (bool); when true the handles do nothing", required=False),
    )
    outputs = dict(
        door_range=Out("joint_range", "door limits, bound to the door joint (required with a bolt)", required=False),
        door_spring=Out("joint_spring", "spring of the magnetic catch, bound to the door joint", required=False),
        door_force=Out("joint_force", "door closer torque, bound to the door joint", required=False),
    )
    params = dict(
        release_angle=(0.44, "rad", "pressing a handle beyond this angle retracts the bolt (about 25°)"),
        tol=(0.012, "rad or m", "the door counts as shut only this close to the closed position"),
        play=(0.004, "rad or m", "play left when locked"),
        magnet_torque=(0.0, "N·m or N", "largest holding torque of the magnetic catch, 0 means none"),
        magnet_range=(0.02, "rad or m", "range in which the magnetic catch acts"),
        closer_torque=(0.0, "N·m or N", "closing torque of the door closer, 0 means none"),
        open_tol=(0.05, "rad or m", 'opened this far counts as "open"'),
        closed=("auto", "", "closed position: auto / lo / hi / a number"),
    )
    observables = dict(
        latched=Obs("bool", "", "whether held by the bolt or the magnetic catch"),
        open=Obs("bool", "", "whether the door is open (beyond open_tol)"),
        open_frac=Obs("float", "", "opening as a fraction of full travel"),
        handle_down=Obs("bool", "", "whether a handle is pressed"),
        open_count=Obs("int", "times", "total changes from closed to open"),
    )

    idle_inputs = ("door",)

    def _idle(self):
        return not self.bolt and all(
            type(x) in (bool, int, float) for x in (self.bolt, self.closed, self.far, self.dir)
        )

    def setup(self, info):
        j, p = info["door"], self.p
        self.closed, self.far = travel(j, p["closed"], self.name)
        self.dir = 1.0 if self.far > self.closed else -1.0
        self.h0 = [h["qpos0"] for h in info.get("handles", [])] if isinstance(info.get("handles", []), list) else None
        if self.h0 is None:
            raise BindingError(f"behaviour {self.name} (Latch): handles must be a list of joint names")
        self.bolt = bool(self.h0) and "door_range" in self._bind
        if self.h0 and not self.bolt:
            raise BindingError(
                f"behaviour {self.name} (Latch): with handles bound, door_range (door joint) must be bound too, otherwise the door cannot be locked"
            )
        lo, hi = j["range"]
        self.locked_range = (lo, self.closed + p["play"]) if self.dir > 0 else (self.closed - p["play"], hi)
        x = (j["pos"] - self.closed) * self.dir
        if p["magnet_torque"] > 0:
            if "door_spring" not in self._bind:
                raise BindingError(
                    f"behaviour {self.name} (Latch): magnet_torque > 0 needs door_spring (door joint) bound"
                )
            need_stable(f"behaviour {self.name} (Latch)", j, p["magnet_torque"] / p["magnet_range"], info["dt"])
        if p["closer_torque"] > 0 and "door_force" not in self._bind:
            raise BindingError(f"behaviour {self.name} (Latch): closer_torque > 0 needs door_force (door joint) bound")
        latched = x < p["tol"] and (self.bolt or p["magnet_torque"] > 0)
        self.s.update(
            latched=latched,
            open=x > p["open_tol"],
            open_frac=x / abs(self.far - self.closed),
            handle_down=False,
            open_count=0,
            _mag=False,
        )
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


@register
class OneWayDrive(Behavior):
    """One-way drive (pedal spin-dryer bucket, ratchet crank of a manual bed, lifebuoy reel): the input drives the output when turning
    forward; when the input stops or turns back, the output coasts on by inertia.
    In the asset the angle of "output relative to input" is a separate joint, clutch; at the moment it starts to go back, this behaviour
    moves its lower limit to the tooth just passed (one tooth is 360°/teeth, leaving backlash of return), and from then on the drive is
    MuJoCo's own joint limit (solved implicitly, hard). While the relative angle keeps growing (freewheeling) nothing is written, so
    with body sleep on it does not keep waking things."""

    every_s = 0.0
    contract = (
        "Needed: a clutch joint (angle of output relative to input, positive = output ahead; give it a very large travel in the "
        "asset, e.g. -1°…1e9°) and the output's own joint to the frame (for the speed). Optional: a pedal/crank joint (with limits, "
        "to count complete strokes). How the input is coupled to the pedal (gear ratio) is an equality constraint in the asset, not "
        "this behaviour's business."
    )
    inputs = dict(
        clutch=In("joint_pos", "joint of the output relative to the input"),
        output=In("joint_vel", "joint of the output (basket) to the frame"),
        pedal=In("joint_pos", "pedal joint", required=False),
        t=In("time"),
    )
    outputs = dict(limit=Out("joint_range", "limits of the clutch joint, bound to the same joint"))
    params = dict(
        teeth=(24, "teeth/turn", "number of ratchet teeth"),
        backlash=(0.5, "°", "return play on a tooth when engaged"),
        press_frac=(0.8, "", "pedal travel fraction above this counts as one full stroke"),
        release_frac=(0.25, "", "below this counts as released"),
        spin_rpm=(60.0, "rpm", "output faster than this counts as spinning"),
        stop_rpm=(3.0, "rpm", "below this counts as stopped"),
    )
    observables = dict(
        rpm=Obs("float", "rpm", "current speed of the output (basket), positive forward"),
        peak_rpm=Obs("float", "rpm", "highest speed seen"),
        spinning=Obs("bool", "", "speed above spin_rpm"),
        revs=Obs("float", "turns", "total forward turns of the output"),
        pedal_frac=Obs("float", "", "current pedal travel fraction 0–1"),
        pedal_count=Obs("int", "times", "number of full strokes"),
        engaged=Obs("bool", "", "the ratchet is engaged now (the input is driving the output)"),
        clicks=Obs("int", "times", "total teeth passed by the ratchet (clicks while freewheeling)"),
        coast_s=Obs(
            "float",
            "s",
            "time from the latest pedal release to the basket stopping; while still turning, the time so far; 0 if never pedalled",
        ),
        last_release_rpm=Obs("float", "rpm", "speed at the moment of the latest pedal release"),
    )

    def setup(self, info):
        j = info["clutch"]
        if j["type"] != "hinge":
            raise BindingError(f"behaviour {self.name} (OneWayDrive): clutch joint {j['name']!r} must be a hinge joint")
        self.pitch = TWO_PI / float(self.p["teeth"])
        self.back = math.radians(self.p["backlash"])
        self.q0 = float(j["pos"])
        self.pd = travel(info["pedal"], "auto", self.name) if "pedal" in info else None
        self.s.update(
            rpm=0.0,
            peak_rpm=0.0,
            spinning=False,
            revs=0.0,
            pedal_frac=0.0,
            pedal_count=0,
            engaged=False,
            clicks=0,
            coast_s=0.0,
            last_release_rpm=0.0,
            _tooth=0,
            _lo=self.q0 - self.back,
            _prev=self.q0,
            _down=False,
            _coast=False,
            _t0=0.0,
        )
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
        if q < s["_prev"] - 1e-9:  # relative angle starts going back: the pawl drops into the tooth just passed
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


@register
class PinLatch(Behavior):
    """Spring-pin telescopic tube (cane, walker legs, bath chair legs). The pin in its hole is real contact; this only reads the state:
    pin out with the telescopic joint at a hole position counts as locked, and the step is published.
    With a locking collar bound, turning the collar beyond collar_tight raises the telescopic joint's dry friction to friction_tight
    (the clamping effect of the thread), and loosening restores it.
    With body bound it also publishes whether the whole thing is upright."""

    every_s = 0.004
    contract = (
        "Telescopic slide joint (0 is step 0, pitch per step); pin slide joint (0 is out, towards the other limit is pressed); "
        "optional locking collar hinge joint and root body."
    )
    inputs = dict(
        slide=In("joint_pos", "telescopic joint"),
        pin=In("joint_pos", "spring pin joint"),
        collar=In("joint_pos", "locking collar joint", required=False),
        body=In("body_pose", "root body (to judge upright)", required=False),
        t=In("time"),
    )
    outputs = dict(
        slide_friction=Out(
            "joint_frictionloss",
            "dry friction of the telescopic joint, bound to the same telescopic joint (only needed with a collar)",
            required=False,
        )
    )
    params = dict(
        pitch=(0.0254, "m", "hole spacing"),
        n_holes=(10, "", "number of holes"),
        tol=(
            0.002,
            "m",
            "this close to a hole position counts as at a step (the hole is 0.6 mm wider than the pin, and gives 1 mm more under load)",
        ),
        engaged_frac=(0.3, "", "pin travel fraction below this counts as out"),
        pressed_frac=(0.75, "", "pin travel fraction above this counts as pressed"),
        collar_tight=(3.5, "rad", "collar turned beyond this angle counts as tight (200°)"),
        friction_loose=(1.2, "N", "dry friction of the telescopic joint with the collar loose"),
        friction_tight=(60.0, "N", "the same with the collar tight"),
        upright_deg=(10.0, "°", "vertical axis within this of vertical counts as upright"),
        grip_height0=(0.0, "m", "height of the grip top above the floor at step 0 (only for reporting height_m)"),
    )
    observables = dict(
        height_idx=Obs("int", "", "step the pin is at 0…n-1; -1 when at no step (being adjusted, not engaged)"),
        pin_engaged=Obs("bool", "", "pin out and engaged in a hole"),
        pin_pressed=Obs("bool", "", "pin pressed"),
        height_m=Obs("float", "m", "height of the grip top (when upright)"),
        collar_tight=Obs("bool", "", "whether the locking collar is tight"),
        upright=Obs("bool", "", "whether upright"),
        tilt_deg=Obs("float", "°", "angle of the vertical axis from vertical"),
        adjust_count=Obs("int", "times", "number of step changes"),
        last_idx=Obs("int", "", "step it was most recently engaged at"),
    )

    watch = ("slide", "pin", "collar", "body")

    def setup(self, info):
        p = self.p
        # Step zero is the first hole. A room may reset qpos0 to an extended opening pose.
        self.pr = travel(info["pin"], "auto", self.name)
        if "collar" in info and "slide_friction" not in self._bind:
            raise BindingError(
                f"behaviour {self.name} (PinLatch): with collar bound, slide_friction (telescopic joint) must be bound too, otherwise tightening has no effect"
            )
        i = int(round(info["slide"]["pos"] / p["pitch"]))
        self.s.update(
            height_idx=i,
            pin_engaged=True,
            pin_pressed=False,
            height_m=p["grip_height0"] + i * p["pitch"],
            collar_tight=False,
            upright=True,
            tilt_deg=0.0,
            adjust_count=0,
            last_idx=i,
        )
        return dict(slide_friction=p["friction_loose"]) if "collar" in info else None

    def step(self, inp, dt):
        s, p = self.s, self.p
        x = inp["slide"]
        pf = _frac(inp["pin"], self.pr[0], self.pr[1])
        i = int(round(x / p["pitch"]))
        on = 0 <= i < p["n_holes"] and abs(x - i * p["pitch"]) < p["tol"]
        eng = on and pf < p["engaged_frac"]
        s.update(
            pin_engaged=eng,
            pin_pressed=pf > p["pressed_frac"],
            height_idx=i if eng else -1,
            height_m=p["grip_height0"] + x,
        )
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

    contract = (
        "The stopper is a separate body with a freejoint; the scene has a weld constraint (body1=container, body2=stopper). Frame lid "
        "(on the stopper) and seat (on the container mouth) coincide with z axes aligned when stoppered. The collision shapes of "
        "stopper and mouth need a 0.2–0.5 mm gap (otherwise constraint and contact push against each other, and the constraint force "
        "read is not the pulling force)."
    )
    inputs = dict(
        force=In("constraint_force", "weld constraint"),
        lid=In("frame_pose", "frame on the stopper"),
        seat=In("frame_pose", "frame on the container mouth"),
    )
    params = dict(
        release_force=(
            8.0,
            "N",
            "comes off when the constraint force exceeds this (a cork takes a few to a dozen or so newtons)",
        ),
        hold_s=(0.02, "s", "the threshold must be exceeded this long to come off"),
        tol=(0.010, "m", "stopper this close to the seat counts as in the mouth"),
        tol_deg=(15.0, "°", "tilt tolerance"),
        still_speed=(0.01, "m/s", "speed relative to the container below this counts as still"),
        settle_s=(0.3, "s", "still in the mouth this long, it is stoppered again"),
    )
    observables = dict(
        attached=Obs("bool", "", "whether the stopper is in tight (constraint on)"),
        seated=Obs("bool", "", "whether the stopper is in the mouth (tight or not)"),
        detach_count=Obs("int", "times", "total pull-outs"),
        attach_count=Obs("int", "times", "total times put back"),
    )

    def setup(self, info):
        on = self._setup(info, "lid", [info["seat"]])
        self.s.update(
            attached=on, seated=on, detach_count=0, attach_count=0, _over=0.0, _grace=0.0, _still=0.0, _lastrel=None
        )

    def refresh_seat(self, inp):
        """Read the seat and relative position without advancing timers or changing the weld."""
        s, p = self.s, self.p
        (pl, Rl), (ps, Rs) = inp["lid"], inp["seat"]
        key = (
            geometry_key(pl),
            geometry_key(Rl),
            geometry_key(ps),
            geometry_key(Rs),
            None if self.rel is None else geometry_key(self.rel),
        )
        last = getattr(self, "_seat_measurement", None)
        if last is None or last[0] != key:
            # stopper position in the seat frame (speed relative to the container, so carrying the flask does not matter)
            r = np.asarray(Rs).T @ (np.asarray(pl) - np.asarray(ps))
            if self.rel is not None:
                r = r - self.rel
            dist = float(np.linalg.norm(r))
            ang = math.degrees(
                math.acos(max(-1.0, min(1.0, float(np.dot(np.asarray(Rl)[:, 2], np.asarray(Rs)[:, 2])))))
            )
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

    contract = (
        "The asset needs a cabinet door joint with limits (hinge or slide). The closed position defaults to the limit nearest "
        "qpos0; the behaviour widens that limit by over so the door can be pressed in a little (door and cabinet are parent and child "
        "bodies that do not collide, so the few millimetres of pressing in are not stopped by the cabinet)."
    )
    inputs = dict(door=In("joint_pos", "door joint"))
    outputs = dict(
        door_range=Out(
            "joint_range", "door limits (the closed end widened by the overtravel), bound to the door joint"
        ),
        door_spring=Out("joint_spring", "spring of the push latch, bound to the door joint"),
    )
    params = dict(
        over=(
            0.012,
            "rad or m",
            "overtravel of the plunger: how far the door can be pressed in (0.012 rad is about 3.7 mm on a 0.3 m wide door)",
        ),
        trigger_frac=(0.8, "", "pressed beyond this fraction of the overtravel, it switches (latched ↔ released)"),
        rearm_frac=(
            0.35,
            "",
            "after a switch the door must come back within this fraction of the overtravel before the next press counts",
        ),
        push_torque=(
            1.2,
            "N·m or N",
            "torque to press a latched door to the end of the overtravel (about 4 N at the door edge, about 8 N in the middle)",
        ),
        hold_torque=(1.5, "N·m or N", "pulled hard outwards while latched, it lets go beyond this torque"),
        eject=(
            0.13,
            "rad or m",
            "how far the plunger pushes the door out (0.13 rad is a gap of about 4 cm on a 0.3 m wide door)",
        ),
        eject_torque=(
            0.30,
            "N·m or N",
            "torque of the plunger spring with the door at the closed position; closing must overcome it",
        ),
        tol=(0.006, "rad or m", "at the start, a door this close to the closed position counts as latched"),
        open_tol=(0.05, "rad or m", 'opened this far counts as "open"'),
        closed=("auto", "", "closed position: auto / lo / hi / a number"),
    )
    observables = dict(
        latched=Obs("bool", "", "whether latched"),
        open=Obs("bool", "", "whether the door is open (beyond open_tol)"),
        open_frac=Obs("float", "", "opening as a fraction of full travel"),
        pushed_in=Obs("float", "", "how much of the overtravel the door is pressed in (0–1)"),
        release_count=Obs("int", "times", "total press-opens"),
        open_count=Obs("int", "times", "total changes from closed to open"),
    )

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
        self.s.update(
            latched=latched,
            open=x > p["open_tol"],
            open_frac=x / abs(self.far - self.closed),
            pushed_in=max(0.0, -x / p["over"]),
            release_count=0,
            open_count=0,
            _armed=True,
            _spr=1 if latched else (2 if x < p["eject"] else 0),
        )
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
        inward = -x / p["over"]  # how much of the overtravel the door is pressed in
        s["pushed_in"] = min(max(inward, 0.0), 1.0)
        if not s["_armed"] and inward < p["rearm_frac"]:
            s["_armed"] = True
        mode = s["_spr"]
        if s["latched"]:
            if s["_armed"] and inward >= p["trigger_frac"]:  # pressed home: release, the plunger starts pushing out
                s["latched"], s["_armed"] = False, False
                s["release_count"] += 1
                mode = 2
            elif x * self.k_hold > p["hold_torque"]:  # pulled open by force
                s["latched"] = False
                mode = 2 if x < p["eject"] else 0
        else:
            if s["_armed"] and inward >= p["trigger_frac"]:  # door pushed home when closing: latch
                s["latched"], s["_armed"] = True, False
                mode = 1
            else:
                mode = 2 if x < p["eject"] else 0  # the plunger pushes the door only within its travel
        is_open = x > p["open_tol"]
        if is_open and not s["open"]:
            s["open_count"] += 1
        s["open"] = is_open
        s["open_frac"] = x / abs(self.far - self.closed)
        if mode != s["_spr"]:
            s["_spr"] = mode
            return dict(door_spring=self._spring(mode))
        return None


@register
class SealedCap(Behavior):
    """A cap never opened: the rotary friction starts tight (vacuum, tamper ring, seized thread); once turned past loosen from the
    tightened stop it becomes loose and an opening is logged (the "pop").
    After opening, turning it back near the stop (within retighten) counts as retightened and the friction returns to hand_tight (the
    torque of hand tightening, lower than the factory's). Only the dry friction of the rotary joint changes; how far it turns and whether
    it comes off is handled by another behaviour (ThreadedCap)."""

    every_s = 0.0
    contract = (
        "The cap's rotary joint (0 is the tightened stop, positive unscrews). Optional engaged: whether the cap is still on the bottle "
        "(engaged of ThreadedCap); once off, the friction is no longer changed."
    )
    inputs = dict(
        turn=In("joint_pos", "cap rotary joint"),
        engaged=In("observable", "whether the cap is still on the bottle", required=False),
        t=In("time"),
    )
    outputs = dict(
        friction=Out("joint_frictionloss", "dry friction of the cap rotary joint (bound to the same joint)"),
        damping=Out("joint_damping", "damping added while tight (bound to the same joint)", required=False),
        pop=Out("visible", "the moment of opening (for sound/cue)"),
    )
    params = dict(
        tight=(1.0, "N·m", "breakaway torque while sealed"),
        loose=(0.05, "N·m", "rotary friction once loosened"),
        hand_tight=(0.35, "N·m", "torque when retightened after opening"),
        loosen=(0.21, "rad", "turned this far counts as loosened (12°)"),
        tight_damping=(
            0.02,
            "N·m·s/rad",
            "a little damping added while tight (so the cap is not flung at the moment of opening); creep below "
            "the breakaway torque is held mainly by the equivalent inertia the asset adds to the rotary joint",
        ),
        retighten=(0.035, "rad", "back this close to the stop counts as retightened (2°)"),
        sealed=(True, "", "whether it starts never opened"),
    )
    observables = dict(
        sealed=Obs("bool", "", "whether never opened"),
        tight_now=Obs("bool", "", "whether tight now"),
        loosened=Obs("bool", "", "whether loosened now (also when not yet removed)"),
        turn_deg=Obs("float", "°", "angle the cap has turned from the tightened stop"),
        pop_time=Obs("float", "s", "time of opening, -1 if not opened"),
        loosen_count=Obs("int", "times", "number of changes from tight to loose"),
        friction_nm=Obs("float", "N·m", "current rotary friction"),
    )

    def setup(self, info):
        p = self.p
        self.q0 = info["turn"]["range"][0] if info["turn"]["limited"] else info["turn"]["qpos0"]
        f = p["tight"] if p["sealed"] else p["hand_tight"]
        self.s.update(
            sealed=bool(p["sealed"]),
            tight_now=True,
            loosened=False,
            turn_deg=0.0,
            pop_time=-1.0,
            loosen_count=0,
            friction_nm=f,
        )
        return dict(friction=f, pop=False, damping=p["tight_damping"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = inp["turn"] - self.q0
        s["turn_deg"] = math.degrees(a)
        if not bool(inp.get("engaged", True)):
            return None
        if s["tight_now"] and a > p["loosen"]:
            was_sealed = s["sealed"]
            s.update(
                tight_now=False, loosened=True, sealed=False, loosen_count=s["loosen_count"] + 1, friction_nm=p["loose"]
            )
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
    contract = (
        "The lid is a separate body with a freejoint, with only contact (no constraint) to the container. Frame lid (on the lid) and "
        "seat (on the container mouth) coincide with z axes aligned when the lid is on; if the object's description lacks these frames, "
        "the two body names can be bound directly (their origins must coincide when the lid is on)."
    )
    inputs = dict(
        lid=In("frame_pose", "frame lid on the lid"), seat=In("frame_pose", "frame seat on the container mouth")
    )
    params = dict(
        tol=(0.006, "m", "position tolerance when on"),
        tol_deg=(12.0, "°", "tilt tolerance when on"),
        off=(
            0.02,
            "m",
            "counts as removed only this far from the seat (hysteresis, so it does not flicker at the boundary)",
        ),
    )
    observables = dict(
        seated=Obs("bool", "", "whether the lid sits on the container mouth"),
        distance=Obs("float", "m", "distance of the lid from the seat"),
        remove_count=Obs("int", "times", "total removals"),
        replace_count=Obs("int", "times", "total times put back"),
    )

    watch = ("lid", "seat")

    def _settings(self):
        return self.p["tol"], self.p["tol_deg"], self.p["off"], self.s["seated"], self.s["distance"]

    def _active(self):
        return self._settings() != self._last_settings

    def _measure(self, lid, seat):
        (pl, Rl), (ps, Rs) = lid, seat
        dist = float(np.linalg.norm(np.asarray(pl) - np.asarray(ps)))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(np.asarray(Rl)[:, 2], np.asarray(Rs)[:, 2]))))))
        return dist, ang

    def setup(self, info):
        dist, ang = self._measure((info["lid"]["pos"], info["lid"]["mat"]), (info["seat"]["pos"], info["seat"]["mat"]))
        self.s.update(
            seated=dist < self.p["tol"] and ang < self.p["tol_deg"], distance=dist, remove_count=0, replace_count=0
        )
        self._last_settings = self._settings()

    def step(self, inp, dt):
        s, p = self.s, self.p
        dist, ang = self._measure(inp["lid"], inp["seat"])
        s["distance"] = dist
        if s["seated"]:
            if dist > p["off"] or ang > 3 * p["tol_deg"]:
                s.update(seated=False, remove_count=s["remove_count"] + 1)
        elif dist < p["tol"] and ang < p["tol_deg"]:
            s.update(seated=True, replace_count=s["replace_count"] + 1)
        self._last_settings = self._settings()
        return None


@register
class SpringReturnButton(Behavior):
    """Spring-return button: springs back when released; a press past press_frac of the travel counts once, and only back within
    release_frac counts as released (hysteresis)."""

    bind_defaults = dict(
        frictionloss="spring"
    )  # it owns the joint's spring, so it owns its dry friction too: a fitted joint friction comparable to the
    # spring torque would hold the joint anywhere (oxygen concentrator rocker: 0.018 N·m friction vs 0.018 N·m snap)
    contract = (
        "The asset needs a button joint with limits (slide or small-angle hinge). The rest position defaults to qpos0; pressing "
        "goes towards the farther end."
    )
    inputs = dict(joint=In("joint_pos", "button joint"), t=In("time"))
    outputs = dict(
        spring=Out("joint_spring", "return spring, bound to the same joint", required=False),
        damping=Out(
            "joint_damping",
            "overrides the joint damping (when the original is too large to spring back), bound to the same joint",
            required=False,
        ),
        frictionloss=Out(
            "joint_frictionloss", "overrides the joint dry friction, bound to the same joint", required=False
        ),
    )
    params = dict(
        force=(2.5, "N or N·m", "force to press fully (torque for a hinge joint)"),
        preload=(
            0.0,
            "",
            "preload at rest as a fraction of force. A light part pressed against a limit sinks into it (MuJoCo limits are "
            "soft), so there is no preload by default",
        ),
        press_frac=(0.6, "", "travel fraction above this counts as pressed"),
        release_frac=(0.3, "", "travel fraction below this counts as released"),
        rest=("auto", "", "rest position: auto / lo / hi / a number"),
        zeta=(1.0, "", "damping ratio (only with the damping output bound)"),
    )
    observables = dict(
        pressed=Obs("bool", "", "whether pressed now"),
        press_count=Obs("int", "times", "total presses"),
        last_press_time=Obs("float", "s", "simulation time of the latest press, -1 if never pressed"),
        held_s=Obs("float", "s", "how long the current press has been held"),
        travel_frac=Obs("float", "", "current travel fraction 0–1"),
    )

    # The consumer owns and checkpoints its short queue. No per-tick polling.
    _press_sinks = ()

    idle_inputs = ("joint", "t")

    def _idle(self):
        return not self.s["pressed"] and type(self.rest) in (int, float) and type(self.end) in (int, float)

    def setup(self, info):
        p = self.p
        self.rest, self.end = travel(info["joint"], p["rest"], self.name)
        span = abs(self.end - self.rest)
        k = p["force"] * (1 - p["preload"]) / span
        ref = (
            self.rest - (self.end - self.rest) / span * p["preload"] * p["force"] / k
        )  # without preload the equilibrium is the rest position
        self.s.update(pressed=False, press_count=0, last_press_time=-1.0, held_s=0.0, travel_frac=0.0)
        if "spring" not in self._bind:  # the asset has its own return spring: only read the state
            return None
        c = max(2 * p["zeta"] * math.sqrt(k * info["joint"]["inertia"]), 2 * k * info["dt"])
        need_stable(
            f"behaviour {self.name} (SpringReturnButton)",
            info["joint"],
            k,
            info["dt"],
            c if "damping" in self._bind else None,
        )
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
            for state, key in self._press_sinks:
                state.setdefault("_press_order", []).append((key, s["press_count"]))


# Knob detents
@register
class StopDetent(Behavior):
    """Detents of a knob (or lever): a number of stops; a spring pulls the joint to the nearest stop; past the midpoint between two
    neighbouring stops the equilibrium moves to the next stop and the joint falls into it.
    The spring stiffness follows from "torque needed past the midpoint": k = torque ÷ (half the smallest stop spacing). There is no pawl
    contact (a real pawl jitters and jams)."""

    bind_defaults = dict(
        frictionloss="spring"
    )  # it owns the joint's spring, so it owns its dry friction too: a fitted joint friction comparable to the
    # spring torque would hold the joint anywhere (oxygen concentrator rocker: 0.018 N·m friction vs 0.018 N·m snap)
    contract = (
        "A hinge or slide joint with limits; the stops are given in parameter stops (in the joint's own unit, rad or m) and must lie "
        "within the travel. The joint damping must be able to hold this spring (setup checks it)."
    )
    inputs = dict(joint=In("joint_pos", "knob joint"), t=In("time"))
    outputs = dict(
        spring=Out("joint_spring", "detent spring, bound to the same joint"),
        damping=Out(
            "joint_damping",
            "overrides the joint damping (zeta times critical damping), bound to the same joint",
            required=False,
        ),
        frictionloss=Out(
            "joint_frictionloss",
            "overrides the joint dry friction (1% of torque: the detent, not friction, gives the "
            "feel; a role band's friction would hold the knob between stops), bound to the same joint",
            required=False,
        ),
    )
    params = dict(
        stops=([0.0], "rad or m", "position of each stop, ascending"),
        labels=([], "", "name of each stop (optional)"),
        torque=(0.04, "N·m or N", "largest torque to overcome at the midpoint between two stops"),
        hyst=(0.04, "", "hysteresis of the stop change as a fraction of the stop spacing"),
        settle_tol=(0.12, "", "this close to a stop (as a fraction of the spacing) counts as settled"),
        zeta=(0.7, "", "damping ratio with damping bound"),
    )
    observables = dict(
        index=Obs("int", "", "current stop (counting from 0)"),
        label=Obs("str", "", "name of this stop, empty if not given"),
        settled=Obs("bool", "", "whether the knob has settled at a stop (not resting between two)"),
        change_count=Obs("int", "times", "total stop changes"),
        last_change_time=Obs("float", "s", "simulation time of the latest stop change, -1 if none"),
    )

    def setup(self, info):
        j, p = info["joint"], self.p
        st = [float(x) for x in p["stops"]]
        if len(st) < 2 or any(b <= a for a, b in zip(st[:-1], st[1:])):
            raise BindingError(
                f"behaviour {self.name} (StopDetent): stops needs at least two stops in ascending order, got {p['stops']}"
            )
        lo, hi = j["range"]
        if not j["limited"] or st[0] < lo - 1e-6 or st[-1] > hi + 1e-6:
            raise BindingError(
                f"behaviour {self.name} (StopDetent): stops {st} lie outside the travel of joint {j['name']!r}, {j['range']} (or the joint has no limits)"
            )
        if p["labels"] and len(p["labels"]) != len(st):
            raise BindingError(f"behaviour {self.name} (StopDetent): labels must have as many entries as stops")
        self.stops = st
        self.gap = min(b - a for a, b in zip(st[:-1], st[1:]))
        self.k = p["torque"] / (self.gap / 2)
        c = 2 * p["zeta"] * math.sqrt(self.k * j["inertia"])
        need_stable(
            f"behaviour {self.name} (StopDetent)", j, self.k, info["dt"], c if "damping" in self._bind else None
        )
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


@register
class ThreadedCap(Behavior):
    """Threaded cap: after the jointed cap has turned `turns` turns in total it comes off and is replaced by a free "twin" cap (the
    position carries over); putting the twin back on the bottle mouth (position and axis aligned) engages it again, back at a quarter
    turn before release, so it must be tightened again."""

    contract = (
        "The asset needs: a bottle body; a cap body attached to the bottle with a rotary joint turn (no limits) and a slide joint "
        "rise along the same axis (with rise_spring bound, this behaviour pushes it up by the thread pitch; do not use an MJCF joint "
        "constraint for this coupling, it is very soft for a light cap); and a free twin cap body (same shape, with a freejoint). "
        "Until needed, this behaviour parks the twin at its initial position with collision off."
    )
    inputs = dict(
        turn=In("joint_pos", "cap rotary joint"),
        cap=In("body_pose", "jointed cap body"),
        base=In("body_pose", "bottle body"),
        free=In("body_pose", "twin cap body"),
        rise=In("joint_pos", "cap slide joint rise (defaults to the rise_spring joint)", required=False),
    )
    outputs = dict(
        cap_collide=Out("body_collide", "jointed cap body"),
        free_collide=Out("body_collide", "twin cap body"),
        free_qpos=Out("joint_qpos", "free joint of the twin cap"),
        turn_qpos=Out("joint_qpos", "cap rotary joint (sets the angle when re-engaging)"),
        rise_spring=Out(
            "joint_spring", "cap slide joint rise: a spring pulls it to the height pitch × turns", required=False
        ),
        rise_range=Out(
            "joint_range",
            "cap slide joint rise: the upper limit follows the thread (thread height + rise_margin), so it cannot be pulled "
            "off while screwed on",
            required=False,
        ),
        parts=Out(
            "body_collide",
            "other bodies hanging below the jointed cap that come off/engage with it (the pump head's press head): "
            "switched together with cap_collide",
            many=True,
            required=False,
        ),
        rise_qpos=Out(
            "joint_qpos",
            "cap slide joint rise: its velocity is zeroed on release (defaults to the rise_spring joint)",
            required=False,
        ),
    )
    # On release the jointed cap (collision off, mass still on the bottle) is stopped: turn and rise are written at their current
    # position, which zeroes their velocity. A torque-driven cap reaches 110-170 rad/s over the release turns, and that spin kicked the
    # bottle 8-34 mm through the turn joint once the hand let go.
    bind_defaults = dict(rise="rise_spring", rise_qpos="rise_spring")
    params = dict(
        turns=(1.5, "turns", "turns until it comes off"),
        pitch=(0.003, "m/turn", "thread pitch"),
        rise_stiffness=(500.0, "N/m", "stiffness of the spring pushing the cap to the thread height"),
        tol=(0.008, "m", "position tolerance when put back"),
        tol_deg=(25.0, "°", "axis tolerance when put back"),
        rearm=(0.03, "m", "after coming off, it must be taken this far away before it can engage again"),
        rise_margin=(
            0.0003,
            "m",
            "with rise_range bound, the slide joint's upper limit is this much above the thread height",
        ),
    )
    observables = dict(
        engaged=Obs("bool", "", "whether the cap is still screwed on the bottle mouth"),
        turns=Obs("float", "turns", "turns unscrewed so far (while engaged)"),
        release_count=Obs("int", "times", "total times unscrewed off"),
        attach_count=Obs("int", "times", "total times put back"),
    )

    def setup(self, info):
        self.parked = list(info["free_qpos"]["pos"])
        self.axis = np.array(info["turn"]["axis"])
        self.release = self.p["turns"] * 2 * math.pi
        self.s.update(
            engaged=True, turns=0.0, release_count=0, attach_count=0, _away=False, _rel=None, _sign=1.0, _rise=0.0
        )
        if "rise_spring" in self._bind:
            need_stable(
                f"behaviour {self.name} (ThreadedCap)", info["rise_spring"], self.p["rise_stiffness"], info["dt"]
            )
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
            s.update(
                engaged=False,
                release_count=s["release_count"] + 1,
                _away=False,
                _sign=1.0 if a > 0 else -1.0,
                _rel=[(Rb.T @ (pc - pb)).tolist(), (Rb.T @ Rc).tolist()],
            )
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
            out = dict(
                turn_qpos=s["_sign"] * (self.release - math.pi / 2),
                cap_collide=True,
                free_collide=False,
                free_qpos=self.parked,
            )
            if "parts" in self._bind:
                out["parts"] = [True] * len(self._bind["parts"])
            return out


@register
class TwistLock(Behavior):
    """Telescopic pole locked by a twist collar (mop handle, selfie stick, clothes pole): a collar angle within tight_frac counts as
    tight and raises the telescopic joint's dry friction to friction_tight; loosening restores friction_loose."""

    every_s = 0.01
    contract = (
        "The collar is a hinge joint with limits; which end is tight is given by tight_end ('lo' or 'hi'); the telescope is a slide "
        "joint with limits."
    )
    inputs = dict(collar=In("joint_pos", "locking collar joint"), slide=In("joint_pos", "telescopic joint"))
    outputs = dict(
        slide_friction=Out(
            "joint_frictionloss", "dry friction of the telescopic joint, bound to the same telescopic joint"
        )
    )
    params = dict(
        tight_end=("lo", "", "which end of the collar travel is tight"),
        tight_frac=(0.3, "", "this close to the tight end (travel fraction) counts as tight"),
        friction_loose=(2.0, "N", "dry friction of the telescopic joint when loose"),
        friction_tight=(90.0, "N", "the same when tight"),
        length0=(1.02, "m", "total length fully retracted (only for reporting length_m)"),
    )
    observables = dict(
        locked=Obs("bool", "", "whether the locking collar is tight"),
        collar_frac=Obs("float", "", "travel fraction of the collar from the tight end 0–1"),
        extension_m=Obs("float", "m", "extended length"),
        length_m=Obs("float", "m", "total length"),
        lock_count=Obs("int", "times", "number of tightenings"),
    )

    def setup(self, info):
        lo, hi = info["collar"]["range"]
        if not info["collar"]["limited"]:
            raise BindingError(f"behaviour {self.name} (TwistLock): the collar joint needs limits")
        self.a, self.b = (lo, hi) if self.p["tight_end"] == "lo" else (hi, lo)
        self.s0 = info["slide"]["range"][0]
        f = _frac(info["collar"]["pos"], self.a, self.b)
        locked = f < self.p["tight_frac"]
        self.s.update(
            locked=locked,
            collar_frac=f,
            extension_m=info["slide"]["pos"] - self.s0,
            length_m=self.p["length0"] + info["slide"]["pos"] - self.s0,
            lock_count=0,
        )
        return dict(slide_friction=self.p["friction_tight"] if locked else self.p["friction_loose"])

    def step(self, inp, dt):
        s, p = self.s, self.p
        f = _frac(inp["collar"], self.a, self.b)
        ext = inp["slide"] - self.s0
        s.update(collar_frac=f, extension_m=ext, length_m=p["length0"] + ext)
        locked = f < p["tight_frac"] if not s["locked"] else f < p["tight_frac"] + 0.15  # hysteresis
        if locked != s["locked"]:
            s["locked"] = locked
            s["lock_count"] += 1 if locked else 0
            return dict(slide_friction=p["friction_tight"] if locked else p["friction_loose"])


@register
class WalkerFoldLatch(Behavior):
    """Reads whether the side frame is aligned and the lock pin is in its slot; latched only when both hold."""

    contract = (
        "fold is the side frame's folding hinge, 0 unfolded. pin is the lock pin's vertical slide joint, 0 in the slot."
    )
    inputs = dict(fold=In("joint_pos", "side frame hinge"), pin=In("joint_pos", "mechanical lock pin"))
    observables = dict(
        locked=Obs("bool", "", "side frame unfolded and lock pin pressed into the mechanical slot"),
        unfolded=Obs("bool", "", "this side frame is unfolded"),
        pin_m=Obs("float", "m", "upward retraction of the lock pin"),
        fold_deg=Obs("float", "°", "fold angle of this side frame (absolute)"),
    )

    def setup(self, info):
        self.step({name: info[name]["pos"] for name in self.inputs}, 0.0)

    def step(self, inp, dt):
        angle_deg = abs(math.degrees(float(inp["fold"])))
        pin = float(inp["pin"])
        opened = angle_deg <= WALKER_LOCK_OPEN_TOL_DEG
        self.s.update(locked=opened and pin <= WALKER_LOCK_PIN_SEATED_M, unfolded=opened, pin_m=pin, fold_deg=angle_deg)


@register
class WheelBrake(Behavior):
    """Wheel brake (one behaviour per wheel): with the lever past engage_deg, the wheel joint gets high damping and dry friction (the
    brake shoe presses on the tyre). The lever is over-centre (a detent, as on a real push-lock brake): a spring holds it at the end of
    the side it is on, pushed past engage_deg it snaps to the other end. It stays because of the spring, not because of friction."""

    contract = "The asset needs a brake lever joint with limits (engage_deg between them) and its wheel joint."
    inputs = dict(
        lever=In("joint_pos", "brake lever joint"),
        wheel=In("joint_vel", "wheel joint (reads the speed)", required=False),
    )
    outputs = dict(
        wheel_damping=Out("joint_damping", "wheel joint"),
        wheel_frictionloss=Out("joint_frictionloss", "wheel joint"),
        lever_spring=Out(
            "joint_spring", "lever joint: over-centre spring, its rest at the end of the current side", required=False
        ),
    )
    params = dict(
        engage_deg=(18.0, "°", "lever past this angle counts as braked (the dead point of the detent)"),
        damping=(40.0, "N·m·s/rad", "wheel damping when braked"),
        frictionloss=(25.0, "N·m", "wheel dry friction when braked"),
        lever_torque=(1.0, "N·m", "torque to push the lever over its dead point (either way)"),
        over=(
            0.2,
            "",
            "how far the spring rest lies beyond the end, as a fraction of the longer side: the torque holding the lever at its end",
        ),
    )
    observables = dict(
        locked=Obs("bool", "", "whether this wheel is braked"),
        lever_deg=Obs("float", "°", "lever angle"),
        wheel_speed=Obs("float", "rad/s", "wheel speed (0 when wheel is unbound)"),
    )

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
                raise BindingError(
                    f"behaviour {self.name} (WheelBrake): engage_deg {self.p['engage_deg']} is not inside the lever range"
                )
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
            out = (
                dict(wheel_damping=self.p["damping"], wheel_frictionloss=self.p["frictionloss"])
                if on
                else dict(wheel_damping=None, wheel_frictionloss=None)
            )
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
    params = dict(
        release_frac=(0.5, "", "pin travel fraction past which the part is free"),
        lock_hi=(True, "", "also lock the hinge at the upper end"),
        engage_deg=(3.0, "°", "how near the end the hinge must be for the pin to engage"),
        play_deg=(0.5, "°", "play of the locked part at its end"),
    )
    observables = dict(
        locked=Obs("bool", "", "the pin holds the part"), at_hi=Obs("bool", "", "locked at the upper end (stowed)")
    )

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
class Zipper(Behavior):
    """Zipper: the position of the slider joint (slide or hinge) sets the limits of the hinges along the bag's opening edges."""

    contract = (
        "The asset needs a slider joint (slide or hinge, with limits, one end is closed) and one or more hinges along the opening "
        "edges (with limits, the lower limit closed)."
    )
    inputs = dict(slider=In("joint_pos", "slider joint (slide: metres; hinge: radians)"))
    outputs = dict(
        lips=Out("joint_range", "limits of the opening edge (or top flap) hinges; several may be bound", many=True)
    )
    params = dict(
        closed=("lo", "", "which end of the slider counts as closed: lo / hi"),
        play=(math.radians(0.5), "rad", "play left at the opening edges when closed"),
        closed_tol=(
            0.003,
            "joint unit",
            "slider this close to the closed end counts as closed (metres for a slide joint, radians for a hinge)",
        ),
        unlock=(
            0.0,
            "",
            "opening edges start to loosen only when the open fraction exceeds this (0 = loosen in proportion from the start)",
        ),
    )
    observables = dict(
        zipped=Obs("bool", "", "whether the zipper is closed"),
        open_frac=Obs("float", "", "open length as a fraction of the full length"),
        open_count=Obs("int", "times", "total changes from closed to open"),
    )

    def setup(self, info):
        j = info["slider"]
        if not j["limited"] or j["range"][1] - j["range"][0] <= 0:
            raise BindingError(f"behaviour {self.name} (Zipper): slider joint {j['name']!r} needs a travel range")
        if j["type"] not in ("slide", "hinge"):
            raise BindingError(
                f"behaviour {self.name} (Zipper): slider joint {j['name']!r} must be a slide or hinge joint, got {j['type']}"
            )
        if not 0.0 <= float(self.p["unlock"]) < 1.0:
            raise BindingError(f"behaviour {self.name} (Zipper): unlock must be in [0, 1), got {self.p['unlock']}")
        lo, hi = j["range"]
        self.zero = lo if self.p["closed"] == "lo" else hi
        self.length = hi - lo
        self.dir = 1.0 if self.p["closed"] == "lo" else -1.0
        self.lips = []
        for lj in info["lips"]:
            if not lj["limited"]:
                raise BindingError(
                    f"behaviour {self.name} (Zipper): opening edge joint {lj['name']!r} needs limits (lower limit closed)"
                )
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
