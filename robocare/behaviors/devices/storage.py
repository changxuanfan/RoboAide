"""Storage for physical devices."""

import math

import mujoco
import numpy as np

from ..core import (
    Behavior,
    BindingError,
    In,
    Obs,
    Out,
    register,
    travel,
)


# State of a flip lid (read only)
@register
class CaseLid(Behavior):
    """State of a flip lid, read only: lid, catch ball and bistable spring are the asset's own real physics; this only turns the angle
    into "closed or not, open or not, how many times opened".
    closed: lid angle below closed_deg (the catch ball is passed and the lid is down); open: angle above open_deg; in between is
    "ajar" (the lid rests on the catch ball without being pressed down, or is moving)."""

    every_s = 0.004
    contract = (
        "A flip lid joint with limits; the closed position is the limit nearest qpos0. Optional: the catch ball's slide joint "
        "(only to publish how far it is pushed aside)."
    )
    inputs = dict(
        lid=In("joint_pos", "flip lid joint"),
        catch=In("joint_pos", "catch ball slide joint", required=False),
        t=In("time"),
    )
    params = dict(
        closed_deg=(1.2, "°", "below this it counts as closed"), open_deg=(30.0, "°", "above this it counts as open")
    )
    observables = dict(
        closed=Obs("bool", "", "whether closed"),
        open=Obs("bool", "", "whether open (beyond open_deg)"),
        ajar=Obs("bool", "", "ajar: not closed and not open to open_deg"),
        open_deg=Obs("float", "°", "lid opening angle"),
        open_frac=Obs("float", "", "opening as a fraction of full travel"),
        catch_mm=Obs("float", "mm", "how far the catch ball is pushed aside (0 if unbound)"),
        open_count=Obs("int", "times", "total changes from closed to not closed"),
        close_count=Obs("int", "times", "total closings"),
        last_change_time=Obs("float", "s", "time of the latest closing or opening, -1 if none"),
    )

    def setup(self, info):
        self.rest, self.end = travel(info["lid"], "auto", self.name)
        self.sgn = 1.0 if self.end > self.rest else -1.0
        a = math.degrees((info["lid"]["pos"] - self.rest) * self.sgn)
        c, o = a < self.p["closed_deg"], a > self.p["open_deg"]
        self.s.update(
            closed=c,
            open=o,
            ajar=not c and not o,
            open_deg=a,
            open_frac=a / math.degrees(abs(self.end - self.rest)),
            catch_mm=0.0,
            open_count=0,
            close_count=0,
            last_change_time=-1.0,
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        a = math.degrees((inp["lid"] - self.rest) * self.sgn)
        s["open_deg"] = a
        s["open_frac"] = a / math.degrees(abs(self.end - self.rest))
        if "catch" in inp:
            s["catch_mm"] = inp["catch"] * 1000.0
        c = (
            a < p["closed_deg"] if not s["closed"] else a < p["closed_deg"] + 0.6
        )  # 0.6° hysteresis: a closed lid moving in the catch's play does not count as opening
        if c != s["closed"]:
            s["closed"] = c
            s["close_count" if c else "open_count"] += 1
            s["last_change_time"] = inp["t"]
        s["open"] = a > p["open_deg"]
        s["ajar"] = not s["closed"] and not s["open"]


@register
class Inventory(Behavior):
    """Countable contents (pill organizer cells, pill bottles, tissue boxes): small things such as pills are not bodies, only counted.
    Taken out with World.command(name, 'take', compartment=..., item=..., n=1, by='robot'): the cell's lid must be open and the taker's
    frame must reach the cell's frame. put puts things back."""

    every_s = 0.01
    contract = (
        "Each cell should have a lid joint (rest position counts as closed) and a frame access (at the cell opening); each taker "
        "(gripper tip, the resident's hand) supplies a frame. Conditions that are not bound are not checked."
    )
    inputs = dict(
        lids=In("joint_pos", "{cell: lid joint}", required=False, many=True),
        access=In("frame_pose", "{cell: frame access at the opening}", required=False, many=True),
        takers=In("frame_pose", "{who: frame on the hand/gripper}", required=False, many=True),
        t=In("time"),
    )
    params = dict(
        compartments=({}, "items", "{cell: {item: initial count}}"),
        open_frac=(0.3, "", "lid opened beyond this fraction of travel counts as open"),
        reach=(0.06, "m", "how close the hand must be to the cell opening to take something"),
    )
    observables = dict(
        counts=Obs("dict", "items", "{cell: {item: count left}}"),
        total=Obs("int", "items", "total count left"),
        open=Obs("dict", "", "{cell: whether the lid is open}"),
        taken=Obs("dict", "items", "{who: {item: total taken}}"),
        log=Obs("list", "", "log: [time s, who, take/put, cell, item, count, success, reason]"),
    )

    # Commands consume the latest scheduled reach sample, including hand poses.
    watch = ("lids", "access", "takers")

    def setup(self, info):
        comps = self.p["compartments"]
        if not comps:
            raise BindingError(f"behaviour {self.name} (Inventory): parameter compartments must not be empty")
        for r in ("lids", "access"):
            bad = (
                set(self._bind.get(r, {})) - set(comps)
                if isinstance(self._bind.get(r, {}), dict)
                else {"(must be a dict)"}
            )
            if bad:
                raise BindingError(
                    f"behaviour {self.name} (Inventory): in {r}, {sorted(bad)} are not cells in compartments {sorted(comps)}"
                )
        self.lid = {k: travel(j, "auto", self.name) for k, j in info.get("lids", {}).items()}
        self.s.update(
            counts={c: dict(v) for c, v in comps.items()},
            total=sum(sum(v.values()) for v in comps.values()),
            open={c: c not in self.lid for c in comps},
            taken={},
            log=[],
        )

    def step(self, inp, dt):
        for c, q in inp.get("lids", {}).items():
            r, e = self.lid[c]
            self.s["open"][c] = (q - r) / (e - r) > self.p["open_frac"]

    def command(self, verb, inp, compartment=None, item=None, n=1, by="robot", **kw):
        s = self.s
        if verb not in ("take", "put"):
            return super().command(verb, inp)
        reason = ""
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n <= 0:
            return dict(ok=False, reason="invalid_count", item=item, n=0)
        n = int(n)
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
    contract = (
        "Each region needs a frame (a name in the frames table, a site or a body name); each counted thing is a body. Kinds come "
        "from params.classes or from the name prefix class_prefix."
    )
    inputs = dict(
        frames=In("frame_pose", "{frame code: frame}; frame in regions refers to these codes", many=True),
        items=In(
            "body_pose", "{item name: body} (or a list of body names, the item name being the body name)", many=True
        ),
        t=In("time"),
    )
    params = dict(
        regions=(
            {},
            "",
            "{region: {frame: code, box: [lo, hi]} or {frame: code, sector: [r0, r1, a0°, a1°, z0, z1]}}, sizes in metres",
        ),
        classes=({}, "", "{item name: kind}"),
        class_prefix=(
            {},
            "",
            "{fragment in the name: kind}, used for items not in classes; kinds matching nothing count as other",
        ),
        settle_speed=(
            0.05,
            "m/s",
            "settled only when all counted things move slower than this (checked only with vel_bodies given, otherwise always True)",
        ),
    )
    observables = dict(
        counts=Obs("dict", "items", "{region: {kind: count}}"),
        totals=Obs("dict", "items", "{region: count}"),
        where=Obs("dict", "", "{item name: region}, empty for items in no region"),
        outside=Obs("int", "items", "number of items in no region"),
        purity=Obs("dict", "", "{region: fraction of the most numerous kind}, 1.0 for an empty region"),
        changed_time=Obs("float", "s", "simulation time something last changed region, -1 if never"),
    )

    watch = ("frames", "items")

    def setup(self, info):
        p = self.p
        if not p["regions"]:
            raise BindingError(f"behaviour {self.name} (RegionCount): parameter regions must not be empty")
        fr = self._bind.get("frames", {})
        for rn, sh in p["regions"].items():
            if sh.get("frame") not in fr:
                raise BindingError(
                    f"behaviour {self.name} (RegionCount): region {rn!r} has frame={sh.get('frame')!r}, which is not in the bound frames ({sorted(fr)})"
                )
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
        self.s.update(
            counts={r: {k: 0 for k in self.kinds} for r in p["regions"]},
            totals={r: 0 for r in p["regions"]},
            where={n: "" for n in self.names},
            outside=len(self.names),
            purity={r: 1.0 for r in p["regions"]},
            changed_time=-1.0,
        )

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
    contract = (
        "The dispenser needs a frame slot (centre of the slot, z outward); each sheet is a separate free body with one weld "
        "constraint (body1 = dispenser, body2 = sheet, relpose the pose of the sheet in the slot). The four lists forces / welds / "
        "collide / sheets are written in the same order; park is written {index string: freejoint of the sheet}."
    )
    # Only the entry index is consumed, including with a closed lid or a just-emptied
    # inventory. Neither commands nor rearming need other weld forces (possibly None).
    _demand_welds = {"forces": "exposed_sheet"}

    # A pull does not rearm in the same tick. Only the gap between a
    # release and the next exposure depends on the loose sheets' poses.
    def _waiting_for_sheet(self, inp):
        return self.s["exposed_sheet"] < 0 and self.s["_wait"] >= 0

    _read_if = {"sheets": ((), _waiting_for_sheet)}

    inputs = dict(
        Inventory.inputs,
        forces=In("constraint_force", "weld constraint of each sheet", many=True),
        sheets=In("body_pose", "body of each sheet", many=True),
        slot=In("frame_pose", "frame slot of the slot"),
    )
    outputs = dict(
        welds=Out("equality_active", "weld constraint of each sheet", many=True),
        collide=Out("body_collide", "body of each sheet (collision and display switched together)", many=True),
        park=Out(
            "joint_qpos",
            "{index: freejoint of the sheet}, puts sheets back into the slot on restock",
            required=False,
            many=True,
        ),
    )
    params = dict(
        Inventory.params,
        release_force=(0.8, "N", "pull needed to take one sheet (when nearly empty)"),
        release_force_full=(0.0, "N", "pull needed when full (sheets packed tight); 0 means the same as release_force"),
        full_count=(100, "sheets", "number of sheets when full (only for interpolating between the two pulls)"),
        lateral=(0.5, "", "fraction of a sideways yank counted into the pull"),
        hold_s=(
            0.001,
            "s",
            "the pull must exceed the threshold this long to release (one simulation step; longer and a fast gripper overshoots the threshold several times)",
        ),
        rearm=(
            0.05,
            "m",
            "the next sheet sticks out once the pulled one (its origin) is this far from the slot; must exceed the sheet length, "
            "otherwise the new sheet overlaps the previous one and is pushed out (the binding template uses sheet length + 1 cm)",
        ),
    )
    observables = dict(
        Inventory.observables,
        exposed=Obs("bool", "", "whether a sheet sticks out now"),
        exposed_sheet=Obs("int", "", "index of the physical sheet sticking out, -1 if none"),
        pulled=Obs("int", "sheets", "total sheets actually pulled out"),
        pool_left=Obs(
            "int", "sheets", "physical sheets still at the slot, not pulled out (including the one sticking out)"
        ),
        pull_force=Obs("float", "N", "outward pull on the exposed sheet now (0 if none sticks out)"),
        release_now=Obs("float", "N", "pull needed to take one sheet at the current count"),
        last_pull_time=Obs("float", "s", "time of the latest pull-out, -1 if none"),
        last_release_force=Obs(
            "float", "N", "pull at the moment of the latest release (with the sideways part), 0 if none"
        ),
        lifted=Obs(
            "bool",
            "",
            "whether the dispenser was dragged more than 5 mm from its place during the latest pull (cleared when the next pull starts)",
        ),
    )

    def setup(self, info):
        super().setup(info)
        comps = self.p["compartments"]
        if len(comps) != 1 or len(next(iter(comps.values()))) != 1:
            raise BindingError(
                f"behaviour {self.name} (SheetDispenser): compartments may hold only one cell with one kind of thing, e.g. "
                f"{{'pack': {{'tissue': 60}}}}, got {comps}"
            )
        self.comp = next(iter(comps))
        self.item = next(iter(comps[self.comp]))
        n = len(info["forces"]) if isinstance(info["forces"], list) else -1
        for r in ("welds", "collide", "sheets"):
            if not isinstance(self._bind.get(r), (list, tuple)) or len(self._bind[r]) != n:
                raise BindingError(
                    f"behaviour {self.name} (SheetDispenser): forces, welds, collide and sheets must be lists of the same length (one entry per "
                    f"physical sheet), now {r} is {self._bind.get(r)!r}"
                )
        if "park" in self._bind and (
            not isinstance(self._bind["park"], dict) or set(self._bind["park"]) != {str(i) for i in range(n)}
        ):
            raise BindingError(
                f"behaviour {self.name} (SheetDispenser): park must be written {{'0': joint, …, '{n - 1}': joint}} (the freejoint of each sheet)"
            )
        self.n = n
        left = self.s["counts"][self.comp][self.item]
        cur = 0 if left > 0 and n > 0 else -1
        self.s.update(
            exposed=cur >= 0,
            exposed_sheet=cur,
            pulled=0,
            pool_left=n,
            pull_force=0.0,
            release_now=self._thr(left),
            last_pull_time=-1.0,
            last_release_force=0.0,
            lifted=False,
            _out=[False] * n,
            _over=0.0,
            _wait=-1,
            _restock=[],
            _p0=None,
            _pulling=False,
        )
        return dict(welds=[True] * n, collide=[i == cur for i in range(n)])

    def _thr(self, left):
        p = self.p
        if not p["release_force_full"]:
            return p["release_force"]
        hi = p["release_force_full"]
        return p["release_force"] + (hi - p["release_force"]) * min(max(left / max(p["full_count"], 1), 0.0), 1.0)

    def _outputs(self):
        s = self.s
        return dict(
            welds=[not o for o in s["_out"]], collide=[o or i == s["exposed_sheet"] for i, o in enumerate(s["_out"])]
        )

    def step(self, inp, dt):
        super().step(inp, dt)
        s, p = self.s, self.p
        left = s["counts"][self.comp].get(self.item, 0)
        cur = s["exposed_sheet"]
        ps, Rs = inp["slot"]
        out = {}
        changed = False
        if s["_restock"]:  # restock command: put pulled sheets back at the slot (collision off, waiting their turn)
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
            pull = -(
                f[0] * ax[0] + f[1] * ax[1] + f[2] * ax[2]
            )  # how hard the constraint pulls the sheet in is how hard the sheet is pulled out
            lat = math.sqrt(max(f[0] * f[0] + f[1] * f[1] + f[2] * f[2] - pull * pull, 0.0))
            s["pull_force"] = pull
            here = [float(ps[0]), float(ps[1]), float(ps[2])]
            if (
                pull < 0.3 * thr or s["_p0"] is None
            ):  # when not pulling, record the dispenser's position; moving 5 mm from it during a pull means it was dragged along
                s["_p0"], s["_pulling"] = here, False
            else:
                if not s["_pulling"]:  # a new pull: lifted starts over
                    s["_pulling"], s["lifted"] = True, False
                if math.dist(s["_p0"], here) > 0.005:
                    s["lifted"] = True
            if left <= 0:  # count emptied by take commands: the exposed sheet is put away too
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
                    s.update(
                        exposed=False,
                        exposed_sheet=-1,
                        pulled=s["pulled"] + 1,
                        pull_force=0.0,
                        last_pull_time=inp.get("t", 0.0),
                        last_release_force=pull + p["lateral"] * lat,
                        _over=0.0,
                        _wait=cur,
                    )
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
        if changed:
            s["pool_left"] = s["_out"].count(False)
            out.update(self._outputs())
        return out or None

    def command(self, verb, inp, which=None, count=None, **kw):
        if (
            verb == "restock"
        ):  # bring pulled physical sheets back for reuse; with count, also set the count to it (a new pack)
            if count is not None and (isinstance(count, bool) or not isinstance(count, (int, np.integer)) or count < 0):
                return dict(ok=False, reason="invalid_count", n=0)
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
