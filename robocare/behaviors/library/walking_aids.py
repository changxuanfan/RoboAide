"""Walking aids: four-wheel rollator with hooked basket, four-section folding cane, portable folding ramp.

All three types only read state: the mechanisms are real physics; these gather joints and poses into the quantities tasks read.
    RollatorState  real: the brake levers pushing the brake shoes onto the tyres through the cable (joint polynomial equality), the
                   parking over-centre lock, height adjustment by spring pin (PinLatch of robocare.behaviors.devices), the seat
                   flipping up, the basket hanging on the cross tube, folding front to back and its lock. Computed: the summary and
                   the count of things in the basket.
    FoldCane       real: each section's spigot in the socket of the one above (contact), the elastic cord (pre-tensioned slide
                   joint), the ball joint once pulled out. Computed: whether each joint is seated.
    RampState      real: the hinge between the halves, the catch, the lips resting on the step (contact), the lower end on the
                   floor. Computed: unfolded or not, slope, whether the lips bear on the sill, alignment.

Ported from an earlier implementation, logic unchanged; text in English.
"""

import math

import numpy as np

from robocare.behaviors import devices  # noqa: F401  PinLatch
from robocare.behaviors.core import Behavior, In, Obs, _deg, _init, _tilt, register


@register
class RollatorState(Behavior):
    """Summary of a four-wheel rollator. Brakes, parking lock, height, folding, seat and basket are real physics; this only reads.
    Things in the basket: with `items` (body names) it counts how many have their centre inside the basket's cavity (a box in the
    basket body's frame)."""

    every_s = 0.01
    contract = (
        "Two brake-lever hinges (0 = middle, positive = pulled up, negative = pushed down); fold and seat hinges; poses of the "
        "root body (rear frame), the front frame and the basket body; the two handles' PinLatch behaviours."
    )
    inputs = dict(
        lever_l=In("joint_pos", "left brake lever"),
        lever_r=In("joint_pos", "right brake lever"),
        fold=In("joint_pos", "fold joint"),
        seat=In("joint_pos", "seat joint"),
        rear=In("body_pose", "rear frame (root body)"),
        front=In("body_pose", "front frame"),
        basket=In("body_pose", "basket body", required=False),
        idx=In("observable", "PinLatch.height_idx of the two handles", many=True, required=False),
        items=In("body_pose", "things that may go in the basket", many=True, required=False),
        t=In("time"),
    )
    params = dict(
        park_deg=(-27.0, "deg", "lever pushed below this angle is parked (over-centre at -25.8 deg, limit -30 deg)"),
        brake_deg=(8.0, "deg", "lever pulled above this is braking"),
        folded_deg=(40.0, "deg", "fold joint past this is folded (limit 45 deg)"),
        open_deg=(2.0, "deg", "below this is unfolded"),
        seat_up_deg=(60.0, "deg", "seat flipped past this is up"),
        basket_tol=(0.015, "m", "basket this close to its hung position is on"),
        basket_half=([0.177, 0.077, 0.085], "m", "half sizes of the basket cavity"),
        basket_center=([0.0, -0.020, 0.385], "m", "centre of the basket cavity in the basket design frame"),
        basket_origin=([0.0, 0.0, 0.0], "m", "basket body origin in the basket design frame"),
        basket_hangers=(
            [[0.0, 0.0, 0.0]],
            "m",
            "matching hanger axis points in basket design and front frame coordinates",
        ),
    )
    observables = dict(
        parked=Obs("bool", "", "both levers in the parking position"),
        parked_l=Obs("bool", "", ""),
        parked_r=Obs("bool", "", ""),
        braking=Obs("bool", "", "a lever pulled up, braking"),
        lever_l_deg=Obs("float", "deg", ""),
        lever_r_deg=Obs("float", "deg", ""),
        handle_height_idx=Obs("int", "", "handle height step (-1 when they differ or a pin is out)"),
        handles_even=Obs("bool", "", "both handles on the same step"),
        folded=Obs("bool", "", "folded"),
        unfolded=Obs("bool", "", "fully unfolded"),
        fold_deg=Obs("float", "deg", ""),
        seat_up=Obs("bool", "", "seat flipped up"),
        basket_on=Obs("bool", "", "basket hung on the front cross tube"),
        basket_items=Obs("int", "", "things in the basket (bound ones only)"),
        basket_list=Obs("list", "", "things in the basket"),
        tilt_deg=Obs("float", "deg", "rear frame's vertical axis off vertical"),
    )

    def setup(self, info):
        _init(self, unfolded=True, handle_height_idx=-1)

    def step(self, inp, dt):
        s, p = self.s, self.p
        ll, lr = _deg(inp["lever_l"]), _deg(inp["lever_r"])
        pl, pr = ll < p["park_deg"], lr < p["park_deg"]
        idx = list(inp.get("idx", []) or [])
        hi = int(idx[0]) if idx and all(int(i) == int(idx[0]) and int(i) >= 0 for i in idx) else -1
        fp, fR = inp["front"]
        rp, rR = inp["rear"]
        on, items = False, []
        if "basket" in inp:
            bp, bR = inp["basket"]
            bp = np.asarray(bp) - bR @ np.asarray(p["basket_origin"])
            # A hung basket swings around the cross tube. Its design origin
            # moves during the swing, while the two hook axes stay on the tube.
            offset = bp - np.asarray(fp)
            rotation = bR - fR
            on = all(np.linalg.norm(offset + rotation @ point) < p["basket_tol"] for point in p["basket_hangers"])
            if "items" in inp:
                c, h = np.asarray(p["basket_center"]), np.asarray(p["basket_half"])
                it = inp["items"]
                names = list(it.keys()) if isinstance(it, dict) else list(range(len(it)))
                for k in names:
                    ip, _ = it[k]
                    q = bR.T @ (np.asarray(ip) - np.asarray(bp)) - c
                    if np.all(np.abs(q) <= h):
                        items.append(k)
        fd = _deg(inp["fold"])
        s.update(
            parked=pl and pr,
            parked_l=pl,
            parked_r=pr,
            braking=ll > p["brake_deg"] or lr > p["brake_deg"],
            lever_l_deg=ll,
            lever_r_deg=lr,
            handle_height_idx=hi,
            handles_even=len(idx) == 2 and int(idx[0]) == int(idx[1]) and int(idx[0]) >= 0,
            folded=fd > p["folded_deg"],
            unfolded=fd < p["open_deg"],
            fold_deg=fd,
            seat_up=_deg(inp["seat"]) > p["seat_up_deg"],
            basket_on=on,
            basket_items=len(items),
            basket_list=items,
            tilt_deg=_tilt(rR),
        )


@register
class FoldCane(Behavior):
    """Four-section folding cane. Spigots in sockets, the elastic cord and the folding are real physics; this reads each joint: cord
    pulled out less than seated_m and the two sections' axes within straight_deg is seated."""

    every_s = 0.01
    contract = "Slide joints of the three cord sections (0 = pushed home); the four section bodies (axis direction)."
    inputs = dict(
        cords=In("joint_pos", "the three cord sections (top to bottom)", many=True),
        segs=In("body_pose", "the four section bodies (top to bottom)", many=True),
        handle=In("frame_pose", "T-handle frame", required=False),
        t=In("time"),
    )
    params = dict(
        seated_m=(0.0015, "m", "spigot within this of home is seated"),
        straight_deg=(2.0, "deg", "sections within this angle are straight"),
        folded_deg=(
            60.0,
            "deg",
            "all three joints bent past this is folded (without a pouch or strap the cord pulls folded sections into a zigzag, about 85 deg lying on the floor)",
        ),
        upright_deg=(15.0, "deg", "top section within this of vertical is upright (in use)"),
    )
    observables = dict(
        segments_seated=Obs("list", "", "each of the three joints seated (top to bottom)"),
        assembled=Obs("bool", "", "all four sections seated"),
        folded=Obs("bool", "", "folded (all three bent past folded_deg)"),
        bend_deg=Obs("list", "deg", "angles at the three joints"),
        cord_mm=Obs("list", "mm", "cord pulled out at the three joints"),
        upright=Obs("bool", "", "upright"),
        assemble_count=Obs("int", "", "times it went from not seated to all four seated"),
    )

    def setup(self, info):
        _init(self, assembled=True, segments_seated=[True, True, True])

    def step(self, inp, dt):
        s, p = self.s, self.p
        cords = list(inp["cords"])
        segs = list(inp["segs"])
        ax = [np.asarray(R)[:, 2] for _, R in segs]
        bends = [math.degrees(math.acos(max(-1.0, min(1.0, float(ax[i] @ ax[i + 1]))))) for i in range(len(ax) - 1)]
        seated = [bool(c < p["seated_m"] and b < p["straight_deg"]) for c, b in zip(cords, bends)]
        asm = all(seated)
        if asm and not s["assembled"]:
            s["assemble_count"] += 1
        s.update(
            segments_seated=seated,
            assembled=asm,
            folded=all(b > p["folded_deg"] for b in bends),
            bend_deg=[round(b, 2) for b in bends],
            cord_mm=[round(c * 1000, 2) for c in cords],
            upright=_tilt(segs[0][1]) < p["upright_deg"],
        )


@register
class RampState(Behavior):
    """Portable folding ramp. Hinge, catch and the lips resting on the step are real physics; this reads: unfolded, folded and
    latched, slope, lips bearing, aligned."""

    every_s = 0.01
    contract = "Hinge between the halves (0 = unfolded); catch slide joint; body half_a; contact forces between each lip and the sill (step) body."
    inputs = dict(
        fold=In("joint_pos", "hinge"),
        catch=In("joint_pos", "catch tongue"),
        body=In("body_pose", "half_a"),
        lips=In("contact_force", "[[half_a, sill], [half_b, sill]]", many=True, required=False),
        t=In("time"),
    )
    params = dict(
        open_deg=(3.0, "deg", "hinge below this is unfolded"),
        folded_deg=(175.0, "deg", "above this is folded"),
        latched_m=(0.0015, "m", "catch tongue back within this is latched"),
        lip_force_n=(3.0, "N", "a lip pressing on the sill with more than this bears"),
        yaw_target_deg=(
            None,
            "deg",
            "direction to align to (azimuth of the uphill direction, counter-clockwise from world +x); None = not judged",
        ),
        yaw_tol_deg=(5.0, "deg", "azimuth within this is aligned"),
    )
    observables = dict(
        unfolded=Obs("bool", "", "unfolded flat"),
        folded=Obs("bool", "", "folded"),
        latched=Obs("bool", "", "folded and latched"),
        fold_deg=Obs("float", "deg", ""),
        slope_deg=Obs("float", "deg", "slope of the deck along the uphill direction"),
        lip_on_threshold=Obs("bool", "", "both lips bear on the sill"),
        lip_force_n=Obs("list", "N", ""),
        yaw_deg=Obs("float", "deg", "azimuth of the uphill direction"),
        aligned=Obs("bool", "", "unfolded, both lips bearing, aligned"),
    )

    def setup(self, info):
        _init(self, unfolded=True)

    def step(self, inp, dt):
        s, p = self.s, self.p
        fd = _deg(inp["fold"])
        pos, R = inp["body"]
        up = np.asarray(R)[:, 1]
        slope = math.degrees(math.asin(max(-1.0, min(1.0, float(up[2])))))
        yaw = math.degrees(math.atan2(up[1], up[0]))
        lf = [float(v) for v in (inp.get("lips") or [])]
        on = bool(lf) and all(v > p["lip_force_n"] for v in lf)
        al = fd < p["open_deg"] and on
        if p["yaw_target_deg"] is not None:
            al = al and abs((yaw - p["yaw_target_deg"] + 180) % 360 - 180) < p["yaw_tol_deg"]
        s.update(
            unfolded=fd < p["open_deg"],
            folded=fd > p["folded_deg"],
            latched=fd > p["folded_deg"] and inp["catch"] < p["latched_m"],
            fold_deg=fd,
            slope_deg=slope,
            lip_on_threshold=on,
            lip_force_n=[round(v, 1) for v in lf],
            yaw_deg=yaw,
            aligned=al,
        )


# ---------------------------------------------------------------- binding helpers (prefixes default to the published names)
# baskets whose origin was moved to the bottom centre of their geometry: body origin from the hook point
BASKET_ORIGIN = {"rollator_basket_hooked": [0.0, -0.02041, 0.3]}


def bindings_rollator(P="rollator_four_wheel", basket="rollator_basket_hooked", name="rollator", items=None):
    b = [
        dict(
            name=f"{name}_handle_{sd}",
            type="PinLatch",
            bind=dict(slide=f"{P}_handle_{sd}", pin=f"{P}_pin_{sd}"),
            params=dict(pitch=0.025, n_holes=5, grip_height0=0.80),
        )
        for sd in "lr"
    ]
    bd = dict(
        lever_l=f"{P}_lever_l",
        lever_r=f"{P}_lever_r",
        fold=f"{P}_fold",
        seat=f"{P}_seat",
        rear=f"{P}_rear",
        front=f"{P}_front",
        idx=[f"{name}_handle_l.height_idx", f"{name}_handle_r.height_idx"],
    )
    if basket:
        bd["basket"] = f"{basket}_basket"
        if items:
            bd["items"] = dict(items) if isinstance(items, dict) else {n: n for n in items}
    rs = dict(name=name, type="RollatorState", bind=bd)
    if basket in BASKET_ORIGIN:
        # Hook centres at x = ±226 mm. The bar axis is 11 mm below the
        # top of the hooks, at z = 0.300 + 0.1944 - 0.011 m.
        rs["params"] = dict(
            basket_origin=BASKET_ORIGIN[basket], basket_hangers=[[-0.226, -0.020, 0.4834], [0.226, -0.020, 0.4834]]
        )
    b.append(rs)
    return b


def bindings_fold_cane(P="walking_cane_folding", name="cane"):
    return [
        dict(
            name=name,
            type="FoldCane",
            bind=dict(cords=[f"{P}_cord{i}" for i in (1, 2, 3)], segs=[f"{P}_seg{i}" for i in (1, 2, 3, 4)]),
        )
    ]


def bindings_ramp(P="portable_ramp_folding", sill=None, name="ramp", yaw_target_deg=None):
    bd = dict(fold=f"{P}_fold", catch=f"{P}_catch", body=f"{P}_half_a")
    if sill:
        bd["lips"] = [[f"{P}_half_a", sill], [f"{P}_half_b", sill]]
    return [dict(name=name, type="RampState", bind=bd, params=dict(yaw_target_deg=yaw_target_deg))]
