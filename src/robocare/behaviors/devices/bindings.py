"""Bindings for physical devices."""

import math

import mujoco

from robocare import room_view

from ..core import (
    BindingError,
    _lid,
)
from .constants import (
    CALL_KEYS,
    CUP,
    FEET,
    KITS,
    LINER,
    MUG,
    NECK,
    PLUG,
    SEAT,
    SPITTOON,
    WALKER_FOLDED_DEGREES,
    WALKER_LOCK_PIN_TRAVEL_M,
    WALKER_LOCK_SIDES,
    WHEELCHAIR_BRAKE_LOCK,
    WINDOW_DETENTS,
    WINDOW_PARTS,
)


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
    bind = dict(
        press=press_,
        tips=tips,
        cells=[f"{card}_cell{i}" for i in range(10)],
        welds=[f"{card}_w{i}" for i in range(10)],
        domes=[f"{card}_dome{i}" for i in range(10)],
        dents=[f"{card}_dent{i}" for i in range(10)],
        foils=[f"{card}_foil{i}" for i in range(10)],
        torns=[f"{card}_torn{i}" for i in range(10)],
    )
    return [dict(name=name or f"{card}_pop", type="BlisterPop", bind=bind)]


# Binding tables (used directly by the scene; P is the asset's prefix in the scene)
def bindings_bucket(P="mop_bucket", wash_l=4.0, sump_l=0.0, name="bucket"):
    """Mop bucket. Frames must be registered first as '<P>_<name>' (frames in the description). Public quantities: <name>_wash.volume_l,
    <name>_sump.volume_l (water in the bucket), <name>_drive.rpm / pedal_count / coast_s, <name>_drain.open."""
    B = [
        dict(
            name=f"{name}_wash",
            type="LiquidContainer",
            bind=dict(opening=f"{P}_wash_opening", level=f"{P}_wash_level"),
            params=dict(
                capacity_l=8.3,
                radius=0.1115,
                height=0.215,
                volume_l=wash_l,
                temp_c=22.0,
                c_dry=900.0,
                loss_w_per_k=3.0,
                q_max=0.6,
            ),
        ),
        dict(
            name=f"{name}_sump",
            type="LiquidContainer",
            bind=dict(opening=f"{P}_sump_opening", level=f"{P}_sump_level"),
            params=dict(
                capacity_l=7.1,
                radius=0.1115,
                height=0.185,
                volume_l=sump_l,
                temp_c=22.0,
                c_dry=900.0,
                loss_w_per_k=3.0,
                q_max=0.6,
            ),
        ),
        dict(
            name=f"{name}_drive",
            type="OneWayDrive",
            bind=dict(clutch=f"{P}_clutch", output=f"{P}_basket", pedal=f"{P}_pedal", limit=f"{P}_clutch"),
        ),
        dict(
            name=f"{name}_drain",
            type="DrainValve",
            bind=dict(plug=f"{P}_drain", outlet=f"{P}_drain_outlet", stream=f"{P}_drain_stream"),
            params=dict(source=f"{name}_sump"),
        ),
        dict(
            name=f"{name}_surface",
            type="FollowValue",
            bind=dict(value=f"{name}_wash.volume_l", joint=f"{P}_wash_level", spring=f"{P}_wash_level"),
            params=dict(lo=0.0, hi=6.71, stiffness=200.0),
        ),
    ]  # the wash area's water surface follows the amount of water
    return B


def bindings_commode(
    P="commode",
    pail="commode_pail",
    pail_lid="commode_pail_lid",
    floor="world",
    name="commode",
    volume_l=0.0,
    kind="water",
    temp_c=22.0,
):
    """The complete bedside commode chair. floor is the body the floor belongs to (on the test rig the floor is the world plane; in the
    room asset it is the floor body). pail=None: no pail; pail_lid=None: pail without a lid.
    Returns (binding table, initial liquid); for the initial liquid see bindings_pail. Behaviour names: <name> (CommodeChair),
    <name>_leg_fl/fr/rl/rr (PinLatch), <name>_pail (LiquidContainer), <name>_pail_lid (SeatedLid)."""
    b = [
        dict(
            name=f"{name}_leg_{f}",
            type="PinLatch",
            bind=dict(slide=f"{P}_foot_{f}", pin=f"{P}_pin_{f}"),
            params=dict(pitch=0.0254, n_holes=5, grip_height0=0.420),
        )
        for f in FEET
    ]
    init = []
    bind = dict(
        seat=f"{P}_seat",
        lid=f"{P}_lid",
        body=f"{P}_frame",
        arms=[f"{P}_arm_l", f"{P}_arm_r"],
        arm_pins=[f"{P}_arm_pin_l", f"{P}_arm_pin_r"],
        feet=[[f"{P}_foot_{f}", floor] for f in FEET],
        pins=[f"{name}_leg_{f}.pin_engaged" for f in FEET],
        idx=[f"{name}_leg_{f}.height_idx" for f in FEET],
    )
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
    from robocare.physics.asset import description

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
    bind = dict(
        forces=[f"{P}_hold{i}" for i in range(n)],
        welds=[f"{P}_hold{i}" for i in range(n)],
        collide=[f"{P}_s{i}_sheet" for i in range(n)],
        sheets=[f"{P}_s{i}_sheet" for i in range(n)],
        park={str(i): f"{P}_s{i}_sheet_free" for i in range(n)},
        slot=f"{P}_slot",
        access={"pack": f"{P}_slot"},
    )
    out = []
    if d.get("lid"):
        bind["lids"] = {"pack": f"{P}_{d['lid']}"}
        out.append(dict(name=f"{name}_lid", type="CaseLid", bind=dict(lid=f"{P}_{d['lid']}", catch=f"{P}_catch")))
    if takers:
        bind["takers"] = dict(takers)
    sh = _meta(d["sheet_asset"])["sheet"]
    pr = dict(
        compartments={"pack": {d["item"]: int(count)}},
        release_force=d["release_force"],
        release_force_full=d["release_force_full"],
        full_count=d["full_count"],
        open_frac=0.2,
        rearm=round(sh["up"] + sh["down"] + 0.01, 4),
    )  # the next sheet appears only once the pulled one has fully left the slot
    # (sheet length + 1 cm): otherwise two sheets overlap and the new one is pushed out by the old
    pr.update(params)
    return out + [dict(name=name, type="SheetDispenser", bind=bind, params=pr)]


def bindings_drawer_count(pills, drawer="blister_box_drawer", name="blister_drawer"):
    """Counts pills in the pill catch drawer (RegionCount). pills: list of pill body names."""
    reg = _meta("blister_box_drawer")["regions"]["inside"]
    fr = _meta("blister_box_drawer")["frames"]["inside"]["pos"]
    lo = [reg[0][i] - fr[i] for i in range(3)]
    hi = [reg[1][i] - fr[i] for i in range(3)]
    return [
        dict(
            name=name,
            type="RegionCount",
            bind=dict(frames=dict(d=f"{drawer}_inside"), items=list(pills)),
            params=dict(regions=dict(drawer=dict(frame="d", box=[lo, hi]))),
        )
    ]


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
            raise BindingError(
                "the screw stopper of the plastic flask is a jointed part of the flask asset; the twin asset fx_flask_plastic_plug must be "
                "placed too (stopper gives its prefix). For an open flask, unscrew the stopper and take it away at the start"
            )
        out.append(
            dict(
                name=f"{name}_plug",
                type="ThreadedCap",
                bind=dict(
                    turn=f"{P}_plug_turn",
                    cap=f"{P}_plug",
                    base=f"{P}_shell",
                    free=f"{stopper}_plug",
                    cap_collide=f"{P}_plug",
                    free_collide=f"{stopper}_plug",
                    free_qpos=f"{stopper}_plug_free",
                    turn_qpos=f"{P}_plug_turn",
                    rise_spring=f"{P}_plug_rise",
                ),
                params=dict(turns=PLUG["turns"], pitch=PLUG["pitch"], rise_stiffness=500.0, tol=0.0025, tol_deg=20.0),
            )
        )
        closed = f"{name}_plug.engaged"
    elif stopper:
        out.append(
            dict(
                name=f"{name}_cork",
                type="SeatedLid",
                bind=dict(lid=f"{stopper}_seat", seat=f"{P}_neck_seat"),
                params=dict(SEAT["cork"]),
            )
        )
        closed = f"{name}_cork.seated"
    out.append(
        dict(
            name=name,
            type="NeckedFlask",
            bind=dict(opening=f"{P}_opening", **(dict(closed=closed) if closed else {})),
            params=dict(LINER, neck_height=NECK[kind], volume_l=volume_l, temp_c=temp_c),
        )
    )
    if cap:
        out.append(
            dict(
                name=f"{name}_cap",
                type="SeatedLid",
                bind=dict(lid=f"{cap}_seat", seat=f"{P}_shoulder_seat"),
                params=dict(SEAT["cap"]),
            )
        )
        if cup:
            out.append(
                dict(
                    name=f"{name}_cup",
                    type="LiquidContainer",
                    bind=dict(opening=f"{cap}_opening"),
                    params=dict(CUP[kind], volume_l=0.0),
                )
            )
    return out


def bindings_glasses_case(P="glasses_case", name="glasses_case", glasses=None):
    """Glasses case. glasses: {name: body name of the glasses}; if given, an extra RegionCount publishes whether the glasses are in the
    case (<name>_in.where)."""
    out = [dict(name=name, type="CaseLid", bind=dict(lid=f"{P}_lid"), params=dict(closed_deg=1.5, open_deg=60.0))]
    if glasses:
        import robocare.behaviors.devices  # noqa: F401  (RegionCount)

        half = _meta("glasses_case")["regions"]["inside"]
        out.append(
            dict(
                name=f"{name}_in",
                type="RegionCount",
                bind=dict(frames={"in": f"{P}_inside"}, items=dict(glasses)),
                params=dict(
                    regions={"case": dict(frame="in", box=[[-half[0], -half[1], -half[2]], half])},
                    classes={k: "glasses" for k in glasses},
                ),
            )
        )
    return out


def bindings_hearing_case(P="hearing_aid_case", name="hearing_case", aids=None):
    """Hearing aid case. aids: {"l": body name of the left aid, "r": body name of the right aid} (default: the default prefixes of
    hearing_aid_left / _r).
    <name>_slots.where publishes the slot each aid is in (slot_l / slot_r / empty)."""
    import robocare.behaviors.devices  # noqa: F401  (RegionCount)

    aids = aids or {"l": "hearing_aid_left_aid", "r": "hearing_aid_right_aid"}
    half = _meta("hearing_aid_case")["regions"]["slot"]
    box = [[-half[0], -half[1], 0.0], [half[0], half[1], 2 * half[2]]]
    return [
        dict(name=name, type="CaseLid", bind=dict(lid=f"{P}_lid", catch=f"{P}_catch")),
        dict(
            name=f"{name}_slots",
            type="RegionCount",
            bind=dict(frames={"l": f"{P}_slot_l", "r": f"{P}_slot_r"}, items=dict(aids)),
            params=dict(
                regions={"slot_l": dict(frame="l", box=box), "slot_r": dict(frame="r", box=box)},
                classes={k: f"aid_{k}" for k in aids},
            ),
        ),
    ]


def bindings_heater(P="fan_heater", name="heater", **params):
    """Binding table of the fan heater (always powered: no cords or plugs)."""
    st = [math.radians(a) for a in (0.0, 50.0, 100.0, 150.0)]
    b = [
        dict(
            name=f"{name}_mode",
            type="StopDetent",
            bind=dict(joint=f"{P}_mode", spring=f"{P}_mode"),
            params=dict(stops=st, labels=["off", "fan", "low", "high"], torque=0.045),
        ),
        dict(
            name=f"{name}_thermo_hold",
            type="JointFriction",
            bind=dict(frictionloss=[f"{P}_thermo"]),
            params=dict(value=0.08),
        ),  # without it the thermostat knob turned at <0.025 N m
        dict(
            name=name,
            type="FanHeater",
            bind=dict(
                mode=f"{name}_mode.index",
                thermo=f"{P}_thermo",
                tip=f"{P}_tip",
                outlet=f"{P}_outlet",
                filter=f"{P}_filter",
                glow=f"{P}_glow",
                lamp=f"{P}_lamp",
            ),
            params=dict(params),
        ),
    ]  # airflow unbound: no airflow
    # mesh in the asset (the visual timeline still has the key '<name>.airflow')
    return b


def bindings_mop(P="mop", bucket_P="mop_bucket", bucket="bucket", wetness0=0.0, name="mop", n_strands=18):
    """Mop. With bucket_P/bucket given, it connects to that bucket (soaking, seating in the basket, water spun out into the sump); with
    both None the mop only drips and mops.
    Public quantities: <name>.wetness, half_dry, too_wet, in_basket, spin_rpm, spin_revs, absorbed_l, deposited_l…; <name>_pole.locked,
    length_m."""
    strands = [f"{P}_s{i:02d}" for i in range(n_strands)]
    bind = dict(
        pad=f"{P}_pad",
        head=f"{P}_head",
        spin=f"{P}_spin",
        strands=strands,
        springs=strands,
        wet=f"{P}_wet_value",
        drip=f"{P}_dripping",
    )
    params = dict(wetness0=wetness0)
    if bucket_P:
        bind.update(seat=f"{P}_seat", basket=f"{bucket_P}_basket_seat", wash=f"{bucket_P}_wash")
        params.update(wash=f"{bucket}_wash", sump=f"{bucket}_sump")
    return [
        dict(name=name, type="SpinMop", bind=bind, params=params),
        dict(
            name=f"{name}_pole",
            type="TwistLock",
            bind=dict(collar=f"{P}_lock", slide=f"{P}_telescope", slide_friction=f"{P}_telescope"),
        ),
        dict(
            name=f"{name}_look",
            type="FollowValue",
            bind=dict(value=f"{name}.wetness", joint=f"{P}_wetness", spring=f"{P}_wetness"),
            params=dict(lo=0.0, hi=1.0, stiffness=200.0),
        ),
    ]  # wetness indicator joint: the renderer switches the strands' dry/damp/wet look by it


def bindings_mug(P="enamel_mug_lidded", L="enamel_mug_lid", name="mug", volume_l=0.35, temp_c=45.0):
    """Enamel mug: <name>_lid (SeatedLid) and <name> (LiquidContainer)."""
    MG = MUG
    b = [] if L is None else [_lid(f"{name}_lid", P, L, 0.005, 10.0)]
    bind = dict(opening=f"{P}_opening", level=f"{P}_water")
    if L is not None:
        bind["closed"] = f"{name}_lid.seated"
    b.append(
        dict(
            name=name,
            type="LiquidContainer",
            bind=bind,
            params=dict(
                capacity_l=MG["CAP"],
                radius=MG["R_IN"],
                height=MG["H"] - MG["Z_FLOOR"],
                volume_l=volume_l,
                temp_c=temp_c,
                c_dry=95.0,
                loss_w_per_k=1.0,
                closed_loss_w_per_k=0.5,
                q_max=0.20,
            ),
        )
    )
    return b


def bindings_oximeter(fingers=None, values=None, P="oximeter", name="oximeter", **params):
    bind = dict(
        lid=f"{P}_lid",
        button=f"{P}_button",
        mouth=f"{P}_mouth",
        screen=f"{P}_screen",
        backlight=f"{P}_backlight",
        text=f"text:{P}_screen_text",
    )
    if fingers:
        bind["fingers"] = dict(fingers)
    return [dict(name=name, type="FingerOximeter", bind=bind, params=dict(values=dict(values or {}), **params))]


def bindings_oxygen(
    P="oxygen_concentrator",
    bottle="oxygen_humidifier_bottle",
    cannula="nasal_cannula",
    name="oxy",
    water_l=0.15,
    water_c=22.0,
    on=False,
    hours=1263.4,
    **params,
):
    """Binding table of the oxygen concentrator. Frames must be registered first as '<prefix>_<name>' (frames in the description). bottle /
    cannula None means that piece is not in the scene. Always powered: no cords or plugs."""
    b = [
        dict(
            name=f"{name}_switch",
            type="BistableRocker",
            bind=dict(joint=f"{P}_rocker", spring=f"{P}_rocker", damping=f"{P}_rocker"),
            params=dict(torque=0.018, on_side="hi", initial="on" if on else "off"),
        )
    ]  # 0.018 N·m past the middle: about 3.3 N on the key face,
    # below the machine's rolling resistance (about 5 N), so pressing the switch does not push the machine away
    bind = dict(
        switch=f"{name}_switch.on",
        knob=f"{P}_knob",
        ball=f"{P}_ball",
        lift=f"{P}_ball",
        body=f"{P}_body",
        led_power=f"{P}_led_power",
        led_low=f"{P}_led_low",
        led_alarm=f"{P}_led_alarm",
        rocker_lamp=f"{P}_rocker_lamp",
        lcd=f"{P}_lcd",
        bubbles=f"{P}_bubbles",
    )
    if bottle:
        bind.update(seat=f"{P}_cup_seat", bottle=f"{bottle}_seat")
    if cannula:
        bind["tube"] = f"{name}_tube.attached"
    b.append(
        dict(
            name=name,
            type="OxygenConcentrator",
            bind=bind,
            params=dict(bottle=f"{name}_bottle" if bottle else None, hours0=hours, **params),
        )
    )
    if bottle:
        b.append(
            dict(
                name=f"{name}_bottle",
                type="LiquidContainer",
                bind=dict(opening=f"{bottle}_opening", closed=f"{name}.bottle_seated", level=f"{bottle}_water"),
                params=dict(
                    capacity_l=0.25,
                    radius=0.0285,
                    height=0.098,
                    volume_l=water_l,
                    temp_c=water_c,
                    c_dry=60.0,
                    loss_w_per_k=0.5,
                    closed_loss_w_per_k=0.3,
                    q_max=0.12,
                ),
            )
        )
    if cannula:
        b.append(
            dict(
                name=f"{name}_tube",
                type="DetachableLid",
                bind=dict(
                    force=f"{cannula}_hold",
                    lid=f"{cannula}_connector",
                    seat=f"{P}_outlet",
                    weld=f"{cannula}_hold",
                    capture=f"{cannula}_hold",
                ),
                params=dict(release_force=6.0, tol=0.008, tol_deg=30.0, rearm=0.025, max_speed=0.12),
            )
        )
    return b


def bindings_pail(P="commode_pail", lid="commode_pail_lid", name="pail", volume_l=0.0, kind="water", temp_c=22.0):
    """Commode pail (usable alone). Frames '<P>_opening', '<P>_cover_seat', '<lid>_seat' must be registered first (frames in the description).
    lid=None: no pail lid.
    Returns (binding table, initial liquid). The initial liquid is [dict(container, liters, kind, temp_c)]: after the World is built,
    fill_initial(world, initial liquid) adds it to the liquid field (the volume_l parameter of LiquidContainer can only add plain water;
    liquid with a kind goes through the liquid field's add; kind is the content label, e.g. 'urine', 'wash_water')."""
    b = []
    if lid:
        b.append(
            dict(
                name=f"{name}_lid",
                type="SeatedLid",
                bind=dict(lid=f"{lid}_seat", seat=f"{P}_cover_seat"),
                params=dict(tol=0.008, tol_deg=10.0),
            )
        )
    b.append(
        dict(
            name=name,
            type="LiquidContainer",
            bind=dict(opening=f"{P}_opening", **(dict(closed=f"{name}_lid.seated") if lid else {})),
            params=dict(
                capacity_l=8.0, radius=0.117, height=0.196, volume_l=0.0, temp_c=temp_c, c_dry=900.0, q_max=0.6
            ),
        )
    )
    b.append(
        dict(
            name=f"{name}_surface",
            type="FollowValue",
            bind=dict(value=f"{name}.volume_l", joint=f"{P}_level", spring=f"{P}_level"),
            params=dict(lo=0.0, hi=8.171, stiffness=200.0),
        )
    )
    return b, [dict(container=name, liters=float(volume_l), kind=kind, temp_c=temp_c)]


def bindings_spittoon(P="spittoon", L="spittoon_lid", name="spittoon", volume_l=0.3, temp_c=22.0):
    """Spittoon: <name>_lid (SeatedLid) and <name> (LiquidContainer)."""
    SP = SPITTOON
    b = [] if L is None else [_lid(f"{name}_lid", P, L, 0.008, 12.0)]
    bind = dict(opening=f"{P}_opening", level=f"{P}_water")
    if L is not None:
        bind["closed"] = f"{name}_lid.seated"
    b.append(
        dict(
            name=name,
            type="LiquidContainer",
            bind=bind,
            params=dict(
                capacity_l=SP["CAP"],
                radius=SP["LQ_R"],
                height=SP["LQ_H"],
                volume_l=volume_l,
                temp_c=temp_c,
                c_dry=350.0,
                loss_w_per_k=1.8,
                closed_loss_w_per_k=0.9,
                q_max=0.5,
            ),
        )
    )
    return b


def bindings_thermo(
    targets,
    P="forehead_thermometer",
    dock="forehead_thermometer_dock",
    name="thermo",
    values=None,
    kinds=None,
    sources=None,
    covers=None,
    **params,
):
    """Forehead thermometer. targets: {target name: frame name} (the resident's forehead, the water surface in a cup..., registered by the
    scene); values: {target name: temperature}; sources: {target name: 'behaviour.key'}."""
    bind = dict(
        trigger=f"{P}_trigger",
        probe=f"{P}_probe",
        targets=dict(targets),
        mode=f"{P}_mode",
        screen=f"{P}_screen_text",
        backlight=f"{P}_backlight",
        screen_image=f"{P}_screen",
    )  # the screen object takes the seven-segment picture; the text goes to text:<P>_screen_text (no render target, timeline only)
    if covers:
        bind["covers"] = dict(covers)
    if sources:
        bind["sources"] = dict(sources)
    if dock:
        bind.update(seat=f"{P}_seat", dock=f"{dock}_seat")
    return [
        dict(
            name=f"{name}_mode",
            type="BistableRocker",
            bind=dict(joint=f"{P}_mode", spring=f"{P}_mode", damping=f"{P}_mode"),
            params=dict(torque=2.5, on_side="hi", snap_s=0.04),
        ),  # torque 1.2 switched at 1-2 N (rule 2-4 N)
        dict(
            name=name,
            type="AimThermometer",
            bind=bind,
            params=dict(values=dict(values or {}), kinds=dict(kinds or {}), **params),
        ),
    ]


def bindings_walker_lock(prefix="walker"):
    return [
        dict(
            name=f"{prefix}_latch_{side}",
            type="WalkerFoldLatch",
            bind=dict(fold=f"{prefix}_{side}_fold", pin=f"{prefix}_{side}_fold_lock"),
        )
        for side in WALKER_LOCK_SIDES
    ]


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
    # a room's view of the home model (robocare.room_view.RoomView) shows other rooms' joints under a name starting with "\x00":
    # they are not this room's keys (the home-wide call system binds them by their real names), so they are left out
    names = sorted(n for n in (model.joint(i).name for i in range(model.njnt)) if n and not n.startswith("\x00"))
    out, call, cancel, leds = [], {}, {}, []
    for jn in names:
        for suf, role in CALL_KEYS:
            if not jn.endswith(suf):
                continue
            P = jn[: -len(suf)]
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
        return out  # window_sliding: S01's own readers
    for part, kind in WINDOW_PARTS:
        j = f"{P}_{part}"
        if room_view.name2id(model, J, j) < 0:
            continue
        if kind == "sash":
            out.append((dict(name=f"{name}_{part}", type="Latch", bind=dict(door=j)), [j]))
        else:
            stops, labels, torque = WINDOW_DETENTS[kind]
            out.append(
                (
                    dict(
                        name=f"{name}_{part}",
                        type="StopDetent",
                        bind=dict(joint=j, spring=j, damping=j),
                        params=dict(stops=list(stops), labels=list(labels), torque=torque),
                    ),
                    [j],
                )
            )
    return out


def put_wheelchair_brake(model, data, lever_joint, locked):
    """Set one wheelchair brake locked or released the way a hand leaves it: the lever (`<P>_brake_<s>`) at its locked stop or at 0,
    and with it the shoe arm and the pad of the same side at their locked values (WHEELCHAIR_BRAKE_LOCK) or at 0; velocities 0.
    Writing only the lever does not lock: the shoe arm then starts on its open stop with the cam inside its face, the contact throws
    it back to the far side, and the chair rolls freely (1.2 m under a 30 N pull for 2 s in the S01 room). Joint values are absolute
    angles and lengths, so this works whatever the model's qpos0 is. Returns the lever's new value."""
    P, s = lever_joint.rsplit("_brake_", 1)
    j = model.joint(lever_joint)
    lever = float(j.range[1]) if locked else 0.0
    for name, v in (
        (lever_joint, lever),
        (f"{P}_shoearm_{s}", WHEELCHAIR_BRAKE_LOCK["shoearm"] if locked else 0.0),
        (f"{P}_shoe_{s}", WHEELCHAIR_BRAKE_LOCK["shoe"] if locked else 0.0),
    ):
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
    b = {
        k: f"{P}_{k}"
        for k in (
            "brake_l",
            "brake_r",
            "arm_l",
            "arm_r",
            "hanger_l",
            "hanger_r",
            "plate_l",
            "plate_r",
            "antitip_l",
            "antitip_r",
            "fold",
            "wheel_l",
            "wheel_r",
        )
    }
    b["frame"] = f"{P}_frame_r"
    if cushion:
        b["cushion"] = f"{cushion}_cushion"
    return [dict(name=name, type="WheelchairState", bind=b, params=dict(transfer_side=transfer_side))] + [
        dict(
            name=f"{name}_antitip_{s}_lock",
            type="PinLock",
            bind=dict(part=f"{P}_antitip_{s}", pin=f"{P}_latch_antitip_{s}", part_range=f"{P}_antitip_{s}"),
        )
        for s in "lr"
    ]


# Templates of bindings and constraints
def blister_equality(card, pills, kind="a", solref=None):
    """Welds between a blister card and its 10 pills. card: the card's prefix in the scene; pills: the prefixes of the 10 pills (by cell
    index). A pill's body name is '<prefix>_pill'."""
    return "".join(
        f'<weld name="{card}_w{i}" body1="{card}_card" body2="{pp}_pill"{f' solref="{solref}"' if solref else ""} solimp="0.99 0.999 0.001 0.5 2"/>'
        for i, pp in enumerate(pills)
    )


def dispenser_equality(asset, P, n=None):
    """Equality constraints of a dispenser (one weld per physical sheet). P is the dispenser's prefix; the sheets' prefixes must be
    <P>_s0 …. Without n, the sheet count defined in the asset is used."""
    d = _meta(asset)["dispenser"]
    return "".join(
        f'<weld name="{P}_hold{i}" body1="{P}_{d["root"]}" body2="{P}_s{i}_sheet" relpose="0 0 {d["slot_z"]:.5f} 1 0 0 0" '
        'solref="0.005 1" solimp="0.99 0.999 0.001 0.5 2"/>'
        for i in range(n or d["pool"])
    )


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
        if (
            b.get("type") != "SpringReturnButton"
            or set(b.get("bind", {})) != {"joint"}
            or any(k in b.get("name", "") for k in keep)
        ):
            continue
        j = b["bind"]["joint"]
        b["bind"].update(spring=j, damping=j, frictionloss=j)
        b.setdefault("params", {})["force"] = force
    return rows
