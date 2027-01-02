"""Connect simulator output ports to the physical view. Preserve the simulation timeline.

A recorder accepts a superset of what is drawable: e.g. an analogue clock's
formatted readout plus its two hands. The head camera must not add labels or
drive one screen twice. Only typed ports with a verified counterpart qualify.
"""

from copy import copy


def physical_look(backend, look):
    """Bind the rectangular tank. Its equivalent-area physics cylinder is wider than the glass."""
    table = dict(look.get("targets") or {})
    for asset in look.get("assets", ()):
        if asset.get("object") != "aquarium_tank" or asset.get("part") != "tank":
            continue
        body = asset["body"]
        name = body.removesuffix("_tank")
        device = getattr(getattr(backend, "sim", None), "behaviors", {}).get(name)
        if device is not None and device._bind.get("level") == name + "_water":
            table.setdefault(name + "_water", [dict(body=body, object="water_volume", value="tank_depth")])
    from . import care_faces

    care_faces.bind(table, look, _providers(getattr(backend, "sim", None)))
    return dict(look, targets=table)


def _providers(sim):
    rooms = getattr(sim, "rooms", None)
    if rooms is None:
        return (sim,)
    return tuple(rooms[key] for key in sorted(rooms, key=lambda key: (key != "s01", key)))


def _companion(name, driver, bind, state):
    """Named source-only channels whose real primary effect is already in this frame."""

    def pair(kind, role):
        return role in bind and kind + ":" + bind[role] in state

    # No additional painted text over a fully drawn LCD including unit icons.
    if driver in ("BPMonitor", "FingerOximeter", "AimThermometer"):
        image, literal = ("screen_image", "screen") if driver == "AimThermometer" else ("screen", "text")
        if pair("image", image) and pair("text", literal):
            target = bind[image]
            scope, _, local = target.rpartition("/")
            scope += "/" if scope else ""
            if bind[literal] in (target + "_text", scope + "text:" + local + "_text"):
                yield "text:" + bind[literal], "native LCD image"
    if driver in ("Clock", "KeypadDisplay"):
        if pair("text", "text") and "hour_hand" not in bind and "minute_hand" not in bind:
            for hand in ("hour_hand", "minute_hand"):
                yield "value:" + name + "." + hand, "digital display"
        if pair("value", "hour_hand") and pair("value", "minute_hand") and pair("text", "text"):
            root = bind["text"].removesuffix("_text")
            if bind["hour_hand"] == root + "_hour" and bind["minute_hand"] == root + "_minute":
                yield "text:" + bind["text"], "analogue hands"
    if (
        driver == "Intercom"
        and "bell" not in bind
        and "ring_led" not in bind
        and pair("image", "screen")
        and pair("emission", "status_led")
    ):
        # This is the optional *outdoor push*, not the indoor status LED.
        yield "emission:" + name + ".ring_led", "no bell push bound; indoor screen active"
    if driver == "FanHeater" and "airflow" not in bind and pair("emission", "glow") and pair("emission", "lamp"):
        yield "visible:" + name + ".airflow", "air field, no airflow mesh"
    if driver == "SealedCap" and "turn" in bind and bind.get("friction") == bind["turn"]:
        # A pop is an event; the visible cap follows its actual turn joint.
        if "pop" not in bind:
            yield "visible:" + name + ".pop", "cap joint, event only"
        elif name.endswith("_seal") and bind["pop"] == name.removesuffix("_seal") + "_pop":
            yield "visible:" + bind["pop"], "cap joint, event only"


def _shape_target(name, device, field, shapes):
    """Require a real container and its actual volume-dependent surface, or a known drain."""
    if field is None or name not in field.static:
        return False
    descriptor = field.static[name]
    cell = field.s["c"][name]
    target = device._bind.get("level", name + ".level")
    bodies = [s for s in shapes if s.get("name") == name and s.get("shape") == "body"]
    if cell["V"] <= 1e-6 or descriptor["drain"]:
        return not bodies
    return (
        len(bodies) == 1 and bodies[0].get("target") == target and bodies[0]["radius"] > 0 and bodies[0]["height"] > 0
    )


def _stream(world, field, name, device, role):
    """Use the actual tip, receiving container and vertical drop, not the vessel's pouring rim."""
    frame = device._bind[role]
    top = [float(i) for i in world._frame(frame, name)[0]()[0]]
    s, p = device.s, device.p
    if role == "spout":
        into = s["spout_into"]
        kind = field.s["c"][name]["kind"]
    else:
        into = s.get("into", s.get("last_target", s.get("receiver")))
        kind = p.get("kind", "soap" if type(device).__name__ == "S04HandSoap" else "water")
    jet = dict(
        top=top,
        rate_lps=s.get("rate_lps", 0.0),
        into=into,
        pattern=p.get("fx_pattern", "laminar"),
        radius=p.get("fx_radius", 0.011),
    )
    # Reuse the native jet's own impact calculation on a private copy. No field edits.
    scratch = copy(field)
    scratch.jets = {name: jet}
    (item,) = [shape for shape in scratch.shapes() if shape["shape"] == "jet"]
    if role == "spout" or "rate_lps" not in s:
        return dict(shape="stream", name=name, top=item["top"], z=item["z"], kind=kind)
    return item


def _pour(device, name):
    bind = device._bind
    driver = type(device).__name__
    if driver == "Faucet" and "stream" not in bind:
        return "outlet", "flowing"
    if driver == "ElectricKettle" and "stream" not in bind and "spout" in bind:
        return "spout", "spout_pouring"
    # These vessels lack a stream object. Other authored stream meshes remain in charge.
    local = bind.get("stream", "").rsplit("/", 1)[-1]
    if (driver, local) in (("CeladonTeapot", "teapot_stream"), ("SpoutVessel", "kettle_aluminium_stream")):
        return "spout", "spout_pouring"
    if (driver, local) in (
        ("DosePump", "f_mc_shelf2_e_6_stream"),
        ("S04HandSoap", "bath_soap_fresh_stream"),
        ("BrewValve", "tea_press_infuser_stream"),
    ):
        return "outlet", "flowing"
    return None


_FIELD_WATER = frozenset(("lidded_cup", "enamel_mug_lidded", "spittoon", "kettle", "kettle_2", "kettle_aluminium"))
_FIELD_STEAM = frozenset(("lidded_cup", "kettle", "kettle_2", "aquarium_tank"))


def _liquid_ports(world, name, device, field, shapes, frame, assets):
    driver = type(device).__name__
    bind = device._bind
    if _shape_target(name, device, field, shapes):
        level = bind.get("level", name + ".level")
        steam = bind.get("steam", name + ".steam")
        cell = field.s["c"][name]
        if any(cls.__name__ == "LiquidContainer" for cls in type(device).__mro__):
            # A container can move to another room and be renamed. Verify the
            # opening's owner before routing an authored port to field geometry.
            opening = world.frames.get(bind.get("opening"), {})
            owner = assets.get(opening.get("body"))
            if (
                level == name + ".level"
                or (level == name + "_water" and owner in _FIELD_WATER)
                or level.rsplit("/", 1)[-1]
                in (
                    "lidded_cup_water",
                    "enamel_mug_lidded_water",
                    "spittoon_water",
                    "kettle_water",
                    "kettle_aluminium_water",
                )
            ):
                yield "value:" + level, "liquid field: " + name
            if (
                steam == name + ".steam"
                or (steam == name + "_steam" and owner in _FIELD_STEAM)
                or steam.rsplit("/", 1)[-1] in ("lidded_cup_steam", "kettle_steam", "aquarium_steam")
            ):
                key = "visible:" + steam
                hot = cell["V"] > 0.001 and field.temp(name) > device.p["steam_c"] and not device.s["closed"]
                if frame.get(key) == bool(hot):
                    if hot and cell["pos"] is not None:
                        radius = min(0.06, float(field.static[name]["r"]))
                        shapes.append(dict(shape="vapour", name=name, top=list(map(float, cell["pos"])), radius=radius))
                    if not hot or cell["pos"] is not None:
                        yield key, "thermal vapour: " + name
            if assets.get(name + "_tank") == "aquarium_tank" and level == name + "_water" and "value:" + level in frame:
                # The native water mesh starts above the gravel. Send metres from
                # the actual cavity, not the rounded percentage or a second cylinder.
                frame["value:" + level] = next(
                    (s["height"] for s in shapes if s["shape"] == "body" and s.get("name") == name), 0.0
                )
            if driver == "PottedPlant" and "visible:" + bind["soil_wet"] in frame:
                # Absorbed moisture is depicted by the wet-soil material, not a glass of water.
                shapes[:] = [v for v in shapes if not (v["shape"] == "body" and v.get("name") == name)]
    # Some electric kettles have only a rim and no modeled spout. The
    # optional spout channel cannot represent water going over the rim:
    # that separate flow is measured and meshed by the field itself.
    if driver == "ElectricKettle" and "spout" not in bind and "stream" not in bind and "opening" in bind:
        if (
            _shape_target(name, device, field, shapes)
            and not device.s["spout_pouring"]
            and frame.get("visible:" + name + ".stream") is False
        ):
            yield "visible:" + name + ".stream", "no spout; liquid field owns rim stream"
    stream = _pour(device, name)
    if stream:
        role, flag = stream
        key = "visible:" + bind.get("stream", name + ".stream")
        if field is not None and role in bind and flag in device.s and frame.get(key) == bool(device.s[flag]):
            if frame[key] and not any(x.get("name") == name and x["shape"] == "jet" for x in shapes):
                shapes.append(_stream(world, field, name, device, role))
            yield key, "outlet geometry: " + name


def _installed(world, name, device, frame, assets, look):
    driver = type(device).__name__
    bind = device._bind
    if driver == "Heater" and "glow" not in bind:
        parent, _, switch = bind.get("switch", "").rpartition(".")
        control = world.behaviors.get(parent)
        # The bottle warmer's hidden heating plate has no independent indicator.
        if (
            type(control).__name__ == "S06BottleWarmer"
            and switch == "heat_on"
            and control._bind.get("chamber") == bind.get("surface")
        ):
            if "emission:" + control._bind["ring"] in frame:
                yield "emission:" + name + ".glow", "warming ring on controller"
        # Induction heats a pan magnetically. A separate incandescent element
        # would be wrong. Leave the panel's real displays alone.
        if (
            type(control).__name__ == "InductionHob"
            and switch == "active"
            and bind.get("power_level") == parent + ".levels"
        ):
            if bind.get("surface") in control._bind["zones"]:
                yield "emission:" + name + ".glow", "induction heat, not a radiant coil"
    if driver == "Heater" and bind.get("glow") == name + "_glow" and bind.get("valve") == name + "_radiator_valve":
        if assets.get(name + "_radiator") == "radiator" and device.p.get("node") == "room_air":
            yield "emission:" + bind["glow"], "hydronic thermal node; no incandescent emitter"
    if driver == "BrewValve":
        for side in ("upper", "lower"):
            palette = bind.get(side + "_shades", {})
            if (
                len(palette) == 5
                and all("visible:" + v in frame for v in palette.values())
                and side + "_tint" not in bind
            ):
                yield "value:" + name + "." + side + "_tint", "five authored brew shades"
    if driver == "DialScale" and "pointer" in bind and "dial" in bind:
        # Only the unmodified physical pointer; never consume a calibrated
        # cursor explicitly attached to a service's replacement dial.
        needle = bind.get("needle", "")
        head = needle.removesuffix("needle")
        if (needle == name + "_needle" or needle.endswith("kitchen_scale_dial_needle")) and needle not in look.get(
            "targets", {}
        ):
            if all(assets.get(head + part) == "kitchen_scale_dial" for part in ("housing", "dial", "pointer")):
                bodies = [
                    world.model.body(world.model.joint(bind[part]).bodyid[0]).name for part in ("pointer", "dial")
                ]
                if bodies == [head + "pointer", head + "dial"]:
                    yield "value:" + needle, "physical pointer and rotating tare dial"


def _bath(device, name, field, shapes, frame):
    driver = type(device).__name__
    bind = device._bind
    if (
        driver == "S04VanityBasin"
        and bind.get("level") == bind.get("water")
        and _shape_target(name, device, field, shapes)
    ):
        target = bind["level"]
        h = device.s["level_mm"] * 0.001
        filled = device.s["volume_l"] > 1e-4
        if frame.get("visible:" + target) == filled and abs(frame.get("value:" + target, -1) * device.depth - h) < 1e-6:
            # Keep the native bowl shape, setting its surface at the measured
            # section-table waterline rather than nominal cylindrical depth.
            for i, shape in enumerate(shapes):
                if shape["shape"] == "body" and shape.get("name") == name:
                    center = list(shape["center"])
                    center[2] = field.s["c"][name]["pos"][2] - device.depth + h * 0.5
                    shapes[i] = dict(shape, height=h, center=center)
            yield "value:" + target, "section-table waterline"
            yield "visible:" + target, "basin volume"
    if driver == "ToiletFlush":
        bowl = device.p["bowl"]
        shade = device.s["_shade"]
        mask = ["visible:" + name + ".bowl_c" + str(i) for i in range(3)]
        if any("bowl_c" + str(i) in bind for i in range(3)) or shade not in range(3):
            return
        if not all(frame.get(key) == (i == shade) for i, key in enumerate(mask)):
            return
        body = next((i for i, s in enumerate(shapes) if s.get("name") == bowl and s["shape"] == "body"), None)
        if body is None:
            return
        shapes[body] = dict(shapes[body], kind=("water", "urine", "wash_water")[shade])
        for key in mask:
            yield key, "bowl liquid material"
        key = "visible:" + name + ".flush"
        if "flush" not in bind and frame.get(key) == device.s["flushing"]:
            if frame[key]:
                surface = shapes[body]
                center = list(surface["center"])
                center[2] += 0.5 * surface["height"]
                shapes.append(
                    dict(shape="jet", top=center, z=center[2], name=name, pattern="churn", radius=surface["radius"])
                )
            yield key, "bowl water agitation"


# Only these companion displays have a second channel to suppress.
_COMPANIONS = frozenset(
    ("BPMonitor", "FingerOximeter", "AimThermometer", "Clock", "KeypadDisplay", "Intercom", "FanHeater", "SealedCap")
)
_INSTALLED = frozenset(("Heater", "BrewValve", "DialScale"))


def _plan(backend):
    """Resolve fixed scene bindings once. Only live outputs and field shapes vary during a run."""
    sim = getattr(backend, "sim", None)
    if not getattr(sim, "behaviors", None):
        return None
    look = getattr(backend, "scene_look", None) or {}
    assets = {a["body"]: a.get("object") for a in look.get("assets", ())}
    worlds = _providers(sim)
    ports = []
    for world in worlds:
        field = world.fields.get("liquid")
        for name, device in world.behaviors.items():
            if not hasattr(device, "_bind") or not device.outputs:
                continue
            driver = type(device).__name__
            liquid = field if field is not None and "liquid" in device.fields else None
            resolve = getattr(device, "hidden_collision_channels", None)
            if driver in _COMPANIONS or driver in _INSTALLED or resolve is not None or liquid is not None:
                # Resolve asset metadata once per plan. Only the device's
                # current signals and the scene's overrides decide visibility.
                twins = tuple(resolve(assets)) if resolve is not None else ()
                ports.append((world, name, device, driver, liquid, twins))
    return worlds, ports, assets, look, look.get("targets", {})


def physical_state(backend, state, audit=None, *, plan=None):
    """Project a copy of the recorder timeline into commands for the installed hardware."""
    plan = plan if plan is not None else _plan(backend)
    if plan is None:
        return state
    worlds, ports, assets, look, table = plan
    sim = backend.sim
    frame = dict(state)
    if len(worlds) > 1 and not hasattr(sim, "liquid_shapes"):
        # The apartment only exposes its primary room through sim.fields.
        frame["liquid:shapes"] = [
            s for world in worlds if "liquid" in world.fields for s in world.fields["liquid"].shapes()
        ]
    if "liquid:shapes" in frame:
        frame["liquid:shapes"] = list(frame["liquid:shapes"])
    shapes = frame.get("liquid:shapes", [])
    for world, name, device, driver, field, twins in ports:
        choices = []
        if driver in _COMPANIONS:
            choices.extend(_companion(name, driver, device._bind, frame))
        if driver in _INSTALLED:
            choices.extend(_installed(world, name, device, frame, assets, look))
        for key, signal, reason in twins:
            if frame.get(key) == device.s[signal]:
                choices.append((key, reason))
        if field is not None and "liquid:shapes" in frame:
            choices.extend(_bath(device, name, field, shapes, frame))
            choices.extend(_liquid_ports(world, name, device, field, shapes, frame, assets))
        for key, reason in choices:
            # A scene-authored override is a real request, including broken ones.
            if key in frame and key.partition(":")[2] not in table:
                if audit is not None:
                    audit[key] = reason
                del frame[key]
    return frame


def recorded_state(backend, *, plan=None):
    """Capture the same lamp, screen, eye and liquid geometry channels as live cameras."""
    sim = getattr(backend, "sim", None)
    from robocare.render.resident_detail import with_eyes

    state = dict(with_eyes(backend, getattr(sim, "visual_state", None)) or {})
    liquid = (getattr(sim, "fields", None) or {}).get("liquid")
    if hasattr(sim, "liquid_shapes"):
        state["liquid:shapes"] = sim.liquid_shapes()
    elif liquid is not None:
        state["liquid:shapes"] = liquid.shapes()
    return physical_state(backend, state, plan=plan) or None


def _temperature_nodes(sim):
    rooms = getattr(sim, "rooms", None)
    for room, world in rooms.items() if rooms is not None else (("", sim),):
        heat = (getattr(world, "fields", None) or {}).get("heat")
        if heat is not None:
            for name in heat.s["T"]:
                if name not in heat.fixed:
                    key = f"{room}/{name}" if room and not name.startswith(room + "/") else name
                    yield "temperature:" + key, heat, name


def frame_reader(backend):
    """Bind an episode's recorder. Thermometer captions are private to video review."""
    plan = _plan(backend)
    nodes = tuple(_temperature_nodes(getattr(backend, "sim", None)))

    def read():
        state = recorded_state(backend, plan=plan) or {}
        for key, heat, name in nodes:
            state[key] = round(float(heat.s["T"][name]), 1)
        return state

    return read
