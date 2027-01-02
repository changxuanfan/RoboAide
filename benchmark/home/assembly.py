"""Include a room in HOME using its own builder, lighting and physical rules."""

import importlib
import re

from benchmark.composition import glow_state, lights_check
from benchmark.objects import place


def local(room, time="day", *, plan_cut=None, objects=(), **opening):
    """The room's scene in home mode, made with the room's own physics rule switches on (room_state.json "physics_rules")."""
    from robocare.physics import table_rules

    rules = table_rules.room_rules(room)
    with table_rules.scoped(rules):
        if room in ("s01", "s04"):
            opening["plan_cut"] = plan_cut
        out = _local(room, time, **opening)
        place(out, objects)
    if rules and isinstance(out, dict) and isinstance(out.get("scene"), dict):
        table_rules.tag_scene(out["scene"], rules)
    return out


def _local(room, time="day", **opening):
    out = importlib.import_module(f"benchmark.{room}.assembly").compose(time=time, **opening)
    if isinstance(out.get("look"), dict) and out["look"].get("targets"):  # lit lights' glows start lit (glow_state)
        glow_state(room, out["look"])
        if "lights" in out:
            out["lights"] = lights_check(room, out["look"], opening.get("lights"))
    _drop_dangling_contacts(out)
    duplicates = out["scene"].pop("duplicates", ())
    if duplicates:
        out.setdefault("gaps", []).append(
            f"repeated equality names dropped (room code adds them twice): {sorted(set(duplicates))[:8]}"
        )
    miss = [x for x in out.get("skipped", []) if x.startswith("not in the pack")]
    if miss:
        out.setdefault("gaps", []).append(
            f"{len(miss)} layout rows name objects that are not published yet: {miss[:8]}"
        )
    return out


def _drop_dangling_contacts(out):
    """Contact exclusions and pairs naming a body that home mode left out (a room's own copy of a kit fixture the shell places,
    a stand-in enclosure) would stop the compile: drop them and list them."""
    sc = out.get("scene")
    if not sc or not sc.get("contact"):
        return
    world = sc.get("world", "")
    world = world if isinstance(world, str) else "".join(world)
    bodies = set(re.findall(r'<body[^>]*\sname="([^"]+)"', world))
    dropped = []

    def keep(mo):
        el = mo.group(0)
        if all(r in bodies for r in re.findall(r'body[12]="([^"]+)"', el)):
            return el
        dropped.append(el)
        return ""

    pat = r"<(?:exclude|pair)\b[^>]*/>"
    c = sc["contact"]
    sc["contact"] = re.sub(pat, keep, c) if isinstance(c, str) else [re.sub(pat, keep, x) for x in c]
    # an exclusion against a room's own copy of a shell fixture (row `<opening id>`, bodies `<opening id>_<part>`) is carried over to
    # the shell's instance (`shell_<opening id>_<part>`, unprefixed) after attachment in room.build
    out["home_excludes"] = []
    for el in dropped:
        refs = re.findall(r'body[12]="([^"]+)"', el)
        if len(refs) == 2:
            a, b = refs
            if a in bodies and b not in bodies:
                out["home_excludes"].append((a, "shell_" + b))
            elif b in bodies and a not in bodies:
                out["home_excludes"].append((b, "shell_" + a))
    if dropped:
        out.setdefault("skipped", []).append(
            f"{len(dropped)} contact exclusions naming bodies left out in home mode: "
            + "; ".join(re.sub(r"\s+", " ", d)[:120] for d in dropped[:6])
        )


# ------------------------------------------------------------------------------------------------------------- look: prefix + offset
def prefix_look(look, prefix, offset):
    """A room's look in home names and frame: bodies, lights, targets, states, textures get the room prefix (as MjSpec.attach gives the
    model); lights without a parent body move by the room's offset."""
    ox, oy = offset
    p = prefix
    out = {}
    out["assets"] = []
    for a in look.get("assets", []):
        a = dict(a, body=p + a["body"])
        if a.get("states"):
            a["states"] = [dict(e, joint=p + e["joint"]) if e.get("joint") else e for e in a["states"]]
        out["assets"].append(a)
    out["lights"] = []
    for L in look.get("lights", []):
        L = dict(
            L, name=p + str(L.get("name", "light")), _offset=(ox, oy)
        )  # build.resolve_lights(): body-relative or shifted
        if L.get("parent"):
            L["parent"] = p + L["parent"]
        if L.get("unblock"):
            L["unblock"] = p + L["unblock"]
        out["lights"].append(L)
    if look.get("object_displays"):
        out["object_displays"] = {}
        for key, parts in look["object_displays"].items():
            kind, name = key.split(":", 1)
            out["object_displays"][f"{kind}:{p}{name}"] = [dict(t, body=p + t["body"]) for t in parts]
    out["targets"] = {}
    for name, specs in (look.get("targets") or {}).items():
        out["targets"][p + name] = [
            dict(
                s,
                **({"body": p + s["body"]} if s.get("body") else {}),
                **({"light": p + s["light"]} if s.get("light") else {}),
            )
            for s in specs
        ]
    out["state0"] = {}
    for k, v in (look.get("state0") or {}).items():
        kind, _, name = k.partition(":")
        out["state0"][f"{kind}:{p}{name}" if name else k] = v
    out["textures"] = {p + k: v for k, v in (look.get("textures") or {}).items()}
    out["images"] = dict(look.get("images") or {})
    out["material_fx"] = [dict(f, body=p + f["body"]) if f.get("body") else f for f in look.get("material_fx", [])]
    out["hidden"] = [p + h for h in look.get("hidden", [])]
    return out
