"""Collisions between the parts of one object: the rules and the MJCF they produce.

Scene.put calls contact_xml().

Approach ("collide by default, exclude only the pairs with a reason"):
  1. The per-object table benchmark/s01/data/selfcollide.json was derived with the rules below from a scan (the true distance
     mj_geomDistance of every pair of collision pieces at rest and in the settled poses of the five starting states, over the full
     travel of every joint, a little past both ends of the travel, and in the hand-over pose of the screw-cap stand-ins).
  2. Each pair of collision pieces is classified:
       collide  no overlap (at most 0.02 mm of contact at rest and over the full travel): collides as usual.
       stop     no overlap at rest, but the joint travel lets them press in (lids, flaps and handles with more travel than the real
                thing): collides as usual and stops on contact, as the real object does.
       seat     overlaps at rest (parts plugged into a seat or nested, or a part placed wrongly): this pair of pieces is excluded;
                overlaps beyond 1 mm go on the list of asset fixes. Pairs of pieces that do not overlap still collide, so lids and
                flaps still block.
       design   overlaps or touches over the whole travel (hinge pin and bushing, slide rails, the load face of a caster swivel, a
                clip in its slot, links of one mechanism): this pair of pieces is excluded. Friction on such faces is the joint's
                damping and dry friction; a contact would count it twice and jam under load (the care bed's caster swivel mount
                against the frame could not turn under 955 N with collision on).
       jam      no overlap at rest, but the joint passes into the part mid-travel and collision would jam the mechanism (the travel
                passes through a part): excluded and listed as an asset fix.
       twin     the screw-cap stand-in (free_collide of ThreadedCap) and the jointed cap with the parts that open with it: only one
                of them collides at any time, so the body pair is excluded.
       lateral  pairs that overlap in the travel or past a limit but whose contact would push sideways to the joint motion where they are
                deepest (it cannot stop the joint and its friction jams it): excluded.
       idle     parent-child pairs that never overlap anywhere in the travel or past the limits (they cannot block anything), and
                adjacent links of a ball-joint chain (the joint's cone limit is the bend limit): no pair written.
       keep     bodies whose collision the behaviour layer switches (the real cap of a screw cap, parts), exclusions the asset
                registers itself (collide_exclude in the meta), non-parent-child pairs that always collided: as they are.
  3. Written as MJCF:
       parent and child bodies (the engine's parent-child filter skips them): an explicit <pair> for each collide / stop pair of
       pieces (only those within 5 mm of each other somewhere in the travel).
       non-parent-child body pairs of objects that are otherwise excluded as a whole: nothing when all their pairs are collide /
       stop (dynamic collision); when some pairs of pieces are excluded, an <exclude> for the body pair and an explicit <pair> for
       each remaining collide / stop pair of pieces.
       stand-ins: <exclude>.
  A negative margin is not used as a "tolerance": MuJoCo 4.0.1's convex (mesh) collision with a negative pair margin that is deeper
  than the actual overlap creates contacts with dist = overlap + margin that do produce force (measured; primitive boxes do not
  have this problem), so pairs that overlap at rest can only be excluded.
Explicit pairs do not inherit the contact parameters of their pieces (XML reference contact/pair), so they are computed here from the
<geom> attributes this object actually writes, by the engine's mixing rule (modeling.rst "Contact parameters": the higher priority
wins; otherwise condim and friction take the maximum (fricmix "max"), solref / solimp are mixed in series (solmix "series";
materials.series_solref / series_solimp, ports of the engine's own code).
Explicit pairs bypass contype / conaffinity, so bodies whose collision the behaviour layer switches off (parked stand-ins, real
caps) are in no explicit pair; pieces whose collision bits a scene turned off in an instance are skipped too.
"""

import json
import os
import warnings
import xml.etree.ElementTree as ET

from robocare.paths import ROOT

TABLE = os.path.join(
    ROOT, "benchmark", "s01", "data", "selfcollide.json"
)  # S01's table; every room has its own (room_tables)

PAIR_SOLREF = None  # one solref for every explicit self pair; None = the mixed material value. A 3 ms contact stopped a slammed lid from sinking into
# its own thin walls in 4 of 6 drop cases but was never run through the full regression.


# ------------------------------------------------------------------------------------------------ table
_T = {}


def room_tables():
    """Every room's table: benchmark/<room>/data/selfcollide.json, S01's first. A room adds rows for its own objects in its own file;
    S01's file is never written by another room."""
    bench = os.path.join(ROOT, "benchmark")
    rooms = (
        sorted(d for d in os.listdir(bench) if os.path.isfile(os.path.join(bench, d, "data", "selfcollide.json")))
        if os.path.isdir(bench)
        else []
    )
    paths = [os.path.join(bench, d, "data", "selfcollide.json") for d in rooms]
    return sorted(paths, key=lambda p: p != TABLE)


def table(path=None):
    """One table file (path given), or the union of every room's table (path None: what scenes use). In the union an object has at
    most one row: a row for the same object in two rooms' files is an error, so no room can change another room's rules (S01's
    rows stay as they are)."""
    key = path or "<all rooms>"
    if key not in _T:
        if path is not None:
            if os.path.exists(path):
                with open(path) as f:
                    _T[key] = json.load(f)
            else:
                _T[key] = {"assets": {}}
        else:
            merged, where = {"assets": {}}, {}
            for p in room_tables():
                t = table(p)
                if "meta" in t:
                    if "meta" not in merged:
                        merged["meta"] = t["meta"]
                    elif t["meta"].get("rule_version") != merged["meta"].get("rule_version"):
                        raise ValueError(
                            f"selfcollide: {p} was made with rule version {t['meta'].get('rule_version')}, "
                            f"{where.get('meta')} with {merged['meta'].get('rule_version')}"
                        )
                    where.setdefault("meta", p)
                for name, row in t["assets"].items():
                    if name in merged["assets"]:
                        raise ValueError(f"selfcollide: {name} has a row in both {where[name]} and {p}")
                    merged["assets"][name], where[name] = row, p
            _T[key] = merged
    return _T[key]


def signature(meta):
    """Fingerprint of an object's structure: bodies, parents, joint types and ranges, collision piece names. When a rebuilt asset
    changes a name or range, its table row is void (falls back to excluding the whole object, with a warning)."""
    import hashlib

    parts = []
    for k in sorted(meta["bodies"]):
        b = meta["bodies"][k]
        j = b.get("joint") or {}
        parts.append(
            f"{k}|{b['parent']}|{j.get('type')}|{j.get('range')}|{','.join(b['collision'])}|{len(b.get('prims', ()))}|"
            f"{len((b.get('collision_shell') or {}).get('triangles', ()))}"
        )
    return hashlib.sha1("\n".join(parts).encode()).hexdigest()[:16]


def geom_names(meta):
    """{collision piece name (without prefix): body name}, matching the names Asset.body_xml writes."""
    out = {}
    for k, b in meta["bodies"].items():
        for c in b["collision"]:
            out[c] = k
        for i in range(len((b.get("collision_shell") or {}).get("triangles", ()))):
            out[f"{k}_shell{i}"] = k
        for i in range(len(b.get("prims", ()))):
            out[f"{k}_prim{i}"] = k
    return out


def weld_groups(meta, fixed):
    """{body: weld group}. A child body without a joint is in its parent's group; with fixed=True every root is welded to the
    world and belongs to "world"."""
    B = meta["bodies"]
    out = {}
    for k in B:
        r = k
        while B[r]["parent"] and not B[r].get("joint"):
            r = B[r]["parent"]
        out[k] = "world" if (fixed and not B[r]["parent"]) else r
    return out


def world_filter_excludes(meta, fixed):
    """The root / direct-child body pairs of an object whose root is welded to the world (fixed=True). MuJoCo's parent filter skips
    a pair whose parent has weldid 0 (welded to the world), so with fixed=True a sash collides with its frame, a door with its
    carcass, a drawer with its case; parts modelled 10-12 mm inside the frame then jam at about 1e7 N. Asset.contact_xml() already
    excludes every parent-child pair and every room builder adds it, so in a room these are duplicates (no change, measured
    over all jointed assets of s01-s06 and the shared pack); they protect a bench or test that adds only this fragment.
    Wider weld-group excludes (a moving part against bodies welded to the root) were measured and left out: they remove the
    contact that holds door_slider's damper_close at rest and the rest contacts of door_glass_kitchen's leaves on their stops.
    Returns sorted (root, child) pairs; empty for a free object (the engine's filter applies)."""
    if not fixed:
        return []
    B = meta["bodies"]
    return sorted(tuple(sorted((b["parent"], k))) for k, b in B.items() if b["parent"] and not B[b["parent"]]["parent"])


# ------------------------------------------------------------------------------------------------ MJCF
_DEF = None


def _defaults():
    global _DEF
    if _DEF is None:
        from robocare.physics.model import PHYSICS

        _DEF = dict(
            friction=(1.0, 0.005, 0.0001),
            condim=3,
            solref=tuple(float(x) for x in PHYSICS["solref"].split()),
            solimp=tuple(float(x) for x in PHYSICS["solimp"].split()),
            priority=0,
            margin=0.0,
            gap=0.0,
        )
    return _DEF


def _geom_params(body_xml):
    """Read each collision piece's contact attributes from the <body> fragment this object wrote (missing ones take the defaults
    of the model head, PHYSICS in model.py)."""
    D = _defaults()
    out = {}
    root = ET.fromstring("<w>" + body_xml + "</w>")
    for g in root.iter("geom"):
        n = g.get("name")
        if not n:
            continue
        f = [float(x) for x in g.get("friction", "").split()] or list(D["friction"])
        f = (f + list(D["friction"])[len(f) :])[:3]
        out[n] = dict(
            friction=tuple(f),
            condim=int(g.get("condim", D["condim"])),
            solref=tuple(float(x) for x in g.get("solref", "").split()) or D["solref"],
            solimp=tuple(float(x) for x in g.get("solimp", "").split()) or D["solimp"],
            priority=int(g.get("priority", D["priority"])),
            margin=float(g.get("margin", D["margin"])),
            gap=float(g.get("gap", D["gap"])),
            off=g.get("contype", "1") == "0" and g.get("conaffinity", "1") == "0",
        )
    return out


def mix(a, b):
    """The parameters the engine uses for a dynamic contact of two collision pieces (modeling.rst "Contact parameters").
    Returns dict(condim, friction(5), solref, solimp, margin, gap)."""
    if a["priority"] != b["priority"]:
        h = a if a["priority"] > b["priority"] else b
        condim, fr, sref, simp = h["condim"], h["friction"], h["solref"], h["solimp"]
    else:
        condim = max(a["condim"], b["condim"])
        fr = tuple(max(x, y) for x, y in zip(a["friction"], b["friction"]))
        from robocare.physics.materials import series_solimp, series_solref

        sref, simp = series_solref(a["solref"], b["solref"]), series_solimp(a["solimp"], b["solimp"])
    return dict(
        condim=condim,
        friction=(fr[0], fr[0], fr[1], fr[2], fr[2]),
        solref=sref,
        solimp=simp,
        margin=a["margin"] + b["margin"],
        gap=a["gap"] + b["gap"],
    )


def _fmt(v):
    return " ".join(f"{x:.6g}" for x in v)


def contact_xml(asset, prefix, fixed=False, body_xml="", path=None):
    """Used by Scene.put. Returns the fragment to append to <contact> (exclude and pair).
    asset: Asset; prefix: instance prefix (without underscore); fixed: whether the root is welded to the world; body_xml: the <body>
    fragment this instance just wrote (read for the pieces' contact attributes).
    Pairs between two bodies the asset excludes itself (collide_exclude in its meta, written by Asset.contact_xml) are left out:
    an explicit pair would bypass that exclude.
    When the object is not in the table or its fingerprint does not match (the asset changed), falls back to excluding the whole
    object, with a warning. A self_collide object falls back to no table rules (only the parent filter); a fingerprint mismatch
    warns for it too, a missing row does not."""
    meta = asset.meta
    B = meta["bodies"]
    P = prefix + "_"
    if len(B) < 2:
        return ""
    row = table(path)["assets"].get(asset.name)
    if row is None or row.get("signature") != signature(meta):
        if row is not None and meta.get("self_collide"):
            # A self_collide object keeps colliding with itself on a void row, but the row's rules (jam / seat / design / stop
            # excludes and pairs) are dropped; say so, as for any other object (a missing row stays silent: most self_collide
            # objects have none on purpose).
            warnings.warn(
                f"selfcollide: {asset.name} differs in structure from its table row (the asset changed; rerun the scan and table)"
                f", self_collide: no table rules applied",
                stacklevel=2,
            )
        if 2 < len(B) <= 40 and not meta.get("self_collide"):
            warnings.warn(
                f"selfcollide: {asset.name} {'is not in the table' if row is None else 'differs in structure from its table row (the asset changed; rerun the scan and table)'}"
                f", excluded as a whole",
                stacklevel=2,
            )
            ks = list(B)
            pairs = [
                (ks[i], ks[k])
                for i in range(len(ks))
                for k in range(i + 1, len(ks))
                if B[ks[i]]["parent"] != ks[k] and B[ks[k]]["parent"] != ks[i]
            ]
        else:
            pairs = []
        have = {tuple(sorted(x)) for x in pairs}
        pairs += [
            x for x in world_filter_excludes(meta, fixed) if x not in have
        ]  # the parent filter a fixed root loses
        return "".join(f'<exclude body1="{P}{a}" body2="{P}{b}"/>' for a, b in pairs)
    gb = geom_names(meta)
    weld = weld_groups(meta, fixed)
    gp = _geom_params(body_xml) if body_xml else {}
    out = []
    have = set()
    for a, b, reason in row["exclude_bodies"]:
        # A single-joint scan treats a rack sliding through a closed dishwasher
        # door as an unavoidable jam. Here the door and both racks move. Keep
        # their normal contact so one part can stop or push back the other.
        if (
            asset.name == "dishwasher_integrated"
            and row["signature"] == "eb478219a549a398"
            and reason == "part"
            and a == "door"
            and b in ("rack_up", "rack_low")
        ):
            continue
        out.append(f'<exclude body1="{P}{a}" body2="{P}{b}"/>')
        have.add(tuple(sorted((a, b))))
    for a, b in world_filter_excludes(
        meta, fixed
    ):  # the parent filter a fixed root loses; explicit pairs below still act
        if (a, b) not in have:
            out.append(f'<exclude body1="{P}{a}" body2="{P}{b}"/>')
    own = {
        frozenset(x) for x in meta.get("collide_exclude") or ()
    }  # the asset's own excludes (Asset.contact_xml) win over the table
    for g1, g2, _ in row["pairs"]:
        if (
            weld[gb[g1]] == weld[gb[g2]]
        ):  # between two roots fixed to the world, or parts welded together: neither moves, skipped
            continue
        if frozenset((gb[g1], gb[g2])) in own:  # an explicit pair would bypass the asset's <exclude>
            continue
        a, b = gp.get(P + g1), gp.get(P + g2)
        if a is None or b is None or a["off"] or b["off"]:
            continue  # pieces with collision off in this instance (the scene changed the bits): skipped, a pair would bypass the bits
        c = mix(a, b)
        if PAIR_SOLREF:
            c["solref"] = PAIR_SOLREF
        out.append(
            f'<pair geom1="{P}{g1}" geom2="{P}{g2}" condim="{c["condim"]}" friction="{_fmt(c["friction"])}" solref="{_fmt(c["solref"])}" '
            f'solimp="{_fmt(c["solimp"])}" margin="{c["margin"]:.6g}" gap="{c["gap"]:.6g}"/>'
        )
    return "".join(out)
