"""The shell's look fragment: texture bindings of its materials (the design kit's library materials), the sky portals of its
exterior glazed openings, and the frame offset that keeps the shared exterior (panorama backdrop) where it is in the home frame
when a room is built in its local frame."""

import copy
import json
import os

from robocare import paths


def _texture(name, root):
    """look["textures"] entry for one kit material (assets/library/materials/<name>/material.json, key look_textures)."""
    f = os.path.join(root, name, "material.json")
    if not os.path.exists(f):
        return None
    with open(f, encoding="utf-8") as fh:
        m = json.load(fh)
    t = dict(m.get("look_textures") or {})
    if not t:
        return None
    base = os.path.dirname(os.path.dirname(root))  # .../assets (look_textures paths start with library/)
    for k in ("diff", "rough", "nor"):
        if k in t and not os.path.isabs(t[k]):
            p = os.path.join(base, t[k])
            t[k] = p if os.path.exists(p) else os.path.join(root, name, os.path.basename(t[k]))
    return t


def environment(home, hdri=None):
    """The world environment from home.json `exterior.panorama` ({"hdri", "fallback", "rotation_deg"}, paths under assets/library):
    the panorama at infinite distance, so every window sees one consistent world. hdri: an explicit file (preview)."""
    pano = home.get("exterior", {}).get("panorama", {}) or {}
    path = hdri
    if path is None:
        for key in ("hdri", "fallback"):
            if pano.get(key) and os.path.exists(os.path.join(paths.LIBRARY, pano[key])):
                path = os.path.join(paths.LIBRARY, pano[key])
                break
    if pano and not (path and os.path.exists(path)):
        raise FileNotFoundError(
            f"the exterior panorama home.json names is not in the pack: {pano.get('hdri')} (or {pano.get('fallback')})"
        )
    return dict(
        hdri=path if path and os.path.exists(path) else None, wanted=pano.get("hdri"), rot=pano.get("rotation_deg")
    )


def fragment(names, portals, offset=(0.0, 0.0), materials=None, env=None):
    """names: the shell's material names; materials: folder of the kit's library materials (default assets/library/materials)."""
    f = _fragment(sorted(names), portals, offset, materials or os.path.join(paths.LIBRARY, "materials"))
    f["environment"] = env or {}
    return f


# Map shell finishes to shared library materials.
KIT_ALIAS = dict(
    lawn="ext_lawn",
    hedge_leaf="ext_hedge_leaf",
    paving_stone="ext_stone_paving",
    render_stucco_warm="ext_render_warm",
    tile_outdoor_terracotta="ext_tile_porcelain",
    context_paint="paint_warm_white",
    stone_sill="travertine_honed",
    band_white="paint_white",
    neighbour_render="ext_render_warm",
    planter_render="ext_render_warm",
    bark="ext_bark_plane",
    gravel="ext_gravel",
)


def _fragment(names, portals, offset, root):
    tex, missing = {}, []
    for n in names:
        t = _texture(n, root) or _texture(KIT_ALIAS.get(n, n), root)
        if t:
            t["space"] = (
                "world"  # every piece of one face shares the mapping origin (materials map by coordinates; murals assume z = 0 at the floor)
            )
            tex["shell_" + n] = t
        else:
            missing.append(n)
    return dict(textures=tex, portals=list(portals), offset=list(offset), _missing=missing)


def merge(look, frag):
    """Apply a shell fragment to a room's look (after presets.s01_look): bind textures, replace S01's window portal with this
    room's portals, and move the panorama backdrop by the frame offset (single-room mode builds in the local frame)."""
    look = copy.deepcopy(look)
    look.setdefault("textures", {}).update(frag.get("textures", {}))
    look["lights"] = [L for L in look.get("lights", []) if L.get("name") != "sky_portal"] + list(
        frag.get("portals", [])
    )
    # the exterior: the panorama as the world environment at infinite distance (no projection onto a surface fitted to one window);
    # without the file in the pack the preset's environment image stays, and look["environment_note"] says which image is used
    look.pop("backdrop", None)
    env = frag.get("environment") or {}
    if env.get("hdri"):
        look["hdri"] = env["hdri"]
        if env.get("rot") is not None:
            look["hdri_rot"] = env["rot"]
    look["environment_note"] = dict(
        used=look.get("hdri"), rot=look.get("hdri_rot"), strength=look.get("hdri_strength"), wanted=env.get("wanted")
    )
    return look
