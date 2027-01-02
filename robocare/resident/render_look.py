"""The people's drawn look for Unreal, merged into a scene's look the same way in every room.

    for_scene(scene_look, humans, options) combines the skin materials and the renderer settings.

Without it the renderer draws a person's skins with the plain MuJoCo rgba (bald, flat grey, eyebrow cards). A room adapter calls it
when its images are "lumen", for the resident and every household member it built. The MuJoCo images need none of it.
"""

import os

from robocare.render import DEFAULT_LUMEN_CACHE_GIB, DEFAULT_RENDER_CACHE


def for_scene(scene_look, humans, options):
    """Apply the same renderer settings in a room and in the full home, including unoccupied rooms."""
    machine = dict(
        cache_gb=options.get("render_cache_gb", DEFAULT_LUMEN_CACHE_GIB), device=options.get("render_device", "auto")
    )
    return with_people(scene_look, humans, options.get("render_cache"), machine)


def with_people(scene_look, humans, render_cache=None, machine=None):
    """scene_look (not changed) with the skins of every human in humans (textures, materials, texture coordinates, head detail:
    Human.look) merged into "skins"; the texture coordinates are stored under <render cache>/skin_uv (render_cache None: the default
    render cache). machine: the render machine settings (cache_gb, device) for rooms whose options carry them; they are written with
    cache_dir = the render cache."""
    cache = os.path.abspath(render_cache) if render_cache else str(DEFAULT_RENDER_CACHE)
    look = dict(scene_look or {})
    skins = dict(look.get("skins") or {})
    for h in humans:
        skins.update(h.look(cache_dir=os.path.join(cache, "skin_uv")))
    look["skins"] = skins
    if machine is not None:
        look["machine"] = dict(
            look.get("machine") or {},
            cache_dir=cache,
            cache_gb=float(machine["cache_gb"]),
            device=str(machine["device"]),
        )
    return look
