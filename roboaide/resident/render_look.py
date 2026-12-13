"""The people's drawn look for the Blender image backend, merged into a scene's look the same way in every room.

    with_people(scene_look, humans, render_cache=None, machine=None)   scene_look with every person's skins (Human.look) in "skins"

Without it the renderer draws a person's skins with the plain MuJoCo rgba (bald, flat grey, eyebrow cards). A room adapter calls it
when its images are "blender", for the resident and every household member it built. The MuJoCo images need none of it.
"""
import os


def with_people(scene_look, humans, render_cache=None, machine=None):
    """scene_look (not changed) with the skins of every human in humans (textures, materials, texture coordinates, head detail:
    Human.look) merged into "skins"; the texture coordinates are stored under <render cache>/skin_uv (render_cache None: the default
    render cache). machine: the render machine settings (cache_gb, device) for rooms whose options carry them; they are written with
    cache_dir = the render cache."""
    from roboaide.render import DEFAULT_RENDER_CACHE
    cache = os.path.abspath(render_cache) if render_cache else str(DEFAULT_RENDER_CACHE)
    look = dict(scene_look or {})
    skins = dict(look.get("skins") or {})
    for h in humans:
        skins.update(h.look(cache_dir=os.path.join(cache, "skin_uv")))
    look["skins"] = skins
    if machine is not None:
        look["machine"] = dict(cache_dir=cache, cache_gb=float(machine["cache_gb"]), device=str(machine["device"]))
    return look
