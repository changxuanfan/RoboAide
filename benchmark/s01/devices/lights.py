"""S01's task-opening light presets (openings start with every light on about 90 % of the time, with
exactly one light on 5-10 %, never all dark). The lights and the one_on choices are data/lights.json; this module turns a preset into
the visual state the renderer reads (the same keys as roboaide.render.presets.NIGHT_CASES), to be put over an opening's state.

    from benchmark.s01.devices import lights
    lights.visual_state("all_on")                  # every light of the spec on
    lights.visual_state("one_on", "lamp_bedside")  # only the bedside lamp
Glows (night light, screens, LEDs) are not lights of the spec and are left as the opening has them."""
import json
import os

from roboaide import paths

SPEC = os.path.join(paths.ROOT, "benchmark", "s01", "data", "lights.json")
# light of the spec -> the emission target(s) the renderer switches (presets._lamp_targets / the Lamp behaviours' outputs)
TARGET = {"ceiling_main": "ceiling_main", "ceiling_bed": "ceiling_bed", "ceiling_armchair": "ceiling_armchair", "ceiling_entry": "ceiling_entry", "ceiling_entry2": "ceiling_entry2",
          "bed_head_light": "bed_head_light", "lamp_bedside": "lamp_bedside_bulb", "floor_lamp": "floor_lamp_bulb"}


def spec():
    return json.load(open(SPEC, encoding="utf-8"))


def visual_state(preset="all_on", on=None):
    s = spec()
    names = list(s["lights"])
    if preset == "all_on":
        lit = set(names)
    elif preset == "one_on":
        if [on] not in s["presets"]["one_on"]:
            raise ValueError(f"one_on needs one of {s['presets']['one_on']}, got {on!r}")
        lit = {on}
    else:
        raise ValueError("preset is all_on or one_on (never all dark)")
    return {f"emission:{TARGET[n]}": (1.0 if n in lit else 0.0) for n in names}
