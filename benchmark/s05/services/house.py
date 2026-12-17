"""Combined local needs and a separate household destination or light circuit."""

from copy import deepcopy

import numpy as np

from benchmark.home.service import configure
from benchmark.services.measure import held, joint, upright

from .apartment_starts import ITEMS, OPENINGS
from .cross import OPENING, Service
from .safeguards import clear_surface, storage_open


def prepare(b, setup):
    k = int(setup["service"][-2:])
    spec = deepcopy(OPENING)
    spec["stage"].update(OPENINGS[k]["stage"])
    spec["keep"] = list(OPENINGS[k]["keep"])
    configure(b, setup, spec)


def begin(b, setup):
    return Household(b, int(setup["service"][-2:]))


class Household(Service):
    def __init__(self, b, k):
        super().__init__(b, k)
        self.quilt = tuple(
            b.model.body(i).name for i in range(b.model.nbody) if b.model.body(i).name.startswith("s05/bed_quilt_")
        )
        self.fruit = ("s03/ct_apple_body", "s03/ct_persimmon_body", "s03/ct_tangerine_body")
        self.root = b.model.body("s05/rug_rug").id
        self.cabinet = [
            b.model.joint(n).qposadr[0]
            for n in (
                "s05/desk_drawer_left_slide",
                "s05/desk_drawer_right_slide",
                "s05/bedside_drawer_slide",
                "s05/bed_drawer_0_slide",
                "s05/bed_drawer_1_slide",
                "s05/craft_cabinet_drawer_slide",
                "s05/wardrobe_door_a_slide",
                "s05/wardrobe_door_b_slide",
                "s03/console_drawer_slide",
            )
            if not (k == 8 and n == "s05/bedside_drawer_slide")
            and n in {b.model.joint(i).name for i in range(b.model.njnt)}
        ]
        self.state["closed"] = b.data.qpos[self.cabinet].tolist()

    def sample(self, b):
        st = self.state
        k = self.k
        d = b.data
        xyz = lambda n: d.xipos[b.model.body(n).id]
        protected = np.linalg.norm(d.xpos[self.protected] - st["positions"], axis=1)
        bad = (
            b.unstable
            or d.warning.number.any()
            or protected.max() > 0.015
            or joint(b, "shell_door_s05_door") < 1.2
            or np.max(np.abs(d.qpos[self.cabinet] - st["closed"])) > 0.025
        )
        cfg = ITEMS[k]
        info = {}
        if k != 6:
            item = cfg["main"]
            x, y, z = xyz(item)
            if k in (1, 5):
                ok = x > 7.15 and self.bearing(b, item, "s03/entry_bench_bench") and upright(b, item) > 0.9
            elif k == 3:
                ok = self.bearing(b, item, "s02/sideboard_carcass") and upright(b, item) > 0.9
            elif k == 4:
                ok = (
                    x < 1.85
                    and 3.9 < y < 4.52
                    and self.bearing(b, item, "s03/rug_living_rug")
                    and upright(b, item) > 0.9
                )
            elif k == 7:
                bowl = "s03/ct_fruit_bowl_bowl"
                ok = all(
                    np.linalg.norm((xyz(n) - xyz(bowl))[:2]) < 0.115 and xyz(n)[2] > 0.44 for n in (item,) + self.fruit
                )
                contents = (item,) + self.fruit
                ok = ok and all(
                    self.bearing(b, fruit, bowl, *(n for n in contents if n != fruit)) for fruit in contents
                )
            elif k == 8:
                ok = self.bearing(b, item, "s02/table_table") and upright(b, item) > 0.92
            elif k == 9:
                ok = self.bearing(b, item, "s05/desk_desk") and upright(b, item) > 0.92
            else:
                ok = (
                    self.bearing(b, item, "s03/console_carcass")
                    and upright(b, item) > 0.90
                    and xyz("s03/console_tissues_body")[0] < x < xyz("s03/console_calendar_body")[0]
                )
            info["delivery"] = bool(ok)
        for name, spot in cfg["items"]:
            x, y, z = xyz(name)
            if spot in ("p", "q"):
                ok = y > 0.76 and (x < 5.59 if spot == "p" else x > 5.59) and self.bearing(b, name, *self.quilt)
            elif spot in ("a", "b", "c"):
                lo, hi = {"a": (3.4, 3.84), "b": (3.84, 4.16), "c": (4.16, 4.52)}[spot]
                if k == 8 and spot == "b":
                    lo = 3.4  # A ruler nearer the desk end is equally valid.
                ok = lo < x < hi and -0.45 < y < 0.035 and self.bearing(b, name, "s05/rug_rug")
            else:
                support = {
                    "stool": "craft_stool_stool",
                    "chair": "chair_seat",
                    "toy": "toy_basket_hamper",
                    "drawer": "bedside_drawer",
                }[spot]
                ok = self.bearing(b, name, "s05/" + support)
            info[name] = bool(ok)
        # The service room remains awake. Check actual native state, including
        # receiver and settled detents, without exposing these to the solver.
        w = b.sim.rooms["s05"]
        o = w.observables()
        bad |= storage_open(o, bedside_allowed=k == 8)
        if k in (1, 3, 6, 10):
            info["shade"] = all(0.24 <= o[f"s05/curtains_curtain_{a}.open_frac"] <= 0.40 for a in "ab")
        if k in (1, 3, 5):
            info["locked"] = bool(o["s05/craft_cabinet_lock.latched"] and o["s05/craft_cabinet_lock.closed"])
        if k in (3, 10):
            info["bedside"] = bool(o["s05/lamp_bedside.lit"])
        if k in (3, 5, 6):
            info["ceiling"] = not o["s05/ceiling_main.lit"]
        if k == 8:
            info["shut"] = bool(o["s05/bedside_drawer.latched"] and abs(joint(b, "s05/bedside_drawer_slide")) < 0.009)
        if k == 4:
            info["empty"] = clear_surface(b, "s05/desk_book_stand_base", self.masks)
            info["desk"] = bool(o["s05/desk_lamp.lit"])
            info["prop"] = bool(o["s05/book_stand.prop_seated"] and o["s05/book_stand.angle_idx"] == 1)
        if k == 6:
            info["aquarium"] = bool(o["s05/aquarium_light.lit"])
            bad |= not o["s05/aquarium_lid.closed"] or o["s05/feeder.strokes"] > 0
            lights = b.sim.rooms["s03"].behaviors
            info["lounge"] = all(not lights[f"s03/downlights_living_e_{i}"].s["lit"] for i in range(1, 5))
        if k == 7:
            info["tracks"] = all(
                o[f"s05/railway_points_{a}.settled"] and o[f"s05/railway_points_{a}.label"] == "station" for a in "ew"
            )
        if k == 9:
            info["cool"] = bool(o["s05/ac_ac.on"] and o["s05/ac_ac.mode"] == "cool" and o["s05/ac_ac.setpoint_c"] == 24)
            bad |= bool(o["s05/ac_ac.swing"])
        st["checks"] = info
        st["unsafe"] = bool(st["unsafe"] or bad)
        st["complete"] = held(st, "since", all(info.values()) and not st["unsafe"], b.t, 0.40)
