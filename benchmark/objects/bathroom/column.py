"""The thermostatic shower column (S04): behaviour of its mixer bar.

Mixer bar (asset shower_column_thermostatic): a thermostat dial on the left end, a flow/diverter lever on the right end, and a red
safety button on the dial's face. The dial sets the outlet temperature (20-50 °C over its travel); a mechanical stop holds it at
38 °C: it can be turned past only while the button is pressed in (the scald guard of thermostatic mixers, EN 1111). Once past,
it stays where it is turned; turned back below 38 °C the stop re-engages. The lever is off in the middle; turned down toward the
wall (negative) it feeds the overhead rain head, turned up (positive) the hand shower, the further the more water.
The water falls from the outlet in use into whatever is below (liquid field: a container, or the floor as a wet patch) and is
drawn by water_fx (spray / bundle patterns).
"""

import math
import os

import numpy as np

from robocare import paths
from robocare.behaviors.core import Behavior, In, Obs, Out, register


@register
class S04ThermoShower(Behavior):
    """Thermostatic bar mixer with a 38 °C safety stop (button to pass), a flow/diverter lever and two outlets."""

    every_s = 0.01
    fields = ("liquid",)
    contract = (
        "Asset shower_column_thermostatic: hinge dial (0 = coldest), slide button (0 = out), hinge lever (0 = off, negative "
        "overhead, positive hand shower); frames head_spray (overhead) and the hand shower's spray, the hand shower's dock point "
        "and the holder's cradle."
    )
    inputs = dict(
        dial=In("joint_pos", "thermostat dial"),
        button=In("joint_pos", "safety button"),
        lever=In("joint_pos", "flow/diverter lever"),
        head=In("frame_pose", "overhead rain head spray face"),
        hand=In("frame_pose", "hand shower spray face"),
        dock=In("frame_pose", "hand shower dock point (on the handle)"),
        cradle=In("frame_pose", "slide holder cradle"),
    )
    outputs = dict(
        dial_range=Out(
            "joint_range", "dial limits: up to the 38 °C stop unless the button is held or the dial is past it"
        )
    )
    params = dict(
        t_min=(20.0, "°C", "dial at 0"),
        t_max=(50.0, "°C", "dial at its far end"),
        stop_c=(38.0, "°C", "safety stop"),
        press_frac=(0.6, "", "button pressed beyond this fraction of its travel"),
        dead_deg=(8.0, "°", "lever dead band around off"),
        hand_lps=(0.15, "L/s", "hand shower, lever fully up (9 L/min)"),
        head_lps=(0.20, "L/s", "rain head, lever fully down (12 L/min)"),
        dock_tol=(0.025, "m", "hand shower counts as docked within this of the cradle"),
        fx=(True, "", "publish the jets for water_fx"),
        hand_face_r=(0.050, "m", "hand shower spray face radius"),
        head_face_r=(0.115, "m", "rain head spray face radius"),
    )
    observables = dict(
        set_c=Obs("float", "°C", "temperature the dial is set to"),
        stop_engaged=Obs("bool", "", "the 38 °C stop holds the dial"),
        past_stop=Obs("bool", "", "dial set above 38 °C"),
        override_count=Obs("int", "times", "times the dial was taken past 38 °C"),
        button_pressed=Obs("bool", "", "safety button held in"),
        water_on=Obs("bool", "", "water running"),
        outlet=Obs("str", "", "off / hand / overhead"),
        flow_lps=Obs("float", "L/s", "flow now"),
        water_c=Obs("float", "°C", "temperature of the running water (thermostatic: the set temperature)"),
        hand_docked=Obs("bool", "", "hand shower in its holder"),
        delivered_l=Obs("float", "L", "water delivered"),
        landed=Obs("str", "", "container that caught the water last, empty on the floor"),
    )

    def setup(self, info):
        d = info["dial"]
        self.lo, self.hi = d["range"]
        self.k = (self.p["t_max"] - self.p["t_min"]) / (self.hi - self.lo)
        self.q_stop = self.lo + (self.p["stop_c"] - self.p["t_min"]) / self.k
        self.b0, self.b1 = info["button"]["range"]
        self.l0, self.l1 = info["lever"]["range"]
        q = float(d["pos"])
        past = q > self.q_stop + 1e-3
        self.s.update(
            set_c=self._c(q),
            stop_engaged=not past,
            past_stop=past,
            override_count=0,
            button_pressed=False,
            water_on=False,
            outlet="off",
            flow_lps=0.0,
            water_c=self._c(q),
            hand_docked=True,
            delivered_l=0.0,
            landed="",
        )
        return dict(dial_range=(self.lo, self.hi) if past else (self.lo, self.q_stop))

    def _c(self, q):
        return self.p["t_min"] + self.k * (q - self.lo)

    def step(self, inp, dt):
        p, s, lq = self.p, self.s, self.f["liquid"]
        q = float(inp["dial"])
        pressed = (float(inp["button"]) - self.b0) / (self.b1 - self.b0) > p["press_frac"]
        tol = math.radians(0.6)
        if (
            not s["past_stop"] and q > self.q_stop + tol and pressed
        ):  # passed with the button held (without it the limit pushes back)
            s["past_stop"] = True
            s["override_count"] += 1
        elif s["past_stop"] and q < self.q_stop - tol:
            s["past_stop"] = False
        free = pressed or s["past_stop"]
        s.update(set_c=self._c(q), button_pressed=pressed, stop_engaged=not free)
        a = math.degrees(float(inp["lever"]))
        span = max(abs(math.degrees(self.l0)), abs(math.degrees(self.l1))) - p["dead_deg"]
        frac = min(max((abs(a) - p["dead_deg"]) / span, 0.0), 1.0)
        outlet = "off" if frac <= 0 else ("hand" if a > 0 else "overhead")
        rate = frac * (p["hand_lps"] if outlet == "hand" else p["head_lps"])
        jets = lq.__dict__.setdefault("jets", {}) if p["fx"] else {}
        for o in ("hand", "overhead"):
            jets.pop(f"{self.name}_{o}", None)
        if rate > 0:
            pos, R = inp["hand"] if outlet == "hand" else inp["head"]
            lit = rate * dt
            landed = lq.stream(pos, lit, s["set_c"]) or ""
            s["delivered_l"] += lit
            s["landed"] = landed
            if p["fx"]:
                jets[f"{self.name}_{outlet}"] = dict(
                    top=[float(x) for x in pos],
                    rate_lps=rate,
                    temp_c=s["set_c"],
                    into=landed,
                    pattern="spray" if outlet == "hand" else "bundle",
                    radius=p["hand_face_r"] if outlet == "hand" else p["head_face_r"],
                )
        dk, cr = inp["dock"][0], inp["cradle"][0]
        s.update(
            water_on=rate > 0,
            outlet=outlet,
            flow_lps=rate,
            water_c=s["set_c"],
            hand_docked=bool(np.linalg.norm(np.asarray(dk) - np.asarray(cr)) < p["dock_tol"]),
        )
        return dict(dial_range=(self.lo, self.hi) if free else (self.lo, self.q_stop))


COLUMN, HAND = "shower_column_thermostatic", "shower_hand_slim"
COLUMN_PREFIX, HAND_PREFIX = "shower_column", "shower_hand"
TWIN, TWIN_PREFIX = "head_rain_twin", "shower_head_twin"  # the column's hose tether names body shower_hand_hand


def place_column(scene, row):
    """Layout step `column`: the column fixed on the wall (origin = its wall-plane point, yaw), the hand shower free and docked in
    the slide holder's cradle (the pose the column's meta records), so the hose tether holds at qpos0. The last two hose links and
    the hand shower touch at the hose nut by design: that body pair is excluded."""
    from scipy.spatial.transform import Rotation as R

    from robocare.physics.asset import Asset

    col = Asset(COLUMN)
    ox, oy = row["origin"]
    yaw = float(row.get("yaw_deg", 0.0))
    scene.put(col, (ox, oy), yaw, 0.0, True, None, COLUMN_PREFIX, True)
    d = col.meta["docked"]
    Rz = R.from_euler("z", yaw, degrees=True)
    pos = np.array([ox, oy, 0.0]) + Rz.apply(d["cradle"])
    q = (Rz * R.from_quat(d["quat"], scalar_first=True)).as_quat(scalar_first=True)
    scene.put(
        HAND,
        (float(pos[0]), float(pos[1])),
        0.0,
        float(pos[2]),
        False,
        None,
        HAND_PREFIX,
        True,
        [float(v) for v in pos] + [float(v) for v in q],
    )
    scene.equality += col.meta["hand_tether"].replace("{P}", COLUMN_PREFIX + "_")  # hose end -> hand shower port
    # the rain head's free twin (ThreadedCap stand-in, used for descaling): same frame as the column, parked on the jointed head
    from robocare.physics.asset import Asset

    if "head" in col.meta["bodies"] and os.path.isdir(paths.object_dir(TWIN)):
        scene.put(Asset(TWIN), (ox, oy), yaw, 0.0, False, None, TWIN_PREFIX, True)
        for k in ("head", "head_rise", "bar"):
            if k in col.meta["bodies"]:
                scene.contact += f'<exclude body1="{TWIN_PREFIX}_head" body2="{COLUMN_PREFIX}_{k}"/>'
        # parked by a breakable weld to the jointed head, so the twin stays put in any physics-only settle (it would fall ~2 m
        # with nothing holding it); in an episode bindings.make adds the Hanging that lets it come away once unscrewed and lifted
        scene.equality += (
            f'<weld name="hang_rain_twin" body1="{COLUMN_PREFIX}_head" body2="{TWIN_PREFIX}_head" solref="0.02 1"/>'
        )
    links = sorted(k for k in col.meta["bodies"] if k.startswith("hose_"))
    for k in links[-2:]:
        scene.contact += f'<exclude body1="{COLUMN_PREFIX}_{k}" body2="{HAND_PREFIX}_hand"/>'
