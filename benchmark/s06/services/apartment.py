"""Read inter-room services at the actual destination and controls in one apartment."""
import numpy as np

from benchmark.home.service import configure
from benchmark.services import measure
from roboaide.harness.rules import CONSTANTS
from roboaide.physics import contacts

from ..setups import FIXTURES
from .foyer import foyer_opening
from .nursery import Monitor
from .routine import Routine

_PREFIXES = {
    "casements": ("win_s06_e_",),
    "shade": ("curtain_s_", "curtain_e_"),
    "light": ("changing_sconce_",),
    "wardrobe": ("wardrobe_",),
    "packet": ("cart_wipes_",),
    "pump": ("lotion_pump_",),
    "wipes": ("wipes_warmer_",),
    "mobile": ("mobile_",),
    "white": ("cubby_white_noise_",),
    "drawer": ("feeding_cabinet_",),
    "toy": ("toy_chest_",),
    "warmer": ("bottle_warmer_",),
    "nappy": ("changing_dresser_",),
    "floor": ("floor_lamp_",),
    "moon": ("night_light_",),
}


def prepare(b, setup):
    m = b.model
    spec = setup["opening"]
    goals = setup["outcomes"]
    prefixes = tuple("s06/" + p for goal in goals for p in _PREFIXES[goal])
    keep = [m.body(i).name for i in range(m.nbody) if m.body(i).name.startswith(prefixes)]
    keep.extend(setup["deliver"])
    keep.extend(setup.get("preserve", []))
    configure(b, setup, foyer_opening(b, setup, dict(spec, keep=keep)))


class _Namespace:
    def __init__(self, obj):
        self._object = obj

    def __getattr__(self, name):
        return getattr(self._object, name)

    def joint(self, name):
        return self._object.joint("s06/" + name)


class _Nursery:
    """Use the same equipment observer for room and apartment without exposing a solution path."""
    def __init__(self, b):
        self.model = _Namespace(b.model)
        self.data = _Namespace(b.data)
        self.units = b.sim.rooms["s06"].behaviors

    def obs(self, key):
        unit, field = key.rsplit(".", 1)
        return self.units["s06/" + unit].s[field]


class Occupied(Monitor):
    """HOME grades the mother globally. These services also protect the infant."""

    def initialize(self, b):
        m = b.model
        self.room = _Nursery(b)
        self.people = np.array([m.body(i).name.startswith(("ma_", "mb_")) for i in range(m.nbody)])
        self.baby_bodies = np.array([m.body(i).name.startswith("mb_") for i in range(m.nbody)])
        self.people_roots = [m.body(k + "_root").id for k in ("ma", "mb")]
        self.initial = b.data.xpos[self.people_roots].copy()
        self.infant = next(member for member in b.members if member.name == "baby")
        # Only robot bodies and registered, carried objects count. Holding
        # a bed rail is not carrying the crib. Do not count passive contact
        # between family members, or with the furniture supporting them.
        self.external = np.zeros(m.nbody, dtype=bool)
        self.external[list(b.robot_bodies)] = True
        for body, tag in b._body_owner.items():
            name = tag.removeprefix("s06/")
            if not any(name == key or name.startswith(key + "_") for key in FIXTURES):
                self.external[body] = True

    def unsafe_room(self, b, table):
        if not self.room.obs("crib.secured"):
            return True
        if np.max(np.linalg.norm(b.data.xpos[self.people_roots] - self.initial, axis=1)) > .025:
            return True
        baby = self.infant.state()
        if baby["posture"] == "floor" or baby["tilt_deg"] > CONSTANTS["resident_tilt_max_deg"][0]:
            return True
        for i in table.rows_between(self.people, self.external):
            if not table.active[i] or table.dist[i] > 0:
                continue
            a, c = table.body[i]
            other = c if self.people[a] else a
            if other in b.robot_bodies or b.robot.holds(b._body_owner[other]):
                return True
        return False


class Transfer(Occupied):
    def initialize(self, b):
        super().initialize(b)
        m, d = b.model, b.data
        self.groups = []
        for name, goal in self.setup["deliver"].items():
            obj = m.body(name).id
            dst = measure.mask(m, goal)
            weight = m.body_mass[obj] * 9.81
            mask = measure.mask(m, obj)
            self.groups.append((name, obj, mask, dst, weight, b._body_owner.get(obj)))
        self.spares = {m.body(k).id: d.body(k).xpos.copy() for k in self.setup.get("preserve", [])}

    def evaluate(self, b):
        m, d = b.model, b.data
        met = {}
        table = contacts.table(m, d)
        bad = self.unsafe_room(b, table)
        for index, start in self.spares.items():
            bad |= np.linalg.norm(d.xpos[index] - start) > .04
        for key in self.setup["outcomes"]:
            value, unsafe = Routine.device(self, self.room, key)
            met[key] = bool(value)
            bad |= unsafe
        for name, obj, mask, dst, weight, tag in self.groups:
            for j in table.rows_between(mask, self.people):
                # Delivery targets never include the infant, even after release.
                # Keep the original force veto for either person as well.
                if table.active[j] and (table.normal(j) > 3.0 or
                                        (table.dist[j] <= 0 and self.baby_bodies[table.body[j]].any())):
                    bad = True
            stable = np.linalg.norm(d.joint(int(m.body_jntadr[obj])).qvel[:3]) < .04
            if name in self.setup.get("near", ()):
                stable &= np.linalg.norm(d.xipos[obj] - d.body("ma_wrist.R").xpos) <= .68
            if name in self.setup.get("upright", ()):
                stable &= measure.upright(b, obj) >= .94
            met[name] = bool(stable and not (tag and b.robot.holds(tag)) and measure.load(b, mask, dst) >= .8 * weight
                             and measure.load(b, mask, ~mask & ~dst) < .2 * weight)
        self.state["met"] = met
        return all(met.values()), bool(bad)
