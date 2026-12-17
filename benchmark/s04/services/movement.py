"""Separate intended lowering/reorientation from a real fall, even after recovery."""

from benchmark.services.measure import load, mask
from roboaide.harness.rules import Constants
from roboaide.physics import contacts

# Only goods explicitly to be lowered or turned from an opening on their side.
# These names are also the per-card grader.task_objects. Unrelated goods keep
# their original global test. The spare not chosen is protected separately.
MOVES = {
    "D04-05": ("f_shower_sh1_0",),
    "D04-08": ("wash_brush_teal",),
    "D04-11": ("f_lc_band2_4",),
    "D04-12": ("f_mc_shelf2_e_4", "f_mc_shelf2_e_5"),
    "D04-14": ("f_ledge_s_7",),
    "D04-15": ("f_lc_band2_4", "f_ledge_s_7"),
    "D04-19": ("f_shower_sh0_3",),
    "D04-21": ("f_wc_niche_0", "f_wc_niche_1"),
    "D04-26": ("f_v_drawer_top_5", "f_shelf_e0_2"),
    "D04-27": ("f_shelf_e0_0", "f_shelf_e0_1", "f_shelf_e0_2"),
    "D04-29": ("f_v_deck_e2_0",),
}


def flight(state, height, supported, ground, limit):
    """Detect the end of a free fall, not the end-to-end height difference."""
    if not ground and height > 0.07:
        state["lifted"] = True
    if ground and state.get("lifted"):
        return True
    if not supported:
        state["apex"] = max(state.get("apex", height), height)
    lost = state.get("apex", height) - height
    if supported:
        state.pop("apex", None)
    state["max_fall"] = max(state.get("max_fall", 0.0), lost)
    return lost > limit


class Delivery:
    def __init__(self, b, names):
        self.limit = Constants().get("dropped_m")
        self.loads = {name: mask(b.model, *b.objects[name]["bodies"]) for name in names}
        self.weight = {n: float(b.model.body_mass[group].sum() * -b.model.opt.gravity[2])
                       for n, group in self.loads.items()}
        self.floor = mask(b.model, 0, "bath_mat_mat")

    def dropped(self, b, state):
        tab = contacts.table(b.model, b.data)
        for name, group in self.loads.items():
            height = float(b.data.xipos[b.objects[name]["body"], 2])
            ground = tab.normal_between(group, self.floor) > 0.01
            # A tangential graze against a vertical wall does not arrest a fall.
            supported = load(b, group, ~group) >= .2 * self.weight[name] or b.robot.holds(name)
            if flight(state.setdefault(name, {}), height, supported, ground, self.limit):
                return True
        return False
