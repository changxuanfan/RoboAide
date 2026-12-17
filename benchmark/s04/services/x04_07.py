"""Put the selected exposed purse into dry private storage."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.service import configure
from benchmark.services.equipment import released
from benchmark.services.measure import load, local, mask

from .apartment_x import Seat
from .geometry import collider_bounds
from .storage import Places, lay

SCENE_STATE = "x04"
SETUP = {"settle_s": .7}
PURSE = "on_shoe_bench_seat_00_coin_purse_2_body"
OTHER = "in_cupboard_lower_02_coin_purse_1_body"
BRUSH = "s04/f_v_drawer_top_5_body"
BALM = "s04/f_shelf_e0_2_body"
DRAWER = "s04/vanity_drawer_top"
MIRROR = "s04/mirror_cabinet_door"


def prepare(b, setup):
    configure(b, setup, dict(stage={BALM: [-2.908, -.342, 1.4838]}, keep=[DRAWER, MIRROR, PURSE, BRUSH]))
    lay(b, {BRUSH: (-2.503, .143, .667)})


def in_storage(vertices):
    # Exact vanity_terrazzo_accessible top drawer deck, in its moving frame:
    # box center (.27,-.395,.658), half extents (.23,.161,.009).
    # Allow only the floor contact's two millimetres of solver compression;
    # horizontal edges and upper clearance are strict for every vertex.
    return bool(np.all(vertices >= [.040, -.556, .665]) and np.all(vertices <= [.50, -.234, .775]))


class Privacy(Places):
    dry = (("s04/vanity_top__split0", "s04/vanity_top__split1"), ([-2.83, -.26, .84], [-2.35, .22, .99]))
    slots = {PURSE: (DRAWER, ([-2.73, -.25, .668], [-2.38, .21, .775])), BRUSH: dry, BALM: dry}

    def __init__(self, b, setup):
        super().__init__(b, setup)
        self.custody = Custody(b, [BALM])
        self.station = Seat(b, permitted=(DRAWER, MIRROR))
        self.outline = collider_bounds(b, PURSE)
        self.brush = mask(b.model, BRUSH)
        self.drawer = mask(b.model, DRAWER, subtree=True)
        self.state["other"] = b.data.body(OTHER).xipos.tolist()
        # Both purses are solid. Guard all modeled hearing, glasses and
        # denture case hinges, including the already ajar denture case.
        extra = {"s04/f_v_drawer_top_2_lid", "s04/wash_denture_case_lid",
                 "s04/f_mc_floor_w_0_lid", "s04/f_mc_shelf1_e_1_lid",
                 "s04/f_mc_shelf2_e_4_lid_hinge", "s04/f_mc_shelf2_e_5_lid_hinge"}
        self.hinges = [b.model.jnt_qposadr[i] for i in range(b.model.njnt)
                       if (name := b.model.joint(i).name) in extra
                       or (("hearing_aid_case" in name or "glasses_case" in name)
                           and name.endswith(("_lid", "_lid_hinge")))]
        self.state["lids"] = b.data.qpos[self.hinges].tolist()
        names = {b.model.body(i).name for i in range(b.model.nbody)}
        self.caps = [(base + "_base", base + suffix)
                     for base in ("s04/f_mc_shelf2_e_2", "in_bedside_drawer_toiletries_02_contact_lens_case")
                     for suffix in ("_left_cap", "_right_cap")
                     if base + suffix in names]
        self.state["caps"] = self.offsets(b).tolist()
        self.catches = [s for s, v in b.sim.rooms["s04"].behaviors.items()
                        if s.startswith("s04/catch_") and v.s.get("latched")
                        and s not in ("s04/catch_vanity_drawer_top", "s04/catch_mirror_cabinet_door")]

    def offsets(self, b):
        return np.array([local(b, base, b.data.body(cap).xipos) for base, cap in self.caps])

    def check(self, b):
        self.station.check(self, b)
        self.veto(self.custody.violation(b, self.state))
        room = b.sim.rooms["s04"].behaviors
        self.veto(np.linalg.norm(b.data.body(OTHER).xipos - self.state["other"]) > .025
                  or any(room[s].s.get("open") for s in self.catches)
                  or np.any(np.abs(b.data.qpos[self.hinges] - self.state["lids"]) > .02)
                  or (self.caps and np.any(np.linalg.norm(
                      self.offsets(b) - self.state["caps"], axis=1) > .01)))
        self.readings["purse_pos"] = b.data.body(PURSE).xipos.tolist()
        brush_clear = load(b, self.brush, self.drawer) <= 0
        if self.supports[PURSE].supported(b):
            self.veto(not self.state.get('vacant', False) or not brush_clear)
        self.state['vacant'] = bool(brush_clear)
        item = b.data.body(PURSE)
        points = self.outline[b.model.body(PURSE).id] @ item.xmat.reshape(3, 3).T + item.xpos
        inside = in_storage(local(b, DRAWER, points))
        return (inside and released(b) and super().check(b) and room["s04/catch_mirror_cabinet_door"].s["latched"]
                and room["s04/catch_vanity_drawer_top"].s["latched"])


def begin(b, setup):
    return Privacy(b, setup)
