"""The balcony's hand-crank laundry rack (S03): readable state of the carrier and the crank.

The mechanism is real: the carrier hangs on a slide, the crank on a hinge, the room couples them with a joint equality
(carrier = ratio x crank) and the winch's brake is the crank's dry friction. This behaviour only reads them:

    travel_m    carrier travel down from the raised stop (m)
    height_m    height of the pole tops above the floor (m): pole_top_raised_m - travel
    raised      travel <= tol;  lowered: travel >= stroke - tol
    turns       crank turns from the raised position
    within_reach  pole tops between reach_lo_m and reach_hi_m (an adult's comfortable hanging band: 0.6-1.7 m)
"""
import math

from roboaide.behaviors.core import Behavior, In, Obs, register


def binding(model, data):
    """Calibrate the horizontal pole once from its forwarded pose, even when bound partway down.

    The balcony floor is z=0 in both S03 and the whole house. A slide increment lowers
    both rails by the same distance. Use current joint readings, not post-step xposes,
    for subsequent updates: the latter can be one physics step behind.
    """
    carrier = "crank_rack_carrier"
    pole = model.geom("crank_rack_carrier_prim0").id
    top = float(data.geom_xpos[pole, 2] + model.geom_size[pole, 0])
    raised = top + float(data.joint(carrier).qpos[0])
    return dict(name="crank_rack", type="CrankRack", bind=dict(carrier=carrier, crank="crank_rack_winch_crank"),
                params=dict(pole_top_raised_m=raised))


@register
class CrankRack(Behavior):
    contract = "The rack's carrier slide (0 = raised) and the winch's crank hinge (0 = raised), coupled in the scene."
    inputs = dict(carrier=In("joint_pos", "carrier slide (m, + = lowering)"), crank=In("joint_pos", "crank hinge (rad, + = lowering)"))
    outputs = dict()
    params = dict(pole_top_raised_m=(2.5995, "m", "pole-top height above the floor at the raised stop"), stroke_m=(1.15, "m", "full travel"),
                  tol_m=(0.01, "m", "this close to an end counts as at it"), reach_lo_m=(0.6, "m", ""), reach_hi_m=(1.7, "m", ""))
    observables = dict(travel_m=Obs("float", "m", "carrier travel down from the raised stop"), height_m=Obs("float", "m", "pole-top height above the floor"),
                       raised=Obs("bool", "", "at the raised stop"), lowered=Obs("bool", "", "at the lowered stop"),
                       turns=Obs("float", "turns", "crank turns from raised"), within_reach=Obs("bool", "", "pole tops in the hanging band"))

    def setup(self, info):
        self.step({k: info[k]["pos"] for k in ("carrier", "crank")}, 0.0)

    def step(self, inp, dt):
        p, x = self.p, float(inp["carrier"])
        h = p["pole_top_raised_m"] - x
        self.s.update(travel_m=x, height_m=h, raised=x <= p["tol_m"], lowered=x >= p["stroke_m"] - p["tol_m"], turns=float(inp["crank"]) / (2 * math.pi),
                      within_reach=p["reach_lo_m"] <= h <= p["reach_hi_m"])
