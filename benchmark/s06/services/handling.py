"""Sustained unsupported grips never substitute for a handoff or a loaded landing."""
import mujoco
import numpy as np

from benchmark.services import measure
from roboaide.physics import contacts

from .routine import Routine
from .routine import prepare as base_prepare


def _place(b, name, center, surface):
    m, d = b.model, b.data
    i = m.body(name).id
    j = int(m.body_jntadr[i])
    if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError(name)
    # All three staged objects are untethered mesh bodies with a flat support side.
    q = d.joint(j).qpos
    q[:] = (*center, surface+.25, 1., 0., 0., 0.)
    d.joint(j).qvel[:] = 0
    mujoco.mj_forward(m, d)
    vertices = []
    for g in range(m.body_geomadr[i], m.body_geomadr[i]+m.body_geomnum[i]):
        if (m.geom_contype[g] or m.geom_conaffinity[g]) and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            start = m.mesh_vertadr[mesh]
            v = m.mesh_vert[start:start+m.mesh_vertnum[mesh]]
            vertices.extend(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    v = np.asarray(vertices)
    q[:2] += center-(v.min(0)[:2]+v.max(0)[:2])/2
    q[2] += surface+.0015-v[:,2].min()
    mujoco.mj_forward(m, d)


def prepare(b, setup):
    base_prepare(b, setup)
    for name, point in setup.get("place", {}).items():
        _place(b, name, np.array(point[:2]), point[2])


class Handling(Routine):
    def initialize(self, b):
        super().initialize(b)
        self.held_names = {name: b._body_owner.get(obj) for name, (obj, *_) in self.groups.items()}
        self.actor_head = b.model.body("ma_head").id
        if "clean_laundry_basket_body" in self.groups:
            self.linen = [b.model.body("basket_"+k+"_body").id for k in ("swaddle", "hooded_towel", "onesie_a", "cardigan")]
            self.home = measure.local(b, "clean_laundry_basket_body", b.data.xpos[self.linen])

    def landing(self, b, name):
        m, d = b.model, b.data
        obj, cargo, destination, weight = self.groups[name]
        pos = d.xipos[obj]
        if name == "rattle_bunny_body":
            shown = False
            if pos[2] > .68 and 1.0 < pos[0] < 2.2 and .44 < pos[1] < 1.64:
                eye = d.xpos[self.actor_head]
                ray = pos-eye
                n = np.linalg.norm(ray)
                ray /= n
                gid = np.array([-1],np.int32)
                dist = mujoco.mj_ray(m,d,eye+.11*ray,ray,None,1,self.actor_head,gid)
                shown = dist < 0 or m.geom_bodyid[gid[0]] == obj or dist > n-.11
            if self.held(b, "display", shown, .50):
                self.state["shown"] = True
            if not self.state.get("shown"):
                return False
        held_name = self.held_names[name]
        if held_name and b.robot.holds(held_name):
            return False
        if np.linalg.norm(d.joint(int(m.body_jntadr[obj])).qvel[:3]) >= .05:
            return False
        if name == self.receiving and np.any(abs((measure.local(b,self.palm,pos)-self.site) @ self.site_axes) > self.size):
            return False
        if name == "clean_laundry_basket_body":
            delta = pos-self.initial[name]
            if self.setup.get("service") == "D06-26" and getattr(b, "family_key", None):
                gap = measure.local(b, "glider_base", pos)
                # Glider glide is along local Y. Its arms lie on the X sides,
                # not at the backrest. Preserve the lateral and fore-aft bands.
                if not (.46 < abs(gap[0]) < .95 and abs(gap[1]) < .45):
                    return False
            elif not (.30 <= delta[0] <= .46 and abs(delta[1]) < .10):
                return False
        if name.startswith("bottle_spare_") and pos[2] > .72:
            return False
        if name in ("bottle_spare_a_body", "bottle_spare_b_body", "cup_bamboo_body", "clean_laundry_basket_body", "side_table_cup_lid"):
            if measure.upright(b,obj) < .94:
                return False
        if name == "side_table_cup_lid":
            offset = pos-d.body("side_table_cup_cup").xpos
            if abs(pos[2]-.628) > .006 or np.linalg.norm(offset[:2]) > .020:
                return False
        # Unrelated landings retain their existing signed support criteria.
        outside = ~cargo & ~destination
        bearing = measure.load(b, cargo, destination)
        if not bearing > .8 * weight:
            return False
        other = measure.load(b, cargo, outside)
        if name == self.receiving:
            # A downward push can increase apparent palm support. Check both
            # signs and also sum normals so opposed gripper loads cannot cancel.
            if getattr(b, 'family_key', None):
                # Signed vertical support alone cannot rule out opposing finger loads.
                if contacts.table(m, d).normal_between(cargo, destination) > 1.5 * weight:
                    return False
            return (bearing < 1.2 * weight and abs(other) < .2 * weight
                    and contacts.table(m, d).normal_between(cargo, outside) < .2 * weight)
        return other < .2 * weight

    def evaluate(self, b):
        good, bad = super().evaluate(b)
        if "clean_laundry_basket_body" in self.groups:
            relative = measure.local(b, "clean_laundry_basket_body", b.data.xpos[self.linen])
            bad |= np.max(np.linalg.norm(relative-self.home, axis=1)) > .05
        if "bottle_spare_a_body" in self.groups and b.obs("bottle_warmer.occupied"):
            bad |= b.obs("bottle_warmer.mode") != "off"
        if self.groups:
            t = contacts.table(b.model,b.data)
            for _, cargo, _, _ in self.groups.values():
                for row in t.rows_between(cargo,self.infant):
                    if t.active[row] and t.normal(row) > .10:
                        bad = True
        return good, bad
