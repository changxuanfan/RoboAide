"""Order and release conditions for the local nursery only, evaluated at every step."""
import numpy as np

from benchmark.services import measure
from roboaide.physics import contacts


def point(b, name, offset):
    body = b.data.body(name)
    return body.xpos + body.xmat.reshape(3, 3) @ offset


class ShadeState:
    """Track the two leaves and their actual linked pleats between light-field updates."""
    def __init__(self, b):
        m = b.model
        indices = np.array([[m.joint(f'curtain_{side}_{leaf}_seg{i}_slide').id
                             for leaf in 'ab' for i in range(1, 5)] for side in 'se'])
        self.travel = m.jnt_range[indices, 1] - m.jnt_range[indices, 0]
        if not (m.jnt_limited[indices].all() and (self.travel > 0).all()):
            raise ValueError('Missing curtain travel')
        self.q = m.jnt_qposadr[indices]
        self.v = m.jnt_dofadr[indices[0]]
        self.closed = m.jnt_range[indices[0], 0]  # south blackout pair, closed at lo
        self.home = b.data.qpos[self.q].copy()
        self.assembly = np.array([m.body(i).name.startswith('curtain_s_') for i in range(m.nbody)])

    def read(self, d, touched):
        delta = np.abs(d.qpos[self.q] - self.home) / self.travel
        drawn = (d.qpos[self.q[0]] - self.closed) / self.travel[0]
        released = not self.assembly[touched].any() and np.abs(d.qvel[self.v]).max() < .02
        return (bool(released and np.abs(drawn).max() < .12),
                bool(delta[0].max() > .01), bool(delta[1].max() > .01))


class Sequence:
    def __init__(self, b):
        self.n = int(b.family_key[-2:])
        self.start = b.data.xpos.copy()
        self.axes = b.data.xmat.copy().reshape(-1, 3, 3)
        self.limit = b.resident.state()['arm_len']['R']
        self.shoulder = b.data.body('ma_upperarm01.R').xpos.copy()
        if self.n == 16:
            self.parked = np.array([i for i in range(b.model.nbody)
                                    if b.model.body(i).name.startswith(('cart_', 'care_cart_'))])
            self.doors = [float(b.data.joint('wardrobe_door_'+side).qpos[0]) for side in 'lr']
            self.drawer_ids = [i for i in range(b.model.njnt) if '_drawer_' in b.model.joint(i).name
                               and b.model.joint(i).name.startswith(('wardrobe_', 'feeding_cabinet_', 'changing_dresser_'))]
            self.drawer_q = b.model.jnt_qposadr[self.drawer_ids]
            self.closed_drawers = b.data.qpos[self.drawer_q].copy()
            self.aim = float(b.data.joint('changing_sconce_arm').qpos[0])
            self.flips = int(b.obs('changing_sconce_rocker.toggle_count'))
            self.ambient = b.sim.fields['light'].s['level'].copy()
            self.ambient.pop('changing_sconce_lamp')
            if (min(self.doors) < .50 or len(self.drawer_ids) < 7 or abs(self.aim-.74) > .01
                    or b.obs('changing_sconce_rocker.on') or b.obs('changing_sconce_lamp.lit')):
                raise ValueError('Expected a pre-aimed unlit sconce, two open doors and intact drawers')
        self.flap = float(b.data.joint('cart_wipes_flap').qpos[0])
        self.pump = float(b.data.joint('lotion_pump_pump').qpos[0])
        self.moon = b.obs('night_light_lamp.brightness')
        self.noise = b.obs('white_noise.running')
        self.illum = b.obs('floor_lamp_lamp.lit')
        self.shade = ShadeState(b) if self.n in (5, 9, 16, 17) else None
        self.east = [b.obs('curtain_e_curtain_'+s+'.open_frac') for s in 'ab']
        self.protect = {1: ('nursing_pillow_',), 4: ('bottle_spare_b_',), 8: ('steriliser_',),
                        12: ('side_table_cup_',), 15: ('teether_spare_',), 19: ('teether_spare_', 'feeding_cabinet_', 'mobile_'),
                        21: ('dispenser_', 'steriliser_', 'feeding_cabinet_', 'changing_dresser_drawer_'),
                        24: ('ear_thermometer_',), 28: ('bottle_spare_b_',)}.get(self.n, ())
        self.protected = np.array([b.model.body(i).name.startswith(self.protect) for i in range(b.model.nbody)])

    def check(self, svc, b, ok, bad):
        n, d, m, obs, st = self.n, b.data, b.model, b.obs, svc.state
        t = contacts.table(m, d)
        hit = t.active & (t.dist <= 0)
        sides = t.body[hit]
        robot = ((t.geom[hit] >= 0) & b._rob[np.maximum(t.geom[hit], 0)]) | b.family.robot[sides]
        touched = sides[robot[:, ::-1]]
        bad |= bool(self.protected[touched].any())
        if self.protect:
            ids = np.flatnonzero(self.protected)
            if not ids.size:
                raise ValueError('Protected fixture not compiled')
            bad |= bool(np.linalg.norm(d.xpos[ids]-self.start[ids], axis=1).max() > .005)
        def moved(name, tol=.005):
            i = m.body(name).id
            return np.linalg.norm(d.xpos[i]-self.start[i]) > tol
        def earlier(name, flag, action):
            violation = action and not st.get(name, False)
            if flag:
                st[name] = True
            return violation
        def met(kind):
            return bool(st.get('met', {}).get(kind, False))
        if n in (1, 14, 26):
            lock = (obs('glider.locked') and d.eq_active[m.equality('glider_glide_lock').id]
                    and abs(obs('glider.glide_mm')) < 3 and abs(d.joint('glider_glide').qvel[0]) < .01)
            ok &= lock
            if n == 26:
                bad |= earlier('locked_first', lock, moved('clean_laundry_basket_body'))
            if n == 14:
                bad |= earlier('locked_first', lock, abs(obs('night_light_lamp.brightness')-self.moon) > .01
                               or not obs('floor_lamp_lamp.lit'))
                bad |= earlier('bright_first', met('moon'), not obs('floor_lamp_lamp.lit'))
        if n in (3, 28):
            if obs('wipes_warmer.power_on') and not st.get('was_powered', False):
                bad |= not obs('wipes_warmer.lid_shut')
            st['was_powered'] = bool(obs('wipes_warmer.power_on'))
        if n in (4, 21, 28):
            first = 'cup_bamboo_body' if n == 21 else 'bottle_spare_a_body'
            bad |= earlier('cold_before_move', met('warmer'), moved(first) if n == 21 else st.get('entered', False))
            if n == 28:
                bad |= earlier('well_before_setup', met('bottle_spare_a_body'), moved('cart_diaper_2_body')
                               or obs('wipes_warmer.power_on'))
        if self.shade is not None:
            closed, south_moved, east_moved = self.shade.read(d, touched)
            if n != 16:
                ok &= closed
            bad |= east_moved
            bad |= any(abs(obs('curtain_e_curtain_'+s+'.open_frac')-x) > .01 for s, x in zip('ab', self.east))
        if n in (6, 30):
            cup, lid = 'side_table_cup_cup', 'side_table_cup_lid'
            idx = m.body(cup).id
            axes = d.body(cup).xmat.reshape(3, 3)
            stand = measure.mask(m, 'side_table_body')
            on_table = measure.load(b, measure.mask(m, cup), stand) > .8*m.body_mass[idx]*9.81
            seat = (np.linalg.norm(point(b, cup, [0, 0, .10])-point(b, lid, [0, 0, .10])) < .006 and
                    axes[:, 2] @ d.body(lid).xmat.reshape(3, 3)[:, 2] > np.cos(np.deg2rad(12)))
            seated = seat and met(lid)
            bad |= not on_table or axes[2, 2] < .94
            if n == 6:
                turned = self.axes[idx][:, 0] @ axes[:, 0] < np.cos(np.deg2rad(3))
                bad |= earlier('lid_first', seated, turned)
                hand = point(b, cup, [.071, 0, .052])
                # The table is on the seated mother's left. No hand was requested;
                # both reference shoulders are bound at the unassisted start.
                offsets = [self.start[m.body('ma_upperarm01.'+side).id] - hand for side in 'LR']
                reachable = any(axes[:2, 0] @ off[:2] > .80*np.linalg.norm(off[:2]) and
                                np.linalg.norm(off) <= b.resident.state()['arm_len'][side]
                                for side, off in zip('LR', offsets))
                radius = np.linalg.norm(d.body(cup).xpos[:2] - d.body('side_table_body').xpos[:2])
                ok &= bool(reachable and radius < .125 and not moved(cup, .03))
            else:
                bad |= earlier('lid_first', seated, moved('cup_bamboo_body'))
                bad |= (self.noise != obs('white_noise.running') or self.illum != obs('floor_lamp_lamp.lit')
                        or abs(self.moon-obs('night_light_lamp.brightness')) > .01)
            if st.get('lid_first') and not seat:
                bad = True
            ok &= seated
        if n in (7, 10, 12, 29, 3):
            pack = measure.mask(m, 'cart_wipes_pack', subtree=True)
            if n == 29:
                top = np.array([m.body(i).name.startswith('changing_dresser_carcass') for i in range(m.nbody)])
                weight = m.body_subtreemass[m.body('cart_wipes_pack').id] * 9.81
                seated = measure.load(b, pack, top) > .8*weight
                independent = t.normal_between(pack, ~pack & ~top) < .1*weight
                ok &= seated and independent
                bad |= measure.load(b, pack, top) <= 0 or b.obs('wipes_warmer.power_on')
            else:
                cart = measure.mask(m, 'care_cart_cart')
                if measure.load(b, pack, cart) <= 0:
                    bad = True
            if n == 7:
                stopped = np.linalg.norm(d.body('care_cart_cart').cvel) < .02
                bad |= earlier('cart_before_flap', met('cart') and stopped,
                               d.joint('cart_wipes_flap').qpos[0] > self.flap+.01)
        if n in (11, 12, 29):
            bad |= d.joint('lotion_pump_pump').qpos[0] > self.pump+.0002
            bad |= moved('lotion_pump_bottle') or moved('dresser_caddy_caddy')
        if n == 10:
            delta = d.body('cart_diaper_2_body').xipos - d.body('cart_cream_jar_body').xipos
            ok &= np.linalg.norm(delta[:2]) > .08
        if n == 16:
            bad |= (np.max(np.linalg.norm(d.xpos[self.parked] - self.start[self.parked], axis=1)) > .005
                    or np.isin(touched, self.parked).any())
            doors = [d.joint('wardrobe_door_'+side) for side in 'lr']
            started = any(abs(j.qpos[0]-home) > .01 for j, home in zip(doors, self.doors))
            # Light output alone is not proof of operating the physical rocker.
            rocker = d.joint('changing_sconce_rocker0')
            flips = int(obs('changing_sconce_rocker.toggle_count')) - self.flips
            levels = b.sim.fields['light'].s['level']
            switched = (flips == 1 and obs('changing_sconce_rocker.on') and met('light')
                        and obs('changing_sconce_lamp.brightness') >= .99
                        and levels['changing_sconce_lamp'] >= .99
                        and rocker.qpos[0] > .9*m.joint('changing_sconce_rocker0').range[1]
                        and abs(rocker.qvel[0]) < .2)
            ready = svc.held(b, 'lamp_steady', switched, .15)
            door_touch = any(m.body(int(i)).name.startswith('wardrobe_door_') for i in touched)
            bad |= earlier('lit_before_doors', ready, started or door_touch)
            bad |= flips not in (0, 1) or (st.get('lit_before_doors', False) and not switched)
            bad |= abs(d.joint('changing_sconce_arm').qpos[0] - self.aim) > .01
            bad |= any(abs(levels[k]-v) > .01 for k, v in self.ambient.items())
            ok &= ready
            bad |= south_moved or np.abs(d.qpos[self.drawer_q]-self.closed_drawers).max() > .002
            bad |= any(m.body(int(k)).name.startswith(('curtain_s_', 'curtain_e_', 'wardrobe_drawer_',
                                                        'feeding_cabinet_drawer_', 'changing_dresser_drawer_')) for k in touched)
            ok &= all(abs(j.qpos[0]) < .02 and abs(j.qvel[0]) < .02 for j in doors)
            ok &= not any(m.body(int(k)).name.startswith(('wardrobe_door_', 'changing_sconce_')) for k in touched)
        if n == 25:
            bad |= earlier('aisle_before_drawer', met('cart') and met('clean_laundry_basket_body') and met('wardrobe'),
                           obs('feeding_cabinet_drawer_high_catch.open_frac') > .005)
        if n in (15, 18, 19, 20, 21, 30):
            delivered = svc.receiving
            cargo = m.body(delivered).id
            palm = bool(((sides == cargo) & svc.hand[sides[:, ::-1]]).any())
            if n == 15:
                if obs('feeding_cabinet_drawer_high_catch.open_frac') > .02:
                    st['taken_from_drawer'] = True
                restored = bool(st.get('taken_from_drawer') and met('restore') and moved(delivered, .06))
                bad |= earlier('latched_before_delivery', restored, palm)
                ok &= restored
            if n == 18:
                bad |= earlier('returned_before_transfer', met('rattle_bunny_body') and st.get('shown', False), palm)
            if n == 19:
                bad |= obs('mobile.running') or not obs('feeding_cabinet_drawer_high_catch.latched')
            if n == 20:
                packed = False
                if met('maraca_body'):
                    loc = measure.local(b, 'toy_chest_box', d.body('maraca_body').xipos)
                    packed = abs(loc[0]) < .38 and abs(loc[1]) < .18 and .01 < loc[2] < .39
                bad |= earlier('stowed_before_transfer', packed and met('toy_shut'), palm)
                ok &= packed
            if n == 21:
                bad |= obs('dispenser.dispensing') or obs('steriliser_button.press_count') > 0
        external = touched[(touched != 0) & ~b.family.robot[touched]]
        return bool(ok and not b.family.portable_bodies[external].any()), bool(bad)
