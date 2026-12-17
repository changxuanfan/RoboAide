"""Indirect household requests while the child remains standing, without a handoff."""
from math import dist

import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import Boundary, _bounds
from benchmark.services.equipment import released
from benchmark.services.measure import held, joint, load, mask, upright

from .cross import AMB, FIRE
from .house import Household
from .safeguards import clear_surface, storage_open

CHAIR = 's05/chair_seat'
DESK = 's05/desk_desk'
STOOL = 's05/craft_stool_stool'
BEDRUG = 's05/rug_rug'
BENCH = 's03/entry_bench_bench'
BAG = 's03/tote_bag_tote'
RUG = 's03/rug_living_rug'
PLANT = 's03/plant_sofa_end_body'
HAT = 's05/p3_straw_hat_body'
GOGGLES = 's05/p3_goggles_body'
JUICE = 's05/desk_juice_box_body'
XYLO = 's05/rug_xylophone_r3_body'
GREEN = 's05/p3_notebook_green_body'
PINK = 's05/p3_notebook_pink_body'
RULER = 's05/p3_ruler_body'
PENCIL = 's05/study_pencil_blue_body'
CUP = 's05/night_cup_body'
SIDE = 's02/sideboard_carcass'
RADIO = 's02/radio_sideboard_radio'
TRAY = 's02/tea_tray_sideboard_body'
TABLE = 's02/table_table'
BOWL = 's03/ct_fruit_bowl_bowl'
FRUIT = 's05/desk_tangerine_body'
DINO = 's05/p3_dino_crested_body'
HIPPO = 's05/p3_plush_hippo2_body'
LANTERN = 's05/p3_lantern_body'
WATCH = 's03/console_watch_body'
TIMER = 's05/p3_stopwatch_body'
CONSOLE = 's03/console_carcass'
CALENDAR = 's03/console_calendar_body'
TISSUES = 's03/console_tissues_body'
MATS = ('s02/mat_old_person_body', 's02/mat_n_body')
PROTECT = {1: (BENCH, BAG, CHAIR), 2: (XYLO, RUG, BEDRUG), 3: (STOOL, TRAY, RADIO, SIDE),
           4: (GREEN, RUG, PLANT), 5: (BENCH, BAG, STOOL), 7: (BOWL, BEDRUG),
           8: (CHAIR, TABLE, *MATS), 9: (CHAIR, DESK, CALENDAR), 10: (CONSOLE, CALENDAR, TISSUES, STOOL, DESK)}


def precedes(s, name, vacant, occupying):
    bad = bool(occupying and not (vacant and s.get(name, False)))
    s[name] = bool(vacant)
    return bad


def apart(a, b):
    lo, hi = a
    start, end = b
    return bool(np.any((hi[:2] < start[:2]) | (end[:2] < lo[:2])))


def edge_gap(points, center, basis, half):
    # Physical pencil centerline samples in the book's frame, never distance to its center alone.
    local = (points - center) @ basis
    return float(np.min(np.linalg.norm(np.maximum(np.abs(local[:, :2]) - half, 0.), axis=1)))


class Child(Household):
    def __init__(self, b, setup):
        k = int(setup['service'][-2:])
        super().__init__(b, k)
        self.people = Boundary(b, 'mc_')
        self.labels = [b.model.body(i).name for i in range(b.model.nbody)]
        self.physical = (b.model.geom_contype | b.model.geom_conaffinity) != 0
        self.gids = {}
        self.fixed = {n: b.data.body(n).xpos.copy() for n in PROTECT[k]}
        self.axes = {n: b.data.body(n).xmat.copy() for n in PROTECT[k]}
        self.state['anchors'] = {n: v.tolist() for n, v in self.fixed.items()}
        self.clock = b.sim.rooms['s05']
        if k == 9:
            self.watch = Custody(b, [WATCH])
        if k == 7:
            self.corner = b.data.body(FRUIT).xipos[:2].copy()
        if k in (1, 5):
            self.sign = np.sign(self.fixed[BENCH][0] - self.fixed[BAG][0])
            if not self.sign:
                raise ValueError('Ambiguous bench end')
        if k == 2:
            self.floor = np.array([i == 0 or n.startswith('world__cell') for i, n in enumerate(self.labels)])
            self.vehicle = mask(b.model, AMB, subtree=True)
        if k == 8:
            self.setting = [n for n in self.labels if n.startswith('s02/') and '_old_person_body' in n]
            self.places = [b.data.body(n).xpos.copy() for n in self.setting]

    def pieces(self, b, name):
        if name not in self.gids:
            self.gids[name] = np.flatnonzero(self.physical & (b.model.geom_bodyid == b.model.body(name).id))
        return _bounds(b.model, b.data, self.gids[name])

    def bounds(self, b, name):
        lo, hi = self.pieces(b, name)
        return lo.min(axis=0), hi.max(axis=0)

    def transfer(self, b):
        k, s, d = self.k, self.state, b.data
        pos = lambda n: d.body(n).xipos
        xy = lambda n: pos(n)[:2]
        on = lambda n, g: self.bearing(b, n, g)
        up = lambda n: upright(b, n) > .90
        box = lambda n: self.bounds(b, n)
        bad = False
        if k in (1, 5):
            items, seat = ((HAT, GOGGLES), CHAIR) if k == 1 else ((JUICE,), STOOL)
            ok = all((pos(n)[0]-self.fixed[BENCH][0])*self.sign > 0 and on(n, BENCH) for n in items)
            ok &= up(items[0]) and clear_surface(b, seat, self.masks)
            if k == 1:
                ok &= apart(box(HAT), box(GOGGLES))
            else:
                bad |= not up(JUICE) or not up(STOOL)
        elif k == 2:
            o = self.clock.observables()
            points = all(o[f's05/railway_points_{a}.settled'] and o[f's05/railway_points_{a}.label'] == 'station'
                         for a in 'ew')
            low, high = box(AMB)
            x, y = xy(AMB)
            dx, dy = xy(FIRE) - self.fixed[XYLO][:2]
            bare = load(b, self.vehicle, self.floor) > .8 * b.model.body_mass[self.vehicle].sum() * 9.81
            # S05 is south of the lounge and has a south-facing window. Do not occupy the entry lane.
            ok = (points and bare and up(AMB) and up(FIRE) and on(FIRE, BEDRUG)
                  and abs(dx) < .29 and -.52 < dy < -.16 and 3.12 < x < 3.59 and 3.5 < y < 3.85
                  and low[1] > 3.40 and high[0] < 3.60 and apart(box(AMB), box(RUG))
                  and np.linalg.norm(d.body(AMB).cvel[3:]) < .05)
        elif k == 3:
            o = self.clock.observables()
            lamp, ceiling = o['s05/lamp_bedside.lit'], o['s05/ceiling_main.lit']
            if 'bedside_on' not in s and not ceiling:
                raise ValueError('Expected a lit ceiling')
            bad |= precedes(s, 'bedside_on', lamp, not ceiling) or not up(CUP)
            cup_clear = not on(CUP, STOOL) and np.linalg.norm(xy(CUP) - self.fixed[STOOL][:2]) > .10
            book = on(GREEN, STOOL)
            bad |= precedes(s, 'stool_free', cup_clear, book)
            ok = lamp and not ceiling and on(CUP, SIDE) and book
        elif k == 4:
            p = d.body(PENCIL)
            sample = p.xpos + np.linspace(-.0946, .1082, 103)[:, None] * p.xmat.reshape(3, 3)[:, 0]
            book = d.body(PINK)
            gap = edge_gap(sample, book.xipos, book.xmat.reshape(3, 3), np.array([.115, .0854]))
            lo, hi = box(PINK)
            ok = (on(PINK, RUG) and on(PENCIL, RUG) and abs(upright(b, PINK)) > .94
                  and gap <= .08 and hi[0] < 1.85 and lo[1] > 3.90 and hi[1] < 4.52)
            s['edge_gap'] = gap
        elif k == 7:
            fruit = (FRUIT, *self.fruit)
            def in_bowl(n):
                return (np.linalg.norm(xy(n) - xy(BOWL)) < .115 and pos(n)[2] > .44
                        and self.bearing(b, n, BOWL, *(x for x in fruit if x != n)))
            bad |= any(np.linalg.norm(xy(n) - xy(BOWL)) >= .115 or pos(n)[2] <= .44 for n in self.fruit)
            corner = np.linalg.norm(xy(DINO) - self.corner) < .12
            bad |= precedes(s, 'corner_free', np.linalg.norm(xy(FRUIT) - self.corner) > .12, corner and on(DINO, BEDRUG))
            ok = corner and up(DINO) and on(DINO, BEDRUG) and all(in_bowl(n) for n in fruit)
        elif k == 8:
            center = self.fixed[TABLE][:2]
            bad |= any(dist(d.body(n).xpos, initial) > .015 for n, initial in zip(self.setting, self.places, strict=True))
            def sector(n):
                lo, hi = self.pieces(b, n)
                extent = np.maximum(np.abs(lo[:, :2] - center), np.abs(hi[:, :2] - center))
                return np.linalg.norm(extent, axis=1).max() < .525 and np.linalg.norm(xy(n) - center) > .24
            pink = on(PINK, CHAIR)
            bad |= precedes(s, 'vacancy', np.linalg.norm(xy(GREEN) - self.fixed[CHAIR][:2]) > .15, pink)
            ok = (pink and all(sector(n) and on(n, TABLE) for n in (GREEN, RULER)) and abs(upright(b, GREEN)) > .94
                  and apart(box(GREEN), box(RULER)) and np.linalg.norm(xy(GREEN) - xy(RULER)) < .29)
        elif k == 9:
            ok = (on(WATCH, DESK) and up(WATCH) and on(TIMER, CHAIR) and on(GOGGLES, CHAIR)
                  and apart(box(TIMER), box(GOGGLES)))
            bad |= bool(self.clock.observables()['s05/ac_ac.on']) or self.watch.violation(b, s)
        else:
            left, right = box(TISSUES)[1][0], box(CALENDAR)[0][0]
            lo, hi = box(LANTERN)
            lantern = on(LANTERN, CONSOLE) and up(LANTERN) and left < lo[0] < hi[0] < right
            timer = on(TIMER, STOOL)
            bad |= precedes(s, 'displayed', lantern, timer)
            o = self.clock.observables()
            ok = (lantern and timer and bool(o['s05/lamp_bedside.lit'])
                  and all(.24 <= o[f's05/curtains_curtain_{a}.open_frac'] <= .40 for a in 'ab')
                  and all(on(n, BEDRUG) for n in (DINO, HIPPO)) and apart(box(DINO), box(HIPPO))
                  and np.linalg.norm(xy(DINO) - xy(HIPPO)) < .35 and dist(xy(DINO), self.fixed[DESK][:2])
                  < dist(xy(HIPPO), self.fixed[DESK][:2]))
        return bool(ok), bool(bad)

    def sample(self, b):
        d, s = b.data, self.state
        bad = (b.unstable or d.warning.number.any() or self.people.violation(b, s)
               or np.linalg.norm(d.xpos[self.protected] - s['positions'], axis=1).max() > .015
               or joint(b, 'shell_door_s05_door') < 1.2 or storage_open(self.clock.observables())
               or np.max(np.abs(d.qpos[self.cabinet] - s['closed'])) > .025
               or any(dist(d.body(n).xpos, start) > .015 or dist(d.body(n).xmat, self.axes[n]) > .12
                      for n, start in self.fixed.items()))
        ok, fault = self.transfer(b)
        s['unsafe'] = bool(s['unsafe'] or bad or fault)
        s['complete'] = held(s, 'since', ok and not s['unsafe'] and released(b), b.t, .4)
