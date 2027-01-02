"""Watching a running simulation for penetration, tunnelling, bodies leaving the room and numerical blow-up (Monitor).
These are opt-in physics diagnostics. The episode loop only watches for solver instability."""

import collections
import time

import mujoco
import numpy as np

DEEP = (0.001, 0.003, 0.010)  # penetration bins (m)
FAST = 0.002  # m: tunnelling is checked only when a body moved more than this since the previous check,
FAST_SPEED = 1.0  # m/s: or faster than this on average over that time, whichever is less (dt-independent: at one
#                                       check per 2 ms step both are 2 mm; at 1 ms per check the speed keeps the 1 m/s criterion)
BLOWUP = 30.0  # m/s; faster counts as numerical blow-up
FAST_SLIDE = (
    0.5  # m/s: touching something else with a horizontal speed above this is recorded (see Monitor.fast_slides)
)


HELD = 0.2  # s: penetration lasting longer than this counts as "held"; shorter ones are impacts


def com_velocity(model, data, bodies, dofs):
    """World linear velocity of the centre of mass of free bodies (`bodies`: body ids, `dofs`: the first dof of each free joint).
    The linear part of a free joint's qvel is the velocity of the body FRAME ORIGIN, which for a spinning object whose origin is a few
    centimetres from its centre of mass reads many metres per second although the object is not going anywhere (an oxygen-bottle
    cup "at 13.6 m/s" was only spinning). Speeds and kicks are therefore measured at the centre of mass.
    Orientations are taken from data.xmat, which after a step is one step old; the error is the rotation of one step."""
    v = data.qvel[dofs[:, None] + np.arange(3)]
    w = data.qvel[dofs[:, None] + 3 + np.arange(3)]  # angular velocity in the body frame
    R = data.xmat[bodies].reshape(-1, 3, 3)
    return v + np.einsum("kij,kj->ki", R, np.cross(w, model.body_ipos[bodies]))


class Monitor:
    """Checks four things every step: penetration, tunnelling, leaving the room, numerical blow-up.
    penetration  a contact's dist cannot be used directly as the penetration depth: with predicted contacts within the step, a
                 pair that has not touched yet also reports a large negative number (the equivalent distance the solver works
                 back from). So when dist exceeds 1 mm, mj_geomDistance measures the true distance of the two geoms, and that
                 counts.
    two kinds    penetration at the moment of impact (about 0.41 x 5 ms x speed with overdamped contacts) and held penetration
                 are counted separately; their criteria differ anyway.
    tunnelling   a ray along the absolute displacement of the centre of mass would count two things moving together (a pill
                 with its blister pack, things in a drawer with the drawer) as passing through. So the relative displacement is
                 taken in the frame of the body passed through, and one of the moving object's own collision pieces (one that
                 can collide with the other by the rules) must really have crossed the other's surface.
                 (A "collision shapes within 5 mm" criterion does not work: something that really passed through is already
                 far away one step later and would be missed.)"""

    def __init__(self, model, data, owner):
        self.m, self.d, self.owner = model, data, owner
        self.free = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
        self.fbody = np.array([model.jnt_bodyid[j] for j in self.free], int)
        self.fadr = np.array([model.jnt_dofadr[j] for j in self.free], int)
        self.prev = data.xipos[self.fbody].copy()
        self._t_prev = float(
            data.time
        )  # simulated time of the previous check (the gate is a distance or a speed over it)
        self.prev_pos, self.prev_mat = data.xpos.copy(), data.xmat.copy()
        lo, hi = data.xpos[1:].min(0), data.xpos[1:].max(0)
        self.bounds = (lo - [0.5, 0.5, 0.3], hi + [0.5, 0.5, 0.5])
        self.deep = {}  # (object, object) -> deepest real penetration (impacts included)
        self.held = {}  # (object, object) -> deepest penetration while held
        self.run = {}  # (object, object) -> (seconds in penetration without a break, deepest in this run)
        self.reported = (
            0  # contacts reported deeper than 1 mm without real penetration (predicted contacts' equivalent distance)
        )
        self.tunnels, self.escaped, self.blowups = (
            {},
            {},
            {},
        )  # tunnelling deduplicated by (object, object passed through): count and top speed
        self.fast_slides = {}  # object -> (seconds touching something with horizontal speed above FAST_SLIDE, top horizontal
        #                                     speed). Recorded, not judged: in the engine's contact model a sliding object is pushed off
        #                                     its support (about 1.8 mm at 1 m/s, and tall thin things fall over spuriously); this counts
        #                                     whether anything actually reaches that speed range
        self.touched = collections.defaultdict(
            set
        )  # body -> bodies touched recently, to tell "hit" from "passed through"
        self.steps = 0
        self._geomid = np.zeros(1, np.int32)
        self.body_geoms = collections.defaultdict(list)
        for g in range(model.ngeom):
            if model.geom_contype[g] or model.geom_conaffinity[g]:
                self.body_geoms[int(model.geom_bodyid[g])].append(g)
        self.excluded = {int(x) for x in model.exclude_signature}

    def collidable(self, ga, gb):
        """Whether two geoms can make contact by the model's rules: collision masks, exclude, same body, parent and child."""
        m = self.m
        if not ((m.geom_contype[ga] & m.geom_conaffinity[gb]) or (m.geom_contype[gb] & m.geom_conaffinity[ga])):
            return False
        ba, bb = int(m.geom_bodyid[ga]), int(m.geom_bodyid[gb])
        wa, wb = int(m.body_weldid[ba]), int(m.body_weldid[bb])
        if wa == wb:
            return False
        if (
            ((min(ba, bb) << 16) | max(ba, bb)) in self.excluded
            or ((ba << 16) | bb) in self.excluded
            or ((bb << 16) | ba) in self.excluded
        ):
            return False
        if (
            wa != 0
            and wb != 0
            and (int(m.body_weldid[m.body_parentid[wa]]) == wb or int(m.body_weldid[m.body_parentid[wb]]) == wa)
        ):
            return False
        return True

    def step(self):
        m, d = self.m, self.d
        self.steps += 1
        span = max(float(d.time) - self._t_prev, float(m.opt.timestep))  # simulated time since the previous check
        now = collections.defaultdict(set)
        seen = {}
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 < 0 or c.geom2 < 0:
                continue
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            r1, r2 = int(m.body_rootid[b1]), int(m.body_rootid[b2])
            now[r1].add(r2)
            now[r2].add(r1)
            if c.dist < -DEEP[0]:
                a, b = self.owner(b1), self.owner(b2)
                if a == b:
                    continue
                real = float(
                    mujoco.mj_geomDistance(m, d, int(c.geom1), int(c.geom2), 0.0, None)
                )  # only a negative value is real penetration
                if real > -DEEP[0]:
                    self.reported += 1
                    continue
                key = (a, b) if a < b else (b, a)
                seen[key] = min(seen.get(key, 0.0), real)
        for key, depth in seen.items():
            if depth < self.deep.get(key, 0.0):
                self.deep[key] = depth
            secs, worst = self.run.get(key, (0.0, 0.0))
            secs, worst = secs + span, min(worst, depth)
            self.run[key] = (secs, worst)
            if secs >= HELD - 1e-9 and depth < self.held.get(
                key, 0.0
            ):  # held for 0.2 s or more: record the depth now (not the moment of impact)
                self.held[key] = depth
        for key in [k for k in self.run if k not in seen]:
            del self.run[key]
        position = d.xipos[self.fbody]
        move = position - self.prev
        distance = np.linalg.norm(move, axis=1)
        for k in np.flatnonzero(distance > min(FAST, FAST_SPEED * span)):
            body = int(self.fbody[k])
            hit = mujoco.mj_ray(m, d, self.prev[k], move[k] / distance[k], None, 1, body, self._geomid)
            if not (0 <= hit < distance[k]) or self._geomid[0] < 0:
                continue
            g = int(self._geomid[0])
            ob = int(m.geom_bodyid[g])
            other, root = int(m.body_rootid[ob]), int(m.body_rootid[body])
            if other == root or other in now[root] or other in self.touched[root]:
                continue
            key = (self.owner(body), self.owner(ob))
            if key[0] == key[1]:
                continue
            # relative motion: where the previous centre of mass would be now had it moved with the body passed through; the path
            # from there to the current position is the path relative to that body
            carried = d.xpos[ob] + d.xmat[ob].reshape(3, 3) @ (
                self.prev_mat[ob].reshape(3, 3).T @ (self.prev[k] - self.prev_pos[ob])
            )
            rel = position[k] - carried
            length = float(np.linalg.norm(rel))
            if length < 1e-6:
                continue
            crossed = mujoco.mj_ray(m, d, carried, rel / length, None, 1, body, self._geomid)
            if not (0 <= crossed < length) or int(self._geomid[0]) != g:
                continue
            # the centre of mass sweeping through is not the collision shape passing through (a hollow piece of furniture has its
            # centre of mass in its cavity and "sweeps" the things in its drawers): the centre of one of the object's own collision
            # pieces (one that can collide with the other by the rules) must also have crossed the other's surface, relative to it
            through = False
            for x in [x for x in self.body_geoms.get(body, []) if self.collidable(x, g)][:32]:
                reach = mujoco.mj_ray(m, d, d.geom_xpos[x] - rel, rel / length, None, 1, body, self._geomid)
                if 0 <= reach < length and int(self._geomid[0]) == g:
                    through = True
                    break
            if not through:
                continue
            count, fastest, first = self.tunnels.get(key, (0, 0.0, round(d.time, 3)))
            self.tunnels[key] = (count + 1, max(fastest, round(length / span, 2)), first)
        vel = com_velocity(m, d, self.fbody, self.fadr)
        speed = np.abs(vel).max(axis=1)
        for k in np.flatnonzero(speed > BLOWUP):
            self.blowups.setdefault(self.owner(int(self.fbody[k])), round(float(speed[k]), 1))
        planar = np.hypot(vel[:, 0], vel[:, 1])
        for k in np.flatnonzero(planar > FAST_SLIDE):
            root = int(m.body_rootid[self.fbody[k]])
            if now.get(root):
                name = self.owner(int(self.fbody[k]))
                secs, fastest = self.fast_slides.get(name, (0.0, 0.0))
                self.fast_slides[name] = (secs + span, max(fastest, round(float(planar[k]), 2)))
        out = ((position < self.bounds[0]) | (position > self.bounds[1])).any(axis=1)
        for k in np.flatnonzero(out):
            self.escaped.setdefault(self.owner(int(self.fbody[k])), [round(float(x), 2) for x in position[k]])
        self.prev = position.copy()
        self._t_prev = float(d.time)
        self.prev_pos[:], self.prev_mat[:] = d.xpos, d.xmat
        self.touched = now

    def report(self):
        d = self.d
        pairs = sorted(self.deep.items(), key=lambda kv: kv[1])
        held = sorted(self.held.items(), key=lambda kv: kv[1])
        return dict(
            steps=self.steps,
            deep_pairs={f">{int(t * 1000)}mm": sum(1 for _, v in pairs if v < -t) for t in DEEP},
            held_pairs={
                f">{int(t * 1000)}mm": sum(1 for _, v in held if v < -t) for t in DEEP
            },  # held for 0.2 s or more; acceptance looks at this group
            worst=[(a, b, round(v * 1000, 2)) for (a, b), v in pairs[:25]],
            worst_held=[(a, b, round(v * 1000, 2)) for (a, b), v in held[:25]],
            speculative_only=self.reported,
            tunnels=len(self.tunnels),
            tunnel_events=[
                dict(body=a, through=b, steps=n, speed=v, t=t)
                for (a, b), (n, v, t) in sorted(self.tunnels.items(), key=lambda kv: -kv[1][0])[:60]
            ],
            escaped=self.escaped,
            blowups=self.blowups,
            fast_slides={
                k: dict(seconds=round(n, 3), top_speed=v)
                for k, (n, v) in sorted(self.fast_slides.items(), key=lambda kv: -kv[1][0])[:40]
            },
            warnings={
                mujoco.mjtWarning(w).name: int(d.warning[w].number)
                for w in range(len(d.warning))
                if d.warning[w].number
            },
            finite=bool(np.isfinite(d.qpos).all()),
        )


# ====================================================================================================
# Penetration watch over a whole episode: Monitor (penetration, tunnelling, leaving the room, divergence) run every EVERY_S seconds of
# simulated time (EVERY_S / timestep steps, at least 1),
# with held penetration measured in simulated time and warnings raised once per pair or object.


EVERY_S = 0.02
WARN_HELD_M = DEEP[1]


class BenchMonitor(Monitor):
    def __init__(self, backend, every_s=EVERY_S, on_warning=None):
        self.b = backend
        cache = {}

        def owner(body):
            v = cache.get(body)
            if v is None:
                v = cache[body] = backend.owner(body)
            return v

        super().__init__(backend.model, backend.data, owner)
        self.every_s = float(every_s)
        self.every = max(int(round(self.every_s / float(backend.model.opt.timestep))), 1)  # steps between checks
        self.on_warning = on_warning
        self._k = 0
        self.wall = 0.0
        self.checks = 0
        self.held2 = {}  # (a, b) -> deepest penetration while held (0.2 s counted over the check interval)
        self.longest = {}  # (a, b) -> (longest held run in seconds, deepest in that run)
        self._warned = set()
        self._dt = float(self.m.opt.timestep)
        self._last_t = float(self.d.time)

    def tick(self, force=False):
        self._k += 1
        if not force and self._k % self.every:
            return
        t0 = time.perf_counter()
        span = max(float(self.d.time) - self._last_t, self._dt)  # simulated time since the previous check
        self._last_t = float(self.d.time)
        self.step()
        self.checks += 1
        for key, (_, worst) in self.run.items():
            dur = self.longest.get(key, (0.0, 0.0))
            secs = getattr(self, "_secs", {}).get(key, 0.0) + span
            self._secs = getattr(self, "_secs", {})
            self._secs[key] = secs
            if secs >= HELD and worst < self.held2.get(key, 0.0):
                self.held2[key] = worst
            if secs > dur[0]:
                self.longest[key] = (secs, min(worst, dur[1]))
        for key in [k for k in getattr(self, "_secs", {}) if k not in self.run]:
            del self._secs[key]
        self._warn()
        self.wall += time.perf_counter() - t0

    def _warn(self):
        if self.on_warning is None:
            return
        for key, depth in self.held2.items():
            if depth < -WARN_HELD_M and ("held", key) not in self._warned:
                self._warned.add(("held", key))
                self.on_warning(what="held", pair=list(key), depth_mm=round(-depth * 1000, 2))
        for key, (n, v, t) in self.tunnels.items():
            if ("tunnel", key) not in self._warned:
                self._warned.add(("tunnel", key))
                self.on_warning(what="tunnel", pair=list(key), speed=v, t=t)
        for k, pos in self.escaped.items():
            if ("escaped", k) not in self._warned:
                self._warned.add(("escaped", k))
                self.on_warning(what="escaped", body=k, pos=pos)
        for k, v in self.blowups.items():
            if ("blowup", k) not in self._warned:
                self._warned.add(("blowup", k))
                self.on_warning(what="blowup", body=k, speed=v)

    def summary(self):
        r = self.report()
        held = sorted(self.held2.items(), key=lambda kv: kv[1])
        r.pop("held_pairs", None)
        r.pop("worst_held", None)
        r["held_pairs"] = {f">{int(t * 1000)}mm": sum(1 for _, v in held if v < -t) for t in DEEP}
        r["worst_held"] = [
            dict(pair=[a, b], depth_mm=round(-v * 1000, 2), longest_s=round(self.longest.get((a, b), (0.0, 0.0))[0], 3))
            for (a, b), v in held[:25]
        ]
        r["deepest_held"] = r["worst_held"][0] if r["worst_held"] else None
        r["longest_contact_in_depth"] = sorted(
            ([list(k), round(v[0], 3), round(-v[1] * 1000, 2)] for k, v in self.longest.items()), key=lambda x: -x[1]
        )[:10]
        r.update(
            every_s=self.every_s,
            every_steps=self.every,
            checks=self.checks,
            monitor_wall_s=round(self.wall, 3),
            held_threshold_s=HELD,
            deep_bins_mm=[t * 1000 for t in DEEP],
        )
        return r
