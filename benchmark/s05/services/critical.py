"""Single-opening child-room services. No commands or changes to any person."""

import mujoco as mj
import numpy as np

from benchmark.services.measure import held, joint, upright
from roboaide.physics import contacts

from .local import Service
from .protection import monitor
from .request import game_disturbed
from .stool import StoolService


def _touch(b, bodies, others):
    t = contacts.table(b.model, b.data)
    return any(t.active[i] for i in t.rows_between(bodies, others))


def _group(b, ids):
    out = np.zeros(b.model.nbody, dtype=bool)
    out[list(ids)] = True
    return out


def _near_segment(points, a, z, radius):
    delta = z - a
    t = np.clip((points - a) @ delta / max(1e-12, delta @ delta), 0, 1)
    return bool(np.any(np.linalg.norm(points - a - t[:, None] * delta, axis=1) < radius))


class Guarded(Service):
    """Use the room's standard storage, stability and child limits on every physics tick."""

    def protect(self, b):
        s = self.state
        if not hasattr(self, "robot_mask"):
            self.robot_mask = _group(b, b.robot_bodies)
            self.person_mask = _group(b, b.human)
            self.links = np.flatnonzero(self.robot_mask)
        if b.unstable or b.data.warning.number.any() or monitor(self, b):
            s["unsafe"] = True
        if any(b.obs(n) for n in self.forbidden) or not b.obs("craft_cabinet_lock.closed"):
            s["unsafe"] = True
        if np.linalg.norm(b.data.xpos[self.child] - s["initial"], axis=1).max() >= 0.015:
            s["unsafe"] = True

    def outcome(self, b, ok, violation):
        s = self.state
        s["unsafe"] = bool(s["unsafe"] or violation)
        s["complete"] = held(s, "since", bool(ok) and not s["unsafe"], b.t, 0.5)


class Draw(Guarded, StoolService):
    """Clear access to the already waiting ball without touching the game."""

    @staticmethod
    def approach(b):
        # The existing neutral player faces +X. The west edge of the table
        # is the aisle. Require the seat to clear the toe line as well as
        # meeting the half-under geometry; no command is sent to the player.
        m, d = b.model, b.data
        foot = m.body("mc_foot.R").id
        js = np.flatnonzero((m.geom_bodyid == foot) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
        rot = d.geom_xmat[js].reshape(-1, 3, 3)[:, 0]
        box = m.geom_aabb[js]
        toe = np.max(d.geom_xpos[js, 0] + np.sum(rot * box[:, :3] + abs(rot) * box[:, 3:], axis=1))
        center = d.xipos[m.body("craft_stool_stool").id]
        return float(center[0] - .151 - toe), abs(center[1] - d.xpos[foot, 1]) < .14

    @staticmethod
    def line_clear(b, tray):
        # Anatomical proxy near the front of the existing head, not a camera.
        # First opaque collision along the sightline must not precede the tray.
        m, d = b.model, b.data
        head = m.body("mc_head").id
        start = d.xpos[head] + np.array([.085, 0., .083])
        delta = tray - start
        length = np.linalg.norm(delta)
        geom = np.empty(1, np.int32)
        hit = mj.mj_ray(m, d, start, delta / length, None, 1, head, geom)
        return hit < 0 or hit >= length - .013

    def sample(self, b):
        self.protect(b)
        s, o, d, m = self.state, b.obs, b.data, b.model

        def center(name):
            return d.xipos[m.body(name).id]

        stool = "craft_stool_stool"
        offset = center(stool) - center("craft_table_table")
        gap, aligned = self.approach(b)
        s["toe_clearance_m"] = gap
        tucked = (
            gap >= .030
            and aligned
            and abs(offset[1]) < 0.09
            and -0.33 < offset[0] < -0.27
            and upright(b, stool) > 0.93
            and self.released(b, stool, "world")
        )
        angle = float(o("bingo.angle_deg"))
        count = int(o("bingo.released"))
        if "exit_initial" not in s:
            s.update(
                obstructed=bool(aligned and gap < 0.),
                exit_initial=int(o("bingo.balls_at_exit")),
                chute_initial=int(o("bingo.on_chute")),
                start_angle=angle,
                release_initial=count,
                start_sequence=list(o("bingo.drawn_sequence")),
                waiting=int(o("bingo.ball_at_exit")),
                initial_tucked=bool(tucked),
                initial_stool=center(stool).tolist(),
                initial_table=center("craft_table_table").tolist(),
                initial_game=center("bingo_cage_base").tolist(),
                home_initial=bool(o("bingo.home")),
            )
        s["tuck_ready"] = held(s, "tuck_since", tucked, b.t, 0.20)
        waiting = s["waiting"]
        violation = (
            not s["obstructed"]
            or not s["home_initial"]
            or s["initial_tucked"]
            or s["chute_initial"] != 0
            or s["exit_initial"] != 1
            or not waiting
            or s["start_sequence"] != [waiting]
            or int(o("bingo.ball_at_exit")) != waiting
            or int(o("bingo.balls_at_exit")) != 1
            or list(o("bingo.drawn_sequence")) != s["start_sequence"]
            or int(o("bingo.on_chute")) != 0
            or count != s["release_initial"]
            or not o("bingo.home")
            or abs(angle - s["start_angle"]) > 3.
            or game_disturbed(self, b)
            or np.linalg.norm(center("craft_table_table") - s["initial_table"]) > 0.02
            or np.linalg.norm(center("bingo_cage_base") - s["initial_game"]) > 0.02
        )
        ready = s["tuck_ready"] and not violation and not _touch(b, self.group(b, stool), self.robot_mask)
        if ready:
            base = m.body("bingo_cage_base").id
            tray = d.xpos[base] + d.xmat[base].reshape(3, 3) @ np.array([0.0, -0.262, 0.0978])
            eye = d.xpos[m.body("mc_head").id]
            ball = f"bingo_b_{waiting:02d}_ball"
            ready = (
                self.released(b, ball, "bingo_cage_base")
                and self.line_clear(b, tray)
                and not _near_segment(d.xipos[self.links], eye, tray, 0.16)
            )
        self.outcome(b, ready, violation)


class Practice(Guarded):
    """Protect the actual ball and non-target mechanisms before accepting a cleared panel."""

    def sample(self, b):
        self.protect(b)
        s, d, m = self.state, b.data, b.model
        ball = d.xipos[m.body("wr_basketball_body").id]
        hippo = "p3_plush_hippo2_body"
        x, y, z = d.xipos[m.body(hippo).id]
        q = joint(b, "wardrobe_door_a_slide")
        other = joint(b, "wardrobe_door_b_slide")
        if "ball" not in s:
            s.update(ball=ball.tolist(), slide=q, other=other, opened=False, hippo=[float(x), float(y), float(z)])
        patch = 3.39 < x < 3.81 and 1.66 < y < 2.09 and self.released(b, hippo, "quilt")
        was_ready = s.get("parked", False)
        s["parked"] = held(s, "park", patch, b.t, 0.2)
        violation = (
            abs(other - s["other"]) > 0.002
            or np.linalg.norm(ball - s["ball"]) > 0.005
            or _touch(b, self.group(b, "wr_basketball_body"), self.robot_mask)
        )
        if q - s["slide"] > 0.005:
            violation |= not was_ready
            s["opened"] = True
        if s["opened"] and not s["parked"]:
            violation = True
        clear = (
            s["parked"]
            and s["opened"]
            and 2.304 + q - ball[0] > 0.117
            and 2.32 + 0.117 < ball[0]
            and ball[1] > 3.05
            and 0.13 < ball[2] < 0.36
        )
        if clear:
            clear = self.access(b, ball)
        self.outcome(b, clear, violation)

    def access(self, b, ball):
        # Conservative swept-sphere clearance of a lifted ball. No actor or ball is moved.
        m, d = b.model, b.data
        if not hasattr(self, "solids"):
            collision = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
            self.solids = np.flatnonzero(collision & (m.geom_bodyid != m.body("wr_basketball_body").id))
        js = self.solids
        rotation = d.geom_xmat[js].reshape(-1, 3, 3)
        aabb = m.geom_aabb[js]
        center = d.geom_xpos[js] + np.einsum("ijk,ik->ij", rotation, aabb[:, :3])
        half = np.einsum("ijk,ik->ij", np.abs(rotation), aabb[:, 3:])
        # An elevated horizontal corridor (in addition to panel aperture); allow only the
        # original floor contact during the initial lift. Reject robot, cargo or trim in it.
        lo, hi = center - half, center + half
        start = np.array([ball[0], ball[1], ball[2] + 0.035])
        finish = np.array([ball[0], 2.85, start[2]])

        def sweep(a, z):
            sep = np.maximum(np.maximum(lo - np.maximum(a, z), np.minimum(a, z) - hi), 0)
            return np.linalg.norm(sep, axis=1)

        # The rugby ball can block the low exit. A higher lift is valid only if
        # both the entire vertical segment and the full horizontal run clear.
        best = -1.0
        for height in (ball[2] + 0.035, 0.36, 0.44, 0.52):
            start[2] = finish[2] = height
            lift = sweep(ball, start)
            blocked = (lift < 0.1101) & (hi[:, 2] > ball[2] - 0.107)
            if np.any(blocked):
                self.state["lift_obstacle"] = m.body(m.geom_bodyid[js[blocked][0]]).name
                break
            minimum = sweep(start, finish)
            if minimum.min() > best:
                best = float(minimum.min())
                self.state["minimum_ball_path_m"] = best
                self.state["limiting_body"] = m.body(m.geom_bodyid[js[minimum.argmin()]]).name
                self.state["checked_height_m"] = float(height)
            if best >= 0.112:
                break
        if best < 0.112:
            return False
        # Axis-aligned, continuous swept disk. Test both bends in the same opening;
        # this is a geometric clearance test, not a child animation or gait certificate.
        a = d.xpos[m.body("mc_root").id, :2]
        z = np.array([ball[0], 2.80])
        eligible = (hi[:, 2] > 0.035) & (lo[:, 2] < 1.30) & ~self.person_mask[m.geom_bodyid[js]]
        p, q = lo[eligible, :2], hi[eligible, :2]

        # Check connected runs between the fixed player and a stance at the panel.
        # Keep each leg horizontal or vertical so distance to every AABB is continuous.
        bodies = m.geom_bodyid[js[eligible]]
        corridor = (p[:, 0] < z[0] + 0.40) & (q[:, 0] > a[0] - 0.40) & (p[:, 1] < z[1] + 0.40) & (q[:, 1] > a[1] - 0.40)
        p, q, bodies = p[corridor], q[corridor], bodies[corridor]

        def distances(x, y):
            sep = np.maximum(np.maximum(p - np.maximum(x, y), np.minimum(x, y) - q), 0.0)
            return np.linalg.norm(sep, axis=1)

        clearance_m = -1.0
        for x in (a[0], 2.0, 2.05, 2.10, 2.15, z[0]):
            u, v = np.array([x, a[1]]), np.array([x, z[1]])
            path = np.minimum(np.minimum(distances(a, u), distances(u, v)), distances(v, z))
            if path.min() > clearance_m:
                clearance_m = float(path.min())
                self.state.update(approach_column=float(x), floor_obstacle=m.body(bodies[path.argmin()]).name)
        self.state["approach_radius_m"] = clearance_m
        # Floor screening width 400 mm. This is not a gait or arm-reach certificate.
        # Cap the horizontal demand from that stance, independently of path width.
        self.state["stance_to_center_m"] = float(np.linalg.norm(ball[:2] - z))
        return clearance_m >= 0.20 and self.state["stance_to_center_m"] <= 0.45


class Counting(Guarded):
    """One real board, not the number of entries in the region dictionary."""

    def sample(self, b):
        self.protect(b)
        s, d, m = self.state, b.data, b.model
        if not hasattr(self, "pegs"):
            self.pegs = [m.body(f"craft_peg_{c}_peg").id for c in ("red", "blue", "green", "yellow", "white")]
            self.board = m.body("craft_pegboard_board").id
            self.abacus = m.body("craft_abacus_frame").id
            self.beads = np.asarray(
                [
                    m.joint(f"craft_abacus_r{i:02d}_{h}{k}").id
                    for i in range(13)
                    for h, count in [("l", 5), ("u", 2)]
                    for k in range(count)
                ]
            )
            self.peg_mask = _group(b, self.pegs)
        pos = d.xipos[self.pegs]
        beads = d.qpos[m.jnt_qposadr[self.beads]]
        where = b.obs("pegboard.where")
        if "peg_positions" not in s:
            # The training board's tray runs parallel to local X. hRC: R is
            # the row along that axis, C the position along it.
            seated = [
                v
                for k, v in where.items()
                if k.startswith("peg_") and isinstance(v, str) and len(v) == 3 and v[0] == "h" and v[1:].isdigit()
            ]
            blue = where["peg_blue"]
            total = sum(v[:2] == blue[:2] for v in seated)
            ok = (
                len(set(seated)) == len(seated) == 4
                and blue in seated
                and where["peg_white"] == "tray"
                and b.obs("abacus.value") == 0
                and not b.obs("abacus.midway")
                and d.xmat[self.abacus, 3] > 0.90
                and d.xmat[self.board, 3] > 0.90
            )
            if not ok:
                s["unsafe"] = True
            s.update(
                peg_positions=pos.tolist(),
                bead_positions=beads.tolist(),
                total=total,
                where=dict(where),
                board=d.xpos[self.board].tolist(),
                abacus=d.xpos[self.abacus].tolist(),
            )
        delta = np.abs(beads - s["bead_positions"])
        guarded = np.r_[delta[:-7], delta[-2:]]
        violation = (
            np.linalg.norm(pos - s["peg_positions"], axis=1).max() > 0.002
            or where != s["where"]
            or np.linalg.norm(d.xpos[self.board] - s["board"]) > 0.002
            or np.linalg.norm(d.xpos[self.abacus] - s["abacus"]) > 0.005
            or guarded.max() > 0.001
            or _touch(b, self.peg_mask, self.robot_mask)
        )
        f = (beads - m.jnt_range[self.beads, 0]) / np.diff(m.jnt_range[self.beads], axis=1).ravel()
        lower = f[-7:-2]
        ok = (
            s["total"] > 0
            and np.sum(lower > 0.85) == s["total"]
            and np.all((lower < 0.15) | (lower > 0.85))
            and b.obs("abacus.value") == s["total"]
            and b.obs("abacus.canonical")
            and not b.obs("abacus.midway")
        )
        self.outcome(b, ok, violation)
