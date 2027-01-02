"""Living room: hand-crank bingo cage with 75 numbered balls, master board, cards, marker chips. Both types only READ
the results of real physics; they move no body and change no joint:
    BingoDraw    the cage's readings: where each ball is (cage, pick-up pocket, chute, exit tray, elsewhere), the number in the
                 exit tray, the drawn sequence, crank turns, balls per turn (to judge one ball per turn)
    BingoBoard   the master board's readings: which ball sits in which hole, how many are right, which are wrong
Which ball comes out, when, and where it stops is geometry, contact and gravity (the cage asset's pocket, track, gate, chute and
exit tray).

Ported from an earlier implementation, logic unchanged.
"""

import math
import re

import numpy as np

from robocare.behaviors.core import Behavior, BindingError, In, Obs, register


def _numbers(names, given):
    """Ball name -> number: from `given` when there, else the last group of digits in the name ('bingo_ball_07_ball' -> 7, 'b42_ball' -> 42)."""
    out = {}
    for n in names:
        if n in given:
            out[n] = int(given[n])
            continue
        m = re.findall(r"\d+", n)
        if not m:
            raise BindingError(f"ball {n!r} has no number in its name; give it in parameter numbers")
        out[n] = int(m[-1])
    return out


@register
class BingoDraw(Behavior):
    """Bingo cage readings. Inputs: the poses of all balls, the cage-centre and exit-tray frames, the cage joint; reads and records
    only, applies no force. Each ball is placed in one of five regions: cage (closer than cage_r to the cage centre), pocket
    (between cage wall and track, i.e. carried by the pick-up pocket), tray (closer than tray_r to the exit tray's ball seat),
    chute (inside the chute box), away (anything else: taken, on the board, dropped).
    'Drawn' means a ball went from cage/pocket elsewhere (past the gate). Turns are split at each pass of the home position (pocket
    at the top) and the balls released in that turn are counted. A ball settled in the exit tray (in tray for dwell_s) has its
    number appended to drawn_sequence and is published as ball_at_exit."""

    every_s = 0.01
    contract = (
        "The cage asset: joint cage (forward is positive, 0 = pocket at the top), frames cage_center, tray, chute_top; each "
        "numbered ball a free body with its origin at the ball centre. Region sizes in the cage asset's description, bingo / regions."
    )
    inputs = dict(
        balls=In("body_pose", "{ball name: body} or a list of body names", many=True),
        center=In("frame_pose", "cage centre (cage_center)"),
        tray=In("frame_pose", "ball seat in the exit tray (tray)"),
        chute=In("frame_pose", "top of the chute (chute_top)", required=False),
        crank=In("joint_pos", "cage joint"),
        t=In("time"),
    )
    params = dict(
        numbers=({}, "", "{ball name: number}; default: the last digits in the name"),
        cage_r=(0.109, "m", "this close to the cage centre: in the cage"),
        track_r=(0.131, "m", "this close (and not in the cage): in the pick-up pocket"),
        tray_r=(0.009, "m", "this close to the exit seat: in the exit tray"),
        chute_box=([[-0.02, -0.125, -0.070], [0.02, 0.02, 0.03]], "m", "chute region (box in the chute frame)"),
        dwell_s=(0.25, "s", "in the exit tray this long: settled"),
        home_tol=(20.0, "deg", "this close to home: at home"),
        lap_margin=(
            15.0,
            "deg",
            "a turn counts as complete this far before home (a hand stopping slightly early still counts; the ball is past the gate 73 deg before home)",
        ),
    )
    observables = dict(
        ball_at_exit=Obs("int", "", "number of the ball settled in the exit tray; 0 when none"),
        balls_at_exit=Obs("int", "", "balls in the exit-tray region (should be 0 or 1)"),
        drawn_sequence=Obs("list", "", "numbers in the order they settled in the exit tray"),
        balls_in_cage=Obs("int", "", "balls in the cage"),
        in_pocket=Obs("int", "", "balls in the pick-up pocket (on the track)"),
        on_chute=Obs("int", "", "balls on the chute (the next one queues here while the last is not taken)"),
        away=Obs("list", "", "numbers of balls not on the machine (taken, dropped), ascending"),
        where=Obs("dict", "", "{number: 'cage'|'pocket'|'chute'|'tray'|'away'}"),
        turns=Obs("int", "", "complete forward turns (one per pass of home)"),
        angle_deg=Obs("float", "deg", "cage angle (0 = home)"),
        home=Obs("bool", "", "near home (pocket up, balls can be loaded)"),
        per_turn=Obs("list", "", "balls past the gate per turn (last 200 turns)"),
        last_turn=Obs("int", "", "balls of the last complete turn, -1 before the first"),
        released=Obs("int", "", "balls past the gate so far"),
        double_turns=Obs("int", "", "turns that released two or more"),
        empty_turns=Obs("int", "", "turns that released none"),
        last_draw_time=Obs("float", "s", "time the last ball settled in the exit tray, -1 before"),
    )

    def setup(self, info):
        b = self._bind.get("balls", {})
        self.names = list(b)
        self.num = _numbers(self.names, self.p["numbers"])
        if len(set(self.num.values())) != len(self.num):
            raise BindingError(f"behaviour {self.name} (BingoDraw): two balls have the same number")
        self.nums = np.array([self.num[n] for n in self.names])
        q0 = float(info["crank"]["pos"])
        self.s.update(
            ball_at_exit=0,
            balls_at_exit=0,
            drawn_sequence=[],
            balls_in_cage=0,
            in_pocket=0,
            on_chute=0,
            away=[],
            where={},
            turns=0,
            angle_deg=math.degrees(q0),
            home=True,
            per_turn=[],
            last_turn=-1,
            released=0,
            double_turns=0,
            empty_turns=0,
            last_draw_time=-1.0,
            _inside=None,
            _lap=int(math.floor((q0 + math.radians(self.p["lap_margin"])) / (2 * math.pi))),
            _lap_count=0,
            _tray_t={},
            _counted=[],
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        poses = inp["balls"]
        P = np.array([(poses[n] if isinstance(poses, dict) else poses[i])[0] for i, n in enumerate(self.names)])
        c, _ = inp["center"]
        tp, _ = inp["tray"]
        r = np.linalg.norm(P - c, axis=1)
        w = np.full(len(P), 4)  # 0 cage, 1 pocket, 2 chute, 3 tray, 4 away
        if "chute" in inp and inp["chute"] is not None:
            cp, cR = inp["chute"]
            L = (P - cp) @ cR
            lo, hi = np.array(p["chute_box"][0]), np.array(p["chute_box"][1])
            w[np.all((L >= lo) & (L <= hi), axis=1)] = 2
        w[np.linalg.norm(P - tp, axis=1) < p["tray_r"]] = 3
        w[r < p["track_r"]] = 1
        w[r < p["cage_r"]] = 0
        inside = w <= 1
        prev = s["_inside"]
        if prev is not None:
            out_now = int(np.count_nonzero(np.array(prev, bool) & ~inside))
            if out_now:
                s["released"] += out_now
                s["_lap_count"] += out_now
        s["_inside"] = [bool(v) for v in inside]
        # turns
        q = inp["crank"]
        s["angle_deg"] = math.degrees(q)
        lap = int(math.floor((q + math.radians(p["lap_margin"])) / (2 * math.pi)))
        if lap > s["_lap"]:
            for _ in range(lap - s["_lap"]):
                k = s["_lap_count"]
                s["per_turn"].append(k)
                s["last_turn"] = k
                s["double_turns"] += k > 1
                s["empty_turns"] += k == 0
                s["_lap_count"] = 0
            s["per_turn"] = s["per_turn"][-200:]
            s["turns"] += lap - s["_lap"]
            s["_lap"] = lap
        elif lap < s["_lap"]:  # turned backwards past home: no turn; counting resumes going forward
            s["_lap"] = lap
        a = (math.degrees(q) + 180.0) % 360.0 - 180.0
        s["home"] = abs(a) < p["home_tol"]
        # exit tray
        t = inp["t"]
        tt = s["_tray_t"]
        at = 0
        for i in np.nonzero(w == 3)[0]:
            k = str(int(self.nums[i]))
            tt.setdefault(k, t)
            if t - tt[k] >= p["dwell_s"]:
                at = int(k)
                if int(k) not in s["_counted"]:
                    s["_counted"].append(int(k))
                    s["drawn_sequence"].append(int(k))
                    s["last_draw_time"] = t
        on = {str(int(self.nums[i])) for i in np.nonzero(w == 3)[0]}
        for k in [k for k in tt if k not in on]:
            del tt[k]
        back = {int(self.nums[i]) for i in np.nonzero(w == 0)[0]}
        if s["_counted"] and back & set(s["_counted"]):  # a ball put back in the cage is counted again when drawn again
            s["_counted"] = [k for k in s["_counted"] if k not in back]
        s["ball_at_exit"] = at
        s["balls_at_exit"] = int(np.count_nonzero(w == 3))
        s["balls_in_cage"] = int(np.count_nonzero(w == 0))
        s["in_pocket"] = int(np.count_nonzero(w == 1))
        s["on_chute"] = int(np.count_nonzero(w == 2))
        s["away"] = sorted(int(v) for v in self.nums[w == 4])
        lab = ("cage", "pocket", "chute", "tray", "away")
        s["where"] = {str(int(k)): lab[int(v)] for k, v in zip(self.nums, w)}


@register
class BingoBoard(Behavior):
    """Master board readings: which ball sits in which hole. A ball whose centre is within tol of a hole's ball seat (horizontally
    and vertically) sits in it. Read-only."""

    every_s = 0.02
    contract = "The board asset: body board; parameter holes from its description's bingo_board.holes ({number: [x, y]}, board coordinates), z_ball from bingo_board.z_ball."
    inputs = dict(
        board=In("frame_pose", "the board body (or a frame at the asset origin)"),
        balls=In("body_pose", "{ball name: body} or a list of body names", many=True),
        t=In("time"),
    )
    params = dict(
        holes=({}, "m", "{number: [x, y]} hole centres (board coordinates)"),
        z_ball=(0.0211, "m", "centre height of a seated ball (board coordinates)"),
        tol=(0.005, "m", "ball centre this close to a seat: seated"),
        numbers=({}, "", "{ball name: number}; default: the last digits in the name"),
    )
    observables = dict(
        filled=Obs("dict", "", "{hole: number of the ball in it}"),
        n_filled=Obs("int", "", "holes with a ball"),
        n_correct=Obs("int", "", "balls in the hole of their own number"),
        wrong=Obs("list", "", "misplaced [hole, ball]"),
        board_filled=Obs("list", "", "75 booleans: hole k holds ball k"),
        on_board_loose=Obs("list", "", "balls above the board but in no hole"),
        last_change_time=Obs("float", "s", "time a ball last entered or left a hole, -1 before"),
    )

    def setup(self, info):
        if not self.p["holes"]:
            raise BindingError(
                f"behaviour {self.name} (BingoBoard): parameter holes must not be empty (bingo_board.holes in the board's description)"
            )
        self.names = list(self._bind.get("balls", {}))
        self.num = _numbers(self.names, self.p["numbers"])
        self.nums = np.array([self.num[n] for n in self.names])
        self.hk = np.array(sorted(int(k) for k in self.p["holes"]))
        self.hxy = np.array(
            [self.p["holes"][str(k)] if str(k) in self.p["holes"] else self.p["holes"][k] for k in self.hk], float
        )
        self.s.update(
            filled={},
            n_filled=0,
            n_correct=0,
            wrong=[],
            board_filled=[False] * int(self.hk.max()),
            on_board_loose=[],
            last_change_time=-1.0,
        )

    def step(self, inp, dt):
        s, p = self.s, self.p
        bp, bR = inp["board"]
        poses = inp["balls"]
        P = np.array([(poses[n] if isinstance(poses, dict) else poses[i])[0] for i, n in enumerate(self.names)])
        L = (P - bp) @ bR  # board coordinates
        filled, loose = {}, []
        near = np.abs(L[:, 2] - p["z_ball"]) < p["tol"]
        for i in np.nonzero(np.abs(L[:, 2] - p["z_ball"]) < 0.03)[0]:
            d = np.linalg.norm(self.hxy - L[i, :2], axis=1)
            j = int(np.argmin(d))
            if near[i] and d[j] < p["tol"]:
                filled[str(int(self.hk[j]))] = int(self.nums[i])
            elif d[j] < 0.03:
                loose.append(int(self.nums[i]))
        if filled != s["filled"]:
            s["last_change_time"] = inp["t"]
        s["filled"] = filled
        s["n_filled"] = len(filled)
        s["n_correct"] = sum(1 for k, v in filled.items() if int(k) == v)
        s["wrong"] = sorted([int(k), v] for k, v in filled.items() if int(k) != v)
        bf = [False] * len(s["board_filled"])
        for k, v in filled.items():
            if int(k) == v:
                bf[v - 1] = True
        s["board_filled"] = bf
        s["on_board_loose"] = sorted(loose)


def bindings_bingo(balls, P="bingo_cage_hand_crank", board=None, name="bingo", meta=None, board_meta=None):
    """Bingo cage (and optionally the master board, prefix `board`). balls: {ball name: body} (or a list of body names; the number
    is the last digits in the name). meta / board_meta: the two assets' descriptions (their sizes are used when given)."""
    par = {}
    if meta:
        g = meta["bingo"]
        par = dict(cage_r=g["R"] + 0.004, track_r=g["Rw"] + 0.004, chute_box=meta["regions"]["chute"]["box"])
    out = [
        dict(
            name=name,
            type="BingoDraw",
            bind=dict(
                balls=balls, center=f"{P}_cage_center", tray=f"{P}_tray", chute=f"{P}_chute_top", crank=f"{P}_cage"
            ),
            params=par,
        )
    ]
    if board:
        bp = (
            dict(holes=board_meta["bingo_board"]["holes"], z_ball=board_meta["bingo_board"]["z_ball"])
            if board_meta
            else {}
        )
        out.append(
            dict(name=name + "_board", type="BingoBoard", bind=dict(board=f"{board}_board", balls=balls), params=bp)
        )
    return out
