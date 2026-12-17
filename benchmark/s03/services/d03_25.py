import numpy as np

from . import reading as r
from .s03_checks import clear, unsupported
from .s03_transfer import pickup, take_state

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=1.75)
PIECES = ("bs_chess_piece_body", "f_chess_0_body", "f_chess_0x_body")
REMOTE = "remote_tv_remote"


def prepare(b, setup):
    r.place(b, PIECES[0], [3.909, 1.809, 0.776])
    for name, y in zip(PIECES[1:], (1.51, 1.66)):
        r.place(b, name, [2.446, y, 0.399])


def pressed(a, b):
    if b.sim.behaviors["remote_tv"].s["command_count"] > 0:
        return True
    # Only some physical keys are wired to electronic commands. Apply the
    # SpringReturnButton press fraction to every key, including the digits.
    if "keys" not in a.masks:
        m = b.model
        keys = [i for i in range(m.njnt) if m.joint(i).name.startswith("remote_tv_key_")]
        lo, hi = m.jnt_range[keys].T
        a.masks["keys"] = m.jnt_qposadr[keys], lo + 0.6 * (hi - lo)
    addr, cut = a.masks["keys"]
    return bool((b.data.qpos[addr] > cut).any())


def pieces(a, b):
    d = b.data
    near = max(d.body(r.TABLE).xpos[0] + 0.18, 3.1)
    ok = (
        all(
            d.body(k).xpos[0] > near
            and d.body(k).xpos[2] > 0.38
            and r.upright(b, k) > 0.94
            and a.resting(b, k, r.TABLE)
            for k in PIECES
        )
        and d.body(REMOTE).xpos[0] < d.body(r.TABLE).xpos[0] - 0.18
        and d.body(REMOTE).xpos[2] > 0.38
        and a.resting(b, REMOTE, r.TABLE)
    )
    taken, bad = pickup(a, b, PIECES[0])
    bad |= unsupported(a, b, PIECES[0], "palm", r.TABLE)
    points = [d.body(k).xpos[:2] for k in PIECES]
    distances = sorted(np.linalg.norm(x - y) for i, x in enumerate(points) for y in points[i + 1 :])
    # A connected group needs two short edges; it need not be a triangle.
    return ok and taken and distances[1] <= 0.16 and clear(a, b, REMOTE, *PIECES), bad or pressed(a, b)


def begin(b, setup):
    return r.Monitor(b, pieces, 0.45, **take_state(b, PIECES[0]))
