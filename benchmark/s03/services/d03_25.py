from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE)
SETUP = dict(settle_s=1.75)
PIECES = ("bs_chess_piece_body", "f_chess_0_body", "f_chess_0x_body")


def prepare(b, setup):
    r.place(b, PIECES[0], [3.909, 1.809, 0.776])
    for name, y in zip(PIECES[1:], (1.51, 1.66)):
        r.place(b, name, [2.446, y, 0.399])
