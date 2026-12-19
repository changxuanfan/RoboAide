from .care import open_desk, place


def prepare(b, setup):
    open_desk(b)
    place(b, 'paper_ball0', [1.36, -2.15, .657, 1., 0., 0., 0.])
    place(b, 'paper_ball1', [1.334, -1.625, .642, 1., 0., 0., 0.])
    place(b, 'paper_ball2', [.223, -2.20, .742, 1., 0., 0., 0.])
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])
