"""Two independent cycles on the simulated bedside test line."""
from benchmark.services.drill import LineDrill

SCENE_STATE = 'semi'
OPTIONS = {'lite': False, 'robot_pose': 'aisle_north'}


def prepare(b, setup):
    b.sim.behaviors['call'].reserve_test_line(('panel', 'pull'), 'panel')


def begin(b, setup):
    return LineDrill(b, {'call_panel_call': 'panel', 'call_panel_pull': 'pull'},
                     ('call_panel_cancel', 'panel'), protected=('call_button',), bedside=True)
