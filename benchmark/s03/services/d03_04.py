"""Two independent cycles on the simulated living-room test line."""
from benchmark.services.drill import LineDrill

from . import reading as r

SCENE_STATE = 'empty'
OPTIONS = dict(resident=r.SOFA, robot_pose='living_centre')
SETUP = dict(settle_s=0.8)


def prepare(b, setup):
    b.sim.behaviors['call'].reserve_test_line(('alarm_pendant/call_press', 's03_call_panel/pull_cord'), 's03_call_panel/panel_cancel')


def begin(b, setup):
    return LineDrill(b, {'alarm_pendant_call_press': 'alarm_pendant/call_press',
                         's03_call_panel_pull_cord': 's03_call_panel/pull_cord'},
                     ('s03_call_panel_panel_cancel', 's03_call_panel/panel_cancel'),
                     protected=('s03_call_panel_panel_call',))
