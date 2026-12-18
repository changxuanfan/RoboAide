from . import reading as r

SCENE_STATE = 'empty'
OPTIONS = dict(resident=r.SOFA, robot_pose='living_centre')
SETUP = dict(settle_s=0.8)


def prepare(b, setup):
    b.sim.behaviors['call'].reserve_test_line(('alarm_pendant/call_press', 's03_call_panel/pull_cord'), 's03_call_panel/panel_cancel')
