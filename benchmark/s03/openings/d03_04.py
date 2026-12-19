

def prepare(b, setup):
    b.sim.behaviors['call'].reserve_test_line(('alarm_pendant/call_press', 's03_call_panel/pull_cord'), 's03_call_panel/panel_cancel')
