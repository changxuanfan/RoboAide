def prepare(b, setup):
    b.sim.behaviors['call'].reserve_test_line(('panel', 'pull'), 'panel')
