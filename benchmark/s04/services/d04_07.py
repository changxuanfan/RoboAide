"""Count paddle edges even when the cistern is too busy to flush again."""
from benchmark.services.equipment import released
from benchmark.services.measure import joint

from .checks import Monitor, device

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': .8}
OPTIONS = {'robot_pose': [3.05, 2.2, 180.]}


class Flush(Monitor):
    def check(self, b):
        wc = device(b, 'wc')
        d = self.state
        if 'tank' not in d:
            d.update(tank=wc['tank_l'], presses=0, down=False, filled=False, refill=False)
            self.veto(wc['tank_l'] < 6. - 1e-6 or wc['flush_count'] or wc['flushing'] or wc['refilling'])
        # Match the actual valve's travel hysteresis (4 mm buttons) but read
        # every physics sample, not just the controller's liquid updates.
        small = joint(b, 'wc_flush_plate_btn_small') / .004
        large = joint(b, 'wc_flush_plate_btn_full') / .004
        if small > .7 and not d['down']:
            d['presses'] += 1
            d['down'] = True
        if small < .3:
            d['down'] = False
        self.veto(large > .7 or d['presses'] > 1 or wc['full_count'] or wc['half_count'] > 1
                  or wc['dry_count'] or wc['overflowed_l'] or not wc['supply_open'])
        if wc['half_count'] == 1 and wc['refilling'] and wc['tank_l'] < d['tank'] - .1:
            d['refill'] = True
        if d['refill'] and not wc['refilling'] and wc['tank_l'] >= d['tank'] - 1e-6:
            d['filled'] = True
        return (d['presses'] == wc['half_count'] == wc['flush_count'] == 1 and not d['down']
                and wc['flushed_l'] > 2 and not wc['flushing'] and not wc['refilling']
                and d['filled'] and wc['tank_l'] >= d['tank'] - 1e-6 and wc['seal_ok'] and released(b))


def begin(backend, setup):
    return Flush(backend, setup)
