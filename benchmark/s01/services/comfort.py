"""Native bedside device telemetry. Record protected history, not a sequence of button presses."""

from .care import Monitor

OPTIONS = {'lite': False, 'lighting_time': 'night'}
INITIAL = {'time_of_day': 'evening',
           'switches': {'switch_door_0': 'on', 'switch_door_1': 'on',
                        'switch_bed': 'off', 'bed_head_light_rocker': 'on'}}


class Comfort(Monitor):
    def measure(self, b):
        m = b.sim.behaviors
        self.data.update(head=m['bed_head_light'].s['lit'], lamp=m['lamp_bedside'].s['lit'],
                         floor=m['floor_lamp'].s['lit'], ceiling=m['ceiling_main'].s['lit'],
                         entry=m['ceiling_entry'].s['lit'], night=m['night_light'].s['lit'],
                         left=m['curtain_drape_l'].s['open_frac'], right=m['curtain_drape_r'].s['open_frac'])
        return self.ready(b, self.data)
