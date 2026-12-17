"""Shared measures for turning a rolling breakfast table into a work surface."""
from .care import joint, resting

OPTIONS = {'lite': False, 'overbed_table_setup': 'breakfast_on_cabinet'}
SETUP = {'settle_s': .45}
TABLE = 'overbed_table_top'


def brakes(b):
    return all(b.sim.behaviors[f'overbed_table_brake{i}'].s['locked'] for i in range(2))


def top_drawer(b):
    return joint(b, 'bedside_table_joint_topDrawer_01_joint_00') > .13


def on_table(b, name):
    return resting(b, name, TABLE)
