"""A loose instrument must leave the original diaper stack before the top layer moves."""
import numpy as np

from benchmark.home.custody import Custody
from benchmark.home.indirect import Boundary
from benchmark.services.equipment import released
from benchmark.services.measure import load, mask
from roboaide.physics import contacts

from .apartment import Transfer
from .apartment_x import TOP, Mother
from .apartment_x_reach import Landing
from .pad import PadTransfer

TOOL = 's06/ear_thermometer_body'
BRUSH = 's06/hairbrush_baby_body'
CALENDAR = 's03/console_calendar_body'


def departure(state, clear, displaced):
    bad = displaced and not state.get('lifted', False)
    state['lifted'] = bool(state.get('lifted') or clear)
    return bad


class Stack:
    def initialize(self, b):
        super().initialize(b)
        m, d = b.model, b.data
        self.stack = mask(m, TOP)
        self.tool = mask(m, TOOL, subtree=True)
        self.tool_weight = m.body_mass[self.tool].sum() * -m.opt.gravity[2]
        if load(b, self.tool, self.stack) < .8 * self.tool_weight:
            raise ValueError('Missing instrument on top of stack')
        self.origins = {name: d.body(name).xipos.copy() for name in self.setup['deliver']}
        self.addresses = {target: d.body(target).xpos.copy() for target in self.setup['deliver'].values()}
        self.initial_hand = d.body('ma_wrist.R').xpos.copy()
        if self.setup.get('infant'):
            if set(b.home['people']) != {'mother', 'baby'}:
                raise ValueError('Expected occupied cot')
            self.both = Boundary(b, 'ma_', 'mb_')
            self.landing = Landing(b, self.both, self.setup['deliver'])
            self.custody = Custody(b, self.setup['deliver'])

    def evaluate(self, b):
        ok, bad = super().evaluate(b)
        if self.setup.get('infant'):
            bad |= self.both.violation(b, self.state) or self.landing.overhead(b)
            bad |= self.custody.violation(b, self.state)
        tab = contacts.table(b.model, b.data)
        independent = not any(tab.active[j] and tab.dist[j] <= 0 for j in tab.rows_between(self.stack, self.tool))
        position = lambda k: b.data.body(k).xipos
        lift = np.linalg.norm(position(TOOL) - self.origins[TOOL]) > .01
        shifted = np.linalg.norm(position(TOP) - self.origins[TOP]) > .005
        bad |= departure(self.state, independent and lift, shifted)
        bad |= any(np.linalg.norm(b.data.body(k).xpos - p) > .04 for k, p in self.addresses.items())
        for near in self.setup.get('near', ()):
            ok = ok and self.landing.accessible(b, near)
        if BRUSH in self.origins or CALENDAR in self.origins:
            original, replacement = (BRUSH, TOP) if BRUSH in self.origins else (CALENDAR, TOOL)
            vacant = np.linalg.norm(position(original)[:2] - self.origins[original][:2]) > .06
            close = np.linalg.norm(position(replacement)[:2] - self.origins[original][:2]) <= .065
            if self.state['met'][replacement] and close:
                bad |= not self.state.get('vacant', False)
            self.state['vacant'] = bool(vacant)
            ok &= close and vacant
        return bool(ok and released(b)), bool(bad)


class Console(Stack, Mother):
    """Mother is the sole occupant of this opening."""


class Brush(Stack, Transfer):
    """Preserve the original bench end and both people."""


class Calendar(Stack, PadTransfer):
    """Preserve the original calendar spot and both people."""
