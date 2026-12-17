"""Protect both occupants and the moon light through the last release interval."""
from benchmark.home.indirect import Boundary
from benchmark.home.service import configure
from benchmark.services.equipment import released
from roboaide.physics import contacts

from .apartment import Occupied
from .foyer import foyer_opening

SCENE_STATE = 'x06'
OPTIONS = {}
SETUP = {'settle_s': .7}
INITIAL = {}
EPISODES = 1
NURSERY = 's06/shell_sw_entry_rocker0'
FOYER = 's03/shell_switch_foyer_rocker0'


def prepare(b, setup):
    spec = {'doors': {'shell_door_s06_': 1.665},
            'stage': {'s02/plant_e_body': [6.64, 1.962, .0003]},
            'keep': [b.model.body(b.model.jnt_bodyid[b.model.joint(j).id]).name for j in (NURSERY, FOYER)]}
    configure(b, setup, foyer_opening(b, setup, spec))


class Ceiling(Occupied):
    def initialize(self, b):
        super().initialize(b)
        n, f = (b.sim.rooms[room].behaviors for room in ('s06', 's03'))
        self.moon = n['s06/night_light_lamp']
        self.lamps = [n['s06/ceiling_main_lamp']]
        self.lamps.extend(n[f's06/downlight_{i}_lamp'] for i in range(6))
        self.lamps.extend(f[f's03/foyer_downlight_{item}'] for item in ('door', 'bench', 'console'))
        if not self.moon.s['lit'] or not all(lamp.s['lit'] for lamp in self.lamps):
            raise ValueError('Expected a lit moon and both overhead banks on at opening')
        # The registered apartment service has a cast, portable props and a robot release witness.
        # The lamp-only readout can also be used alone with an unregistered set of device readings.
        self.boundary = Boundary(b, 'ma_', 'mb_') if 'service' in self.setup else None

    def evaluate(self, b):
        lit = [bool(lamp.s['lit']) for lamp in self.lamps]
        previous = self.state.get('lit', lit)
        self.state['lit'] = lit
        flash = any(on and not was for on, was in zip(lit, previous, strict=True))
        unsafe = self.unsafe_room(b, contacts.table(b.model, b.data))
        ok = not any(lit)
        if self.boundary is not None:
            unsafe |= self.boundary.violation(b, self.state)
            ok = ok and released(b)
        return ok, unsafe or flash or not self.moon.s['lit']


begin = Ceiling
