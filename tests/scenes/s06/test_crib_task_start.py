"""clear-sleeping-crib starts with the drop side lowered (the task's device state), not with the base room's settled raised side.

The settled room poses (data/room_state.json, settled in the base opening with the side up and latched) used to be written after the
task's device states, so the side started raised and both catches engaged: the 'secured' milestone was done at t=0. The task's device
states are now written again over the settled poses (adapter.build_room). Checks: unsecured at the start and after 0.5 s; raised and
latched (crib.set_state) it reads secured; lowered again it reads unsecured.
    python tests/scenes/s06/test_crib_task_start.py"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from benchmark.s06 import adapter, bindings, setups
from benchmark.s06.devices import crib
from roboaide.behaviors import World
from roboaide.physics.step import step_capped
from tests.unit.behaviors.rig import Check


def main():
    C = Check("S06 clear-sleeping-crib start state")
    s = setups.SETUPS["clear-sleeping-crib"]
    model, data, scene = adapter.build_room(people=False, extra_rows=s["rows"], states=s["states"], **s["opening"])
    specs, frames = bindings.make(model, data, scene)
    w = World(model, data, specs, frames=frames)

    def steps(sec):
        for _ in range(int(round(sec / model.opt.timestep))):
            step_capped(model, data)
            w.step()

    def st():
        return dict(w.behaviors["crib"].s)
    steps(0.05)
    a = st()
    C.ok("the side starts lowered and unsecured", not a["rail_up"] and not a["secured"], f"rail {a['rail_height_m']:.3f} m, secured {a['secured']}")
    steps(0.5)
    a = st()
    C.ok("it stays lowered (0.5 s)", not a["rail_up"] and not a["secured"], f"rail {a['rail_height_m']:.3f} m")
    crib.set_state(model, data, "crib", rail_up=True, base_idx=2)
    steps(0.5)
    a = st()
    C.ok("raised and latched it reads secured", a["rail_up"] and a["catch_head"] and a["catch_foot"] and a["secured"],
         f"rail {a['rail_height_m']:.3f} m, catches {a['catch_head']}/{a['catch_foot']}")
    crib.set_state(model, data, "crib", rail_up=False, base_idx=2)
    steps(0.5)
    a = st()
    C.ok("lowered again it reads unsecured", not a["secured"], f"rail {a['rail_height_m']:.3f} m")
    C.done()


if __name__ == "__main__":
    main()
