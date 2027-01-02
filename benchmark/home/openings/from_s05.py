"""Apartment services requested by the child."""

import math

from benchmark.s05.openings.placements import BOOKS, clear_table_edge, drawing_tools
from robocare.harness.service import OpeningSpec

from .placement import configure
from .starts import xyz

OPENINGS = {f"H05-{n:02}": OpeningSpec(".from_s05.prepare") for n in range(1, 6)}


def _watering(b, setup):
    # Use the folding stool by the balcony rail. Keep the plant's original
    # soil and saucer bindings as well as the water weight on the pot.
    stage = {
        "s05/seat_saucer_saucer": (3.15, 7.98, 0.451),
        "s05/seat_pothos_pot": (3.15, 7.98, 0.453),
        "s03/garden_sponge_body": (1.31, 8.14, 0.004),
        "s03/garden_sponge_2_body": (1.12, 8.14, 0.004),
    }
    configure(b, setup, dict(stage=stage))
    plant = b.sim.behaviors["s05/pothos"]
    liquid = plant.f["liquid"]
    liquid.remove(plant.name, liquid.volume(plant.name) - 0.6)


def _pencil_in_hand():
    # Rotate the open-palm support point and pencil with the child.
    from benchmark.home.people import PLACES_S05

    x, y, heading = PLACES_S05["study"]
    a = math.radians(heading)
    x += 0.27 * math.cos(a) + 0.24 * math.sin(a)
    y += 0.27 * math.sin(a) - 0.24 * math.cos(a)
    return x, y, 0.821, math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)


def prepare(b, setup):
    service = setup["service"]
    if service == "H05-01":
        return _watering(b, setup)
    if service == "H05-02":
        stage = {
            **clear_table_edge(b, "s05/"),
            "p3_stopwatch_body": (1.32, 1.79, 0.508),
            "bedside_watch_r3_body": (1.14, 1.79, 0.505, 0.70710678, 0, 0, 0.70710678),
            "p3_goggles_body": (1.35, 1.79, 0.592),
        }
    elif service == "H05-03":
        stage = BOOKS
    elif service == "H05-04":
        stage = drawing_tools(b, "s05/")
        stage["study_pencil_blue_body"] = _pencil_in_hand()
    else:
        stage = {"p3_police_car2_body": (0.52, 0.75, 0.71)}
    configure(b, setup, dict(stage={"s05/" + name: xyz("s05", pose) for name, pose in stage.items()}))
