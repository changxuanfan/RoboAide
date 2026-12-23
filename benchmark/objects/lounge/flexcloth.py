"""Wet garment geometry, material and per-vertex damping for the balcony."""
from roboaide import paths
from roboaide.physics import soft_surface

NAME = "wet_garment"
SPEC_FILE = paths.room_data("s01", "soft.json")
WET_MASS_KG = 0.34                    # a jersey T-shirt 0.17 kg dry (soft.json items) holds about its own weight in water after spinning
WET_AIR_DAMPING = 6 * 0.00153  # N·s/m per vertex: 6x soft.json air_damping_Ns_m for the wet, heavier cloth (2x never slept; 6x sleeps by 5 s)
GRID_M = 0.07                         # 88 vertices: drapes over the pole on both sides (0.05 slid off one side), ~no extra ms/step
POS = (2.845, 4.605, 0.001)           # flat on the balcony floor (top z = 0), the vertex radius (1 mm) above it: x 2.495-3.195, y 4.36-4.85
EULER = (0, 0, 0)                     # the 0.7 m side along x, parallel to the poles


def spec():
    s = soft_surface.load(SPEC_FILE, "garment_jersey")
    s = dict(s, name=NAME, mass_kg=WET_MASS_KG, air_damping_Ns_m=WET_AIR_DAMPING)
    if GRID_M:
        s["grid_m"] = GRID_M
    return s


def xml():
    return soft_surface.flex_xml(spec(), pos=POS, euler=EULER, name=NAME)


def after_compile(model):
    """Per-vertex air damping on the vertex bodies' slide dofs (the flex has dof=full: each vertex body has three slides)."""
    n = 0
    for j in range(model.njnt):
        if model.body(model.jnt_bodyid[j]).name.startswith(NAME + "_"):
            model.dof_damping[model.jnt_dofadr[j]] = WET_AIR_DAMPING
            n += 1
    return n
