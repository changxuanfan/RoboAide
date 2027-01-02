"""Visible water surface of the S04 opaque, tapered bath dipper."""

from math import cos, pi, sin

import numpy as np

# Height and inner radius (m) from the 96-sided published dipper well, including
# the basal fillet. These are the same sections used to calibrate its 1 L mark.
DIPPER_WELL = ((0.008, 0.001), (0.009, 0.044), (0.021, 0.048), (0.106, 0.0548), (0.127, 0.056), (0.132, 0.059))
SECTION_FACTOR = 48 * sin(2 * pi / 96)


def dipper_surface(volume_l):
    """Return axial surface height and a radius inside the well at that height."""
    remaining = volume_l * 0.001
    level = DIPPER_WELL[-1][0]
    for (z, r), (top, rim) in zip(DIPPER_WELL, DIPPER_WELL[1:]):
        h = top - z
        amount = SECTION_FACTOR * h * (r * r + r * rim + rim * rim) / 3
        if remaining <= amount:
            # Volume of a frustum is the difference of two similar cones.
            slope = (rim - r) / h
            radius = (r**3 + 3 * slope * max(remaining, 0.0) / SECTION_FACTOR) ** (1 / 3)
            level = min(top, max(z, z + (radius - r) / slope))
            break
        remaining -= amount
    # The renderer draws a closed 1 mm disc, rather than filling the opaque
    # vessel with a cylinder that can pierce the narrow lower wall.
    bottom = max(DIPPER_WELL[0][0], level - 0.001)
    heights, radii = zip(*DIPPER_WELL)
    inset_radius = np.interp(bottom, heights, radii) * cos(pi / 96) * 0.999
    return level, float(inset_radius)


def fit_dipper_water(state, backend):
    """Keep the drawn disc on the measured field level. The liquid solver owns volume and tilt."""
    shapes = state.get("liquid:shapes", ())
    for i, shape in enumerate(shapes):
        if shape.get("shape") != "body" or shape.get("name") != "bath_dipper":
            continue
        body = backend.model.body("bath_dipper_body").id
        axis = backend.data.xmat[body].reshape(3, 3)[:, 2]
        level, radius = dipper_surface(backend.sim.fields["liquid"].volume("bath_dipper"))
        # Account for the generic renderer's 3% side inset, 1.5 mm height
        # inset, and 0.5 mm downward centre offset. Only the free surface shows.
        centre = backend.data.xpos[body] + axis * max(level, DIPPER_WELL[0][0] + 0.001)
        shapes[i] = dict(shape, center=centre.tolist(), axis=axis.tolist(), radius=radius / 0.97, height=0.0025)
    return state
