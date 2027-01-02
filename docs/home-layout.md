# Room layouts

The [home layout](../benchmark/home/data/home.json) places rooms and openings in metres. Positive X points east and positive Y toward the balcony. Room coordinates are parallel to the home frame, with the care room defining that frame. Add the specified room origin once to position local objects in the apartment.

## The shell generator

[Shell assembly](../benchmark/home/shell/home.py) supplies the common exterior, walls and floor boundaries. Do not leave a single-room stand-in enclosure inside the combined model. A visual opening alone does not establish clearance: account for both the frame and any movable objects near the threshold.

## Openings

The door and window records describe the shell, not a robot route. Inspect room-specific `data/layout.json` files for furnishings. See [home mode](home-mode.md) for assembly and [the workshop](../tools/validation/docs/assembly.md) for diagnostics.
