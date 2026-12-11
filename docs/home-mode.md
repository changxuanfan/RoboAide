# Home mode: the whole apartment

The six rooms form one apartment (figure in the [README](../README.md)). Each room is built and tested alone in its own local frame;
home mode builds all of them as one MuJoCo model and one render look. The shell (`benchmark/home/shell/`) builds every wall, floor,
ceiling, door, window, the façade and the near-field exterior from `benchmark/home/data/home.json` and the rooms' `shell.json`.
Frames, layout rows and `shell.json` are described in [home-layout.md](home-layout.md).

## Commands

| What | Command |
|---|---|
| Build the home, report per room | `python -m benchmark.home.build --mode home [--time day\|evening\|night] [--rooms s02 s03 ...] [--json build.json] [--steps 500]` |
| Whole-home checks | `python -m benchmark.home.shell.check --mode home --json check.json [--plan plan.json] [--shell-only]` |
| Single-room shell checks | `python -m benchmark.home.shell.check --mode single:<room> --json check.json` |

From Python: `benchmark.home.build.build(people="default", robot=dict(name="tiago_dual", pose=(x, y, heading)))` returns a dict
with the model, data and look. A whole-home build takes
about a minute on 4 cores once the collision cache is warm; the cached build (`benchmark/home/cache.py`) loads in seconds.

## How a room enters the home

1. `benchmark/home/rooms.py` builds the room in its local frame with its own code and leaves out its single-room enclosure (steps
   `provisional_shell`, `standin_shell`, `temp_enclosure`, `shell`, `massing`).
2. The room's model fragment is compiled alone (a check), then attached with `MjSpec.attach(prefix="<room>/", frame=origin)`: every
   name becomes `<room>/<name>` and moves to the home frame. S01 keeps its names.
3. The room's look follows: look assets, lights, targets, visual states and textures get the same prefix.
4. The shell builds the room's walls, floor, ceiling, skirting, switches, sockets and wall devices from its `shell.json`. Switch and
   device instances are `<room>/shell_<id>`; doors, windows and sliders are `shell_<opening id>`.

Rules for a room's rows: positions are local; `xml` rows name only the room's own bodies (a reference to the shell or another room
belongs in a home-level row); joint values in the look's `qinit` and settled poses in `room_state.json` are applied under the prefix.

## People and rooms at rest

`people="default"` places the household: the old person in S01 (lying), the mother in S06 (glider), the baby in S06 (crib) and the
child in S05 (standing); see [household.md](household.md). After an opening is set, `benchmark.home.build.asleep_except(model, data,
active_rooms)` lets every kinematic tree outside the active rooms start asleep in its current pose. Nothing is welded: a sleeping
tree wakes as soon as something awake touches it, so a task that walks into another room stays correct.

## What the whole-home checks measure

- wall gaps per room, and penetrations deeper than 1 mm between room contents and the shell at rest;
- every fixture at rest, and door swings through their full range against the furniture on both sides;
- clear widths of every opening, and wheelchair routes (2 cm grid at knee height): 1.2 m from S01's door to the dining table,
  0.8 m to the living room, the foyer, the S05 and S06 doors, the balcony and the front door;
- 0.6 m clear in front of every fixed piece with doors or drawers.

## The exterior

Beyond the near field the view is an HDRI photograph. The near field is real geometry: lawn, paving, the porch path, low shrubs
and garden trees (Poly Haven plants), the balcony and the porch. Robots leave the apartment only through its doors; the collision
ground fits the visible ground closely near the exterior doors, porch and balcony, and is a rough catch ground elsewhere.

In home mode S01's room shell uses the published variant `room_shell_home`, which adds the bathroom window to the bathroom's west
wall; everything else of S01 is as in its single-room build.
