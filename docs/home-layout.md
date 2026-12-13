# Whole-home layout: room tables (layout v2), the home table, and the shell

The home is six rooms in one physical world. Three files describe it:

| File | Who edits it | What it holds |
|---|---|---|
| `benchmark/home/data/home.json` | shared by every room | room bounds and transforms, ceiling heights, doors, windows, wall thickness, exterior |
| `benchmark/<room>/data/layout.json` | that room only | everything inside the room, in the room's local frame (layout v2 rows below) |
| `benchmark/<room>/data/shell.json` | that room only | what the room needs from the shell: wall finishes, switches, sockets, niches, reserved zones |

s01 care_room is not changed. Its `layout.json` is already layout v2 (a strict subset), its local frame is the home frame,
and in home mode the shell only replaces the outer faces of its walls.

## Frames

- Units are metres and degrees; +x east, +y toward the balcony, +z up. The home frame is the s01 care_room frame.
- A room's local frame has its origin at the room's interior south-west floor corner (`rooms.<id>.origin` in `home.json`), axes
  parallel to the home frame. A room never rotates. s01 care_room: local = home.
- A room is built and tested alone in its local frame (single-room mode: the shell builds this room's walls, doors and windows
  only). In home mode every room's rows are shifted by its origin and prefixed with `<room>/` (s01 care_room keeps its names).

## Layout v2 rows

`layout.json` is `{"rows": [...]}`; rows enter the model in order. Each row has exactly one of these kind keys:

| Kind | Required | Optional | Meaning |
|---|---|---|---|
| `object` | `object` (published asset name) | `name`, `xy`, `z`, `yaw`, or `pose` [x y z qw qx qy qz]; `mass`, `fixed`, `raw`, `collide`, `scale`, `zone`, `when` | place one published object (`assets/objects/<object>/`). `fixed: true` welds it to the world, only for architecture and furniture that is fixed in a real home (built-in cabinets, wall shelves, appliances that are installed). Decorations and loose things are never fixed for speed. `raw` places the asset's bodies as published (no wrapper body). |
| `xml` | `xml` (MJCF text) | `into` (`world` or a body name), `when` | model text: welds, exclusions, tendons, couplings |
| `step` | `step` (name of a function in the room's `STEPS`) | arguments, `when` | something built by code (soft goods, cords, mechanisms) |
| `camera` | `camera`, `pos`, `target` | `fovy`, `when`, `purpose` (`review` / `storage` / `robot_check`) | a named camera; review cameras are the ones the census visibility check and the review page use |
| `light` | `light`, `kind` (`area` / `spot` / `point` / `sun`), `pos` | `size`, `dir`, `power_w`, `kelvin`, `fixture` (object name it belongs to), `switch` (switch device name), `presets` (`day` / `evening` / `night` → on/off or a factor), `when` | a light the renderer uses; every light has a fixture and a switch |

Common optional keys:

- `when`: `{option: [allowed values, ...]}`, as in s01 care_room. The row belongs to an opening only if, for every key it names, the
  opening's value is in the list. A room declares its options and their values in `OPTIONS` in `room.py` (as s01 care_room does).
- `zone`: the room's named zone the row belongs to (`island`, `bath_wet`, `crib_corner`...). Zones drive per-opening active
  sets, census reports and review cameras.

Rules:

- One asset per kind of thing, instanced as many times as needed (same `object`, different `name`). The census counts all
  instances of one asset once.
- Names are unique within a room; in home mode they get the `<room>/` prefix, so rooms never collide.
- A row that is needed only in some openings carries `when`; it is never duplicated.
- Every pose is a settled pose: after building, the room settles with the s01 care_room method and the poses are written back.

## shell.json (what a room asks of the shell)

```json
{"walls": {"north": {"finish": "paint_sage", "wainscot": null}, "south": {...}, "east": {...}, "west": {...}},
 "floor": "oak_herringbone", "ceiling": {"finish": "paint_white", "cove": false},
 "switches": [{"id": "sw_main", "wall": "north", "at": 0.35, "z": 1.05, "gangs": 2, "controls": ["ceiling_light", "wall_lamp"]}],
 "sockets": [{"id": "so_desk", "wall": "east", "at": 1.2, "z": 0.3, "kind": "double"}],
 "niches": [], "reserved": [{"zone": "wardrobe", "box": [[0, 0, 0], [0.6, 2.4, 2.4]], "reason": "built-in wardrobe"}]}
```

Openings: an opening's `span` in `home.json` is the **rough opening**, the hole in the wall. A door or window fixture's frame
(jambs) fits inside it; its casings (architraves) overlap the wall faces beyond it and are not cut into the wall. The clear width
(between the jamb stops, leaf at 90°) must meet the opening's `clear_m`. Every door and window fixture states in its
`object.json`: `rough_opening_m` [width, height], `clear_width_m`, `casing_overlap_m` and its swing side. The shell cuts exactly
`span` and draws its own casing only where no fixture brings one.

A wall may carry `panels`, partial finishes over part of its face (a tiled wet zone, a splashback band): each panel gives its
finish and its extent along the wall (`at`, `width`) and in height (`z0`, `z1`), in the room's local frame.

`at` is measured along the wall in the room's local frame (x for north/south walls, y for east/west walls). Switches and
sockets are shell objects with physical travel and behaviour-driven state (s01 care_room's `wall_socket` / switch assets are the pattern).

## The shell generator (`benchmark/home/shell/`)

Input: `home.json` and every room's `shell.json`. Output: rows in layout v2 form (`object`, `xml`, `light`), so the shell goes
through the same build as everything else. It also returns a look fragment for the renderer: the texture and material
bindings of the surfaces it builds, and the sky portals of its windows and glazed doors (one set per room in single-room mode,
all of them in home mode). Mode `single:<room>` builds that room's enclosure; mode `home` builds everything once.

It builds:

1. **Walls** with real thickness (interior 0.2 m, exterior 0.3 m growing outward), cut for every opening and window; skirting
   80 mm; door casings and window reveals; wall finishes per face from the rooms' `shell.json` (a partition between two rooms has
   one finish per side).
2. **Floors** per room (material from `shell.json`), flush thresholds (brass or steel strip, no step) at every door.
3. **Ceilings** at each room's height; a drop or bulkhead where heights change (2.7 public / 2.6 bedrooms / 2.4 bath).
4. **Doors**: one door family for the whole home (timber leaf, slim casing matching s01 care_room). Hinged doors have a latch, a handle
   with travel, a closer or damper where real; sliders have rails, end stops and soft-close. Every door is a published
   articulated object with fitted collision and joint limits, never a slab without a mechanism. s01 care_room's door and slider are reused
   as they are.
5. **Windows**: frames, sashes that slide or tilt with locks, sills; `win_s04_w` has obscured glass.
6. **Switches and sockets** as declared by the rooms, wired to the behaviour layer (`roboaide/behaviors/devices.py`).
7. **Exterior**: one panorama for every window, near building masses and planting, the balcony slab and railing (s03 living_foyer).

Collision: walls, floors and ceilings are boxes (exact); casings and skirting have their own fitted geometry. Walls are static
world geometry (architecture, not decoration).

Acceptance (single-room and home mode): no gaps at wall joints seen from any review camera; every door opens through its full
range without touching furniture; every opening keeps its clear width; the s01 care_room fingerprint is unchanged in single-room mode;
a wheelchair (s01 care_room's) passes `door_s01` and reaches the dining turning circle in home mode.
