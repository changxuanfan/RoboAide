# Place an object in a room or the apartment

Use [the scene builder](../benchmark/scene.py) in a simulator installation with the matching asset pack. The same object list is accepted as `scene_options["objects"]` in the harness. Keep custom placements separate from the published benchmark openings when comparing agents.

```python
from benchmark.scene import build

# Inspect the cooler in isolation from the furniture, then choose a clear
# location in the target room before a run. Coordinates are in metres.
cooler = dict(object="fridge_freezer_integrated", name="second_fridge",
              fixed=True, xy=[0, 20], z=0, yaw=90)
backend = build("s03", objects=[cooler])
backend.data.joint("second_fridge_door_l").qpos[0] = 0.25
backend.step()
assert backend.sim.behaviors["second_fridge"].s["light"]
```

For HOME, use the same room coordinates and specify the room on each placement.

```python
from benchmark.scene import build

display = dict(object="tv_wall_55", name="screen", fixed=True, xy=[0, 20])
remote = dict(object="remote_tv", name="handset", pair="screen", xy=[1, 20])
home = build("home", objects=[dict(row, room="s03") for row in (display, remote)])
assert home.sim.rooms["s03"].behaviors["s03/handset"].p["channel"] == "screen"
```

Select `engine="official"` in a fresh process for standard MuJoCo. RM is the default. The builder defaults to the diagnostic stand-in. A task run supplies the actual robot and opening. A placement specifies the initial transform, with no automatic collision-free pose search, wall mounting, plumbing or electrical wiring.

## What belongs to the object

| Source | Responsibility |
|---|---|
| `assets/objects/<asset>/object.json` | Bodies, joints, constraints, local frames, binding templates and visual targets |
| `collision.npz`, `mesh.glb` and optional `visual.json` | Collision data and visible meshes |
| [Component defaults](../benchmark/objects/data/components.json) | Fallback mechanisms, display targets and diagnostic camera surfaces for the pinned pack |
| [Components](../benchmark/objects/components.py) | Multi-part assemblies, device registration and connections to other instances |
| [Device library](../roboaide/behaviors/devices/) | Shared physical and electronic behavior implementations |

A new instance gets its own mutable ports, controls and display names. Mesh definitions are shared. The front of a display follows the same body as its collision geometry. The world looks up only the selected asset's defaults during assembly. There is no additional per-step asset search. The pack remains pinned and read-only.

The object name is the asset directory. Give each copy a unique `name` within the room. Omitted names default to the asset name. The normal placement uses the horizontal centre and bottom of the asset bounds. Use `raw=True` for its origin or `pose=[x,y,z,qw,qx,qy,qz]` for the first root. Movable is the default for added objects. Setting `fixed=True` anchors the base. A detachable screw cap retains its free body.

## Authoring a reusable object

For a new pack, put the optional `portable` object in the source `object.json`. Use the corresponding entry in [component defaults](../benchmark/objects/data/components.json) as a template. Keep local `bindings`, `frames`, visual `targets`, `screens` and diagnostic `displays` with the object. Local body names acquire the placement prefix at assembly. Existing top-level bindings take priority. Room placements supply connections to other instances.

A `portable` block replaces the whole fallback entry. Use `"portable": {}` to opt out of these defaults. Give each output a unique channel. Test two copies with different names and pairings before publishing the asset. Leave the downloaded pack unchanged.

## External connections

Keep references local to the destination room. HOME qualifies the physical and display names when the room is attached. S01 remains the unprefixed base for existing recordings. Other rooms use `s02/` through `s06/`. Each room has its own signal field.

| Placement field | Meaning |
|---|---|
| `pair` | Receiver instance for a TV or AC remote |
| `items` | Bodies that can enter an oven, microwave or dishwasher |
| `metal`, `heat_cap` | Microwave metal bodies and heat capacities keyed by body |
| `pot`, `cartridges` | Rice cooker pot instance or filter jug cartridge instances |
| `switch`, `bell`, `latch` | Fan switch observable, intercom press counter or door latch joint |
| `closed`, `cushion` | Container lid observable or wheelchair cushion body |
| `mount`, `options` | Mobile attachment body and local mount settings, or nursery device binding options |
| `source`, `attached` | Cannula supply instance and initial weld state |
| `bindings`, `frames` | Additional typed ports and local frames for an explicit assembly |

The template tokens `{N}` and `{P}` denote the instance name and the name followed by an underscore. Give a portable TV or AC remote a `pair` to connect it. Without a pair, its buttons still move and it cannot control any receiver. A missing support or partner may leave a mechanism disconnected. A room's authored setup can also add personal poses, sheet placement, soft supports, wall lights and shared circuits. Moving a single asset does not reproduce the whole setup.

A placement may supply `frames` without any extra bindings. A frame such as `marker=dict(body="body", pos=[0, 0, .1])` on an apple named `snack` becomes `snack_marker` in the device world. For a new behavior, declare the parameters that contain local body or behavior names in its `name_params` tuple. For example, a pump that names its water source uses `name_params = ("source",)`. HOME qualifies those references while leaving modes, labels, local zones and signal channels unchanged.

## Try a custom task

Keep local tasks outside `benchmark/`. For example, create `local_tasks/snack/public.yaml` and `local_tasks/snack/private.yaml` using the [custom task test](../tests/test_scene_names.py) as a template. Give the task its own lowercase ID and omit `initial_state.service`. The service IDs and the offline recorder's ID selection belong to the published catalog. The Python runner accepts a local task directory.

For a kitchen example, choose scene `s02`, posture `empty` and these scene options in the private file's `meta` section. Choose a clear position on the floor for the apple.

```yaml
scene_options:
  robot: standin
  images: mujoco
  objects:
    - {object: apple, name: snack, xy: [1.2, 1.6], z: 0.002}
```

```python
from roboaide import acceleration

acceleration.configure()
from roboaide.harness import runner
from roboaide.harness.task import Task

task = Task("local_tasks/snack")
world, draw = runner.build_backend(task, runner.realize(task, 0), runner.scene_options(task))
assert world.frame("snack/top") is not None
```

Use the same instance names in `initial_state.objects` and `randomization.placements`. A new movable object provides `center`, `grasp` and `top` anchors based on its bounding box. Use the complete name for HOME task references, such as `s02/snack/top`. The `room` field is required in HOME and must match the selected room when supplied in a single-room build. Kitchen tableware specific to the `breakfast` opening is available only in that opening.

All seven adapters accept `time` for the lighting preset (`day`, `evening` or `night`). The existing `lighting_time` spelling also works. Set `initial_state.time_of_day` for the simulated clock. The runner chooses the corresponding lighting preset unless the task or caller explicitly requests one.

## Directory contract

Each of `benchmark/s01` through `benchmark/s06` and `benchmark/home` owns `room.py`, `assembly.py`, `bindings.py`, `adapter.py`, `data/`, `openings/` and `tasks/`. The public adapter entry is `build(scene_state=..., persona=..., options=...)`. The six room builders each supply `assembly.compose` and `bindings.bind`. HOME uses them to assemble one model and then connects shared doors, windows and circuits. Room-specific decorations, occupants and opening helpers stay in their respective modules. Cross-room opening hooks are registered by origin room. The task IDs and YAML keys have not changed.

The old private Python paths `benchmark.sNN.services`, `benchmark.home.build`, and `benchmark.home.behaviors` moved to `benchmark.sNN.openings`, `benchmark.home.room`, and `benchmark.home.bindings`. Use the same source revision and engine as the recording when resuming an existing run.

## Verification

```sh
python -m tools.check_objects
python -m tools.check_objects --engine official
python -m tools.check_objects --scene s04
python -m tools.check_objects --scene home
python -m tools.check_objects --scene s02 --catalogue
```

The isolated check compiles each asset twice, once fixed and once movable, validates visual body references and advances 12 physical steps. For parallel runs, split the file list with `--shards N --shard I` for each zero-based index. The scene check adds a set of instruments and mechanisms away from the existing fixtures, moves the refrigerator door, checks paired receivers and verifies display mounts. These tests do not evaluate task success.

The optional `--catalogue` stress test adds one fixed placement of every asset on a grid away from the original fixtures. HOME distributes this grid across the six local coordinate systems. It checks body names, visible parts, binding conflicts and finite motion. This grid is for testing and is not a household layout.
