# Author a portable device surface

A device keeps its [standard meshes](assets.md) in `objects/<id>/mesh.glb`, physical bodies and target names in `object.json`, and render bindings in `visual.json` beside them. Make edits in a development copy. The same local names work in a [room or HOME](portable-objects.md).

## Add a signal to an object

Suppose a humidifier has a body named `panel`, a power LED and a mist plume.

1. Export a static mesh named `panel` in the body's local frame. Add a separate mesh named `plume`. A visibility signal hides an entire mesh. Two materials on one mesh cannot be switched independently this way.
2. Give the LED its own material primitive. Assume its zero-based primitive index in `panel` is 1.
3. Add the following `targets` to the object's existing `object.json`.

```json
{
  "targets": {
    "led": {"kind": "emission", "body": "panel", "object": "indicator"},
    "mist": {"kind": "visible", "body": "panel", "object": "plume"}
  }
}
```

4. Save the following as `selectors.json` outside the object directory. Omit the selector for a target whose `object` matches a separate mesh. The tool takes the material's linear base color by default.

```json
{
  "led": {"mesh": "panel", "primitive": 1, "color": [0.1, 1.0, 0.2], "emit": 0.4}
}
```

5. From the source checkout with its Python environment active, generate a candidate and review it before installing it.

```sh
obj=/path/to/development/assets/objects/humidifier
python -m tools.object_visuals "$obj" --generate --selectors selectors.json > candidate.json
```

The generator prints a complete replacement. Keep existing joint selectors, mesh variants and specialized surfaces when editing complex appliances by hand. For a simple object, install the reviewed candidate and check it.

```sh
cp candidate.json "$obj/visual.json"
python -m tools.object_visuals "$obj"
```

6. Connect the behavior's outputs to `{P}led` and `{P}mist`. The bindings alone add no simulation behavior. For a placement named `spare` in HOME room S03, the emitted keys are `emission:s03/spare_led` and `visible:s03/spare_mist`. The same device placed in S03 alone uses `emission:spare_led` and `visible:spare_mist`.

## Choose the right control

| Output | Geometry and selector | Unconnected placement |
|---|---|---|
| `visible` | Independent mesh. An optional boolean `default` chooses the initial state. | Hidden by default. Set `default` to true for an idle shape, such as dry fabric. |
| `value` | Independent mesh. Specify `value` as `scale_x`, `scale_y` or `scale_z` in the simulation frame. Put the pivot at the origin of the mesh and place it with a 4×4 `local` matrix. | Zero by default. Give filled vessels a numeric `default`. |
| `emission` | Use a dedicated material slot for each independently controlled LED. Supply linear RGB with `color` and an intensity multiplier with `emit`. | Generated indicators start off. |
| `image`, `text` | Use a UV-mapped screen primitive. Text settings such as `size`, `fg` and `bg` go under `text`. | Supply an opening image or text command from the device. |

A lamp can also carry a physical light source in `light_rows` or `kit.light_rows` in `object.json`. Each row specifies a local emission `target`, a `kind` of `point`, `spot` or `area`, position `pos` in body-local metres, `lm` in lumens and `kelvin`. Directional lights use `dir`. The light follows its parent body. An indicator with no light rating changes its surface only.

### Display plates and indicators

For a new screen, use a dedicated material and full 0–1 UVs. A four-corner plate can also use an axis-aligned rectangle in a texture atlas. Give its channel a `text` configuration or an initial display texture. The assembler records the sampled rectangle so replacement text fits the same area. A separate single-material plate with a cropped UV rectangle receives 0.3 mm of visual clearance along its normal in Unreal. Check the facing direction and the gap to the bezel. The collision geometry stays unchanged.

For a bright untextured indicator, check the unpowered lens in daylight and the lit color at night. For unmasked emitters with strength above one, the renderer reduces diffuse reflectance and caps the power multiplier at eight before applying the tint. A room light has its own power setting.

## Check after editing

The sidecar contains a record per part or variant. A channel's `ref` indexes the part's `meshes` array. The first element of each surface row is a local material slot. Changing a primitive order requires updating these slot assignments. Textures and names must remain portable.

```sh
python -m tools.object_visuals /path/to/development/assets/objects
python -m tools.check_visual_assets /path/to/development/assets
```

These checks verify declarations, mesh labels, actor references and material slots. Also exercise both states of each control in a new placement, then inspect the rendered frames. A valid slot number cannot establish that an LED is on the right side of a panel.

With the development dependencies installed, exercise the installed pack's device channels on the CPU. This test gives each device a new room-qualified name, toggles its declared inputs and checks the resulting display materials, actor visibility, liquid heights and light power. It does not launch Unreal.

```sh
python -m pytest -q -m stress tests/test_object_visuals.py
```
