# Author and verify body-local GLBs

The [asset pack](assets.md) stores an object's appearance in `objects/<id>/mesh.glb`. Work in a staging directory. Keep the installed pack and its manifest intact. Run these commands from the checkout after [setup](install.md).

## Export a mesh

- Set units to metres and use glTF's Y-up coordinates in the physics body's local frame. Bake transforms into vertex positions. Transform normals by the inverse transpose and renormalize them. Reverse triangle winding for a reflection.
- Export one flat scene with a separate identity node for each uniquely named mesh. The assembler extracts meshes by name. The importer rejects non-identity node transforms, hierarchy, animation, skins and mesh extensions.
- Use indexed triangles, uint32 indices and tightly packed float32 `POSITION`, `NORMAL` and `TEXCOORD_0`. Use one non-overlapping, four-byte-aligned buffer view per array. Reuse the same accessor for repeated attributes. Update the position minimum and maximum after editing vertices.
- Name each metallic-roughness material. Embed JPEG or PNG textures with default sampling on the first UV set. Keep primitive order stable when editing existing materials. Device bindings refer to the slots in that order.
- Use the body name for a simple mesh. Keep separately animated parts in separate meshes with their own bindings in `visual.json`. Check the [placement guide](portable-objects.md) when moving an object between rooms.

## Surface texture inputs

Use glTF 2.0 material slots. Base color and emissive textures use sRGB. Supply tangent-space normal maps with positive Y in the green channel and the normal strength in `normalTexture.scale`. Store occlusion in red, roughness in green and metallic in blue using linear values. One packed PNG can supply both `occlusionTexture` and `pbrMetallicRoughness.metallicRoughnessTexture`. Both slots must reference the texture explicitly. The roughness and metallic factors multiply the sampled channels. Keep non-overlapping UVs where the material needs unique detail. The editor builds tangents from the mesh and UVs.

Assembly tracks image contents and material factors when extracting meshes, sharing identical objects and compiling native assets. A colour texture, a normal and a linear mask each get a separate import even if their image bytes match. Missing textures, additional UV sets and texture transforms are rejected.

In data87 through data90, some objects and architectural surfaces contain a resized base colour from the shared material library. The build uses the exact image hashes in `roboaide/render/detail_maps.json` to recover the corresponding roughness and normal from the kit. This applies only to opaque surfaces with roughness 0.5 and no explicit detail maps or emission. Kit surfaces use 512 × 512 linear maps and the authored normal strength. A zero strength skips the normal. The installed GLBs remain unchanged. New objects can carry their own maps directly. Changing the base image bytes removes the automatic pairing, so embed the matching maps when replacing a texture.

## Bundled resident and sky assets

The visual compiler identifies the original panorama and resident textures by their encoded content. It replaces the small previews only when the corresponding original files are present. The opaque panorama meshes share a canonical triangle order so that matching geometry and textures can reuse the same native asset. Winding, texture seams and positions stay intact. The rule does not reorder blended faces.

The older resident's sweater, ribbing and trousers use their paired roughness maps. The compiler adds finer hair strips between nearby guides for the exact original haircut. A replacement haircut can use a different topology without inheriting these assumptions. Hair geometry belongs to the head attachment and never changes the physics model.

## Check an edit

```bash
.venv/bin/python tools/check_visual_assets.py assets/objects/crib_mobile/mesh.glb
.venv/bin/python tools/check_visual_assets.py assets
.venv/bin/python tools/check_visual_assets.py --release assets
.venv/bin/python -m pytest -q tests/test_gltf.py tests/test_lumen_library.py
```

The first command checks a single GLB. Give the second command a complete staged pack to check body names, device channels, material slots, copies and layout references too. The release check also requires the authoring index, valid light and channel references, and matching hashes for every published layout owner's `visual.json`. Leave off `--release` while editing a sidecar. These checks run without Unreal. The last command uses the project's development dependencies to test import, assembly, subsetting and repair with synthetic parts.

## Repair a legacy export

```bash
work=$(mktemp -d)
.venv/bin/python tools/repair_glb.py assets/objects/crib_mobile/mesh.glb "$work/mesh.glb"
.venv/bin/python tools/check_visual_assets.py "$work/mesh.glb"
```

The destination must be new and outside the source. A directory input produces a tree containing only GLBs, preserving their relative paths. The tool copies valid files byte-for-byte and verifies each repaired file before moving the staged result into place. Allow about 2.5 GiB per full tree. This example checks that a second pass makes no changes.

```bash
.venv/bin/python tools/repair_glb.py assets "$work/first"
.venv/bin/python tools/repair_glb.py "$work/first" "$work/second"
diff -qr "$work/first" "$work/second"
```

The repair merges identical accessors on shared vertex views. For normals outside the unit-length tolerance of 0.00001, it rescales nonzero vectors and reconstructs zeros from area-weighted incident faces within the same primitive. If opposite faces cancel, the first nondegenerate face supplies the direction. Isolated vertices and those with only degenerate faces receive +Y. Different surfaces can split a shared normal array if their corrected directions differ. The tool preserves positions, topology, UVs, textures, slot order and valid normals. Re-export unsupported node transforms or interleaved data in the profile above.

### Equirectangular backdrops

A repeating panorama needs a split at its longitude seam. Otherwise, adjacent vertices near U=0.99 and U=0.01 interpolate across almost the whole image. On the validated panorama file alone, run the following optional step.

```bash
.venv/bin/python tools/repair_glb.py --panorama "$work/first/visual/environment/d4.glb" "$work/backdrop.glb"
```

The tool shifts seam corners by one texture period and assigns each pole its adjacent longitudes' midpoint. It duplicates vertices as needed to keep UVs local to each triangle. For a spherical sky with a flat projected floor, it also restores the lower hemisphere and radial normals. It infers the radius from the upper hemisphere and checks that each vertex direction agrees with the texture latitude before moving any vertices. This prevents ground textures from stretching as the camera moves away from the capture point. Only use this flag on a complete equirectangular panorama with horizontal repeat sampling. Ordinary GLB repair leaves positions and UVs untouched.

### Legacy walls, floors and doors

For the original building exports, run this optional migration against the validated GLB tree. The destination contains only changed files at their original relative paths. Reprocessing the corrected pack should produce an empty tree.

```bash
.venv/bin/python tools/repair_architecture.py "$work/first" "$work/buildings"
```

The tool considers the room shells, door leaves, door frames and architectural panels. It splits shared corners on axis-aligned faces when a broad planar triangle has a smoothed normal. Triangle winding, positions, textures, slot order and physics inputs are preserved. The tool keeps bevels and curved surfaces smooth.

The wall art in S01 uses the [measured panel crops](../benchmark/s01/decor.py). For tiled surfaces, the tool looks for collapsed UV triangles or stretching above 5× on large faces. It infers repeats per metre from a strict majority of aligned edge measurements, or from at least three agreeing measurements on other parts sharing the texture. Ambiguous scales are left alone. Review the staged overlay in Unreal before publication. An intentional stylized mapping could also exceed these thresholds.

## Independent release check

For release verification, use Node.js 24 and the Khronos glTF Validator. The following Linux commands pin the validator and verify its archive before extracting it into an isolated directory. Normal benchmark runs do not use Node.js.

```bash
(
    set -eu
    work=$(mktemp -d)
    trap 'rm -rf -- "$work"' EXIT
    curl -fsSL https://registry.npmjs.org/gltf-validator/-/gltf-validator-2.0.0-dev.3.10.tgz -o "$work/validator.tgz"
    echo "4e03dbdc3bc0d1342afd5d2d7ae341a7e3474502ccb872b02dbbaddaee0fdec6  $work/validator.tgz" | sha256sum -c -
    mkdir -p "$work/node_modules/gltf-validator"
    tar -xzf "$work/validator.tgz" --strip-components=1 -C "$work/node_modules/gltf-validator"
    NODE_PATH="$work/node_modules" node tools/check_gltf.cjs assets
)
```

Replace `assets` with the staged directory or an individual GLB as needed. The check fails on errors, warnings, truncated results or an empty tree. It reports informational findings and hints separately. A conforming GLB still needs the project's body and slot checks above.
