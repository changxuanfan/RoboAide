# From a room to a home

A room was repainted. The room render changed, but the whole-house render kept the old wall and floor. Counting placed objects did not catch it: the house builder had reused a separate shell. Another build lost the wall behind a mounted fixture. The fixture still appeared in the inventory.

## Check the individual object

1. Pick one reference frame and one moving part. Record units, handedness, parent transform, local pivot and joint axis. Transform a recognizable point through both the display and collision paths. Check it at rest, halfway through the stroke and at the stop. A correct bounding box at rest can hide a reversed pivot.
2. Match each visible body to its collection in the look file. In the RoboAide convention this is `object__part`. Include alternate state collections and attachments. Check unloaded states too: an unlit display can hide a missing texture.
3. Resolve external images relative to the *published* look, not the artist's project. Move the pack to a different directory and open it without the build cache. Verify the same images, scale, emission and color interpretation.
4. Record source, author, license, permitted distribution and changes for the model **and** its textures, typefaces and prints. Keep the evidence for each item. Where a catalog disagrees with upstream terms, withhold the affected files until the conflict is resolved. A matching digest establishes identity, not redistribution rights.

## Check the assembled house

Rebuild derived walls, openings, fixtures, lights and printed surfaces whenever the source room changes. For each room, capture the same view in the room build and the house build. Transform both views into the room's local coordinates. Compare the object list, material bindings and light settings before comparing pixels. Expect light from adjacent rooms to differ.

Check doorways with the door open, closed and partly open. Test wall-mounted items against their actual support planes. Move a shared prop once and verify that both views see the same state. After moving its initial pose, invalidate its stored settled pose too; otherwise a later load can silently put it back.

## Check the bytes you hand off

```sh
python tools/verify_pack.py examples/pack --sha256 450dbee3c73c28d5218d6bae9fac8447c541611f94ab2c0223ea3ca48ece0c6c
```

[The example manifest](../examples/pack/manifest.json) describes one 14-byte file. For your own pack, take the expected manifest SHA-256 from a trusted release record, independently of the folder you are testing. The same version string can label multiple builds. Pin the source revision, dependency lock and pack digest together.

The checker is for a **quiescent, materialized directory**. It verifies listed lengths and SHA-256 digests, rejects linked members, and ignores undeclared extras. It does not unpack archives or check that a manifest includes every required dependency. Build your release from an explicit file list. Keep the raw assets, generated caches and source repository separate.

Finally, rebuild in an empty directory from only that file list. Include small sidecars: chapter timing, the mapping from source image to frame, color settings and attribution records. We once had a valid movie and every image, but the handoff was missing the final frame index. A checksum for a file is no substitute for shipping it or testing its deterministic reconstruction.
