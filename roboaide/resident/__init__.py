"""The resident's body: a passive, fully physical person (no action library, no dialogue).

    person        the resident of a benchmark episode: his state and the contact on him (the scene builds the room with him in it:
                  benchmark/s01/adapter.py make)
    body          the physical body (mass, joint tone, joint limits, tissue contact, force record)
    joints        the single-axis anatomical joints (definition table, MJCF, read/write interface, the published openings);
                  joint_axes: the per-region axis and zero-point algorithms (arm, hand, leg, trunk)
    body_model, makehuman    the body mesh, skeleton and clothes
    contact_body  the collision shapes fitted to the skin; contact_force: force limits and the force recorder
    opening       building a task opening and support geometry
    data/         body.yaml, force_limits.yaml, joints.yaml, contact_shapes.json (published data)
The posing drive and the tools that make the openings are not part of the engine; the small test scene is tests/unit/resident/rig.py.
"""
