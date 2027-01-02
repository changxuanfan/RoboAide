"""Assemble s03 in local coordinates for the connected apartment."""

from benchmark.composition import ENCLOSURE_STEPS, _add, _force_on, _scene, _shell_owned, lights_check, spec_lights


def compose(time="day", state="empty", raining=False, lights=None, drop=(), wet_garment=False):
    """drop: layout row names left out (benchmark/s03/people.cleared: the loose things where an opening's person goes)."""
    from . import room as m

    S = m.make_scene()
    S.meta_equality = True  # room.build: objects' meta equalities, the opening state
    S.state = state
    skipped = []
    for row in m.layout(**dict(m.DEFAULT_OPENING, time=time, state=state, raining=raining)):
        if row.get("step") in ENCLOSURE_STEPS:
            skipped.append(row["step"])
            continue
        if _shell_owned(row):
            skipped.append(f"object {row['name']} ({row['object']}): the shell places the kit fixture of this opening")
            continue
        if row.get("name") in drop:
            skipped.append(f"object {row['name']}: cleared for the old person (benchmark/s03/people.CLEAR)")
            continue
        _add(S, row, skipped)
    _s03_after_rows(m, S)
    if wet_garment:
        from benchmark.objects.lounge import flexcloth

        S.world += flexcloth.xml()
    if lights == "all_on":
        _force_on(S.lights, spec_lights("s03"))
    look = dict(assets=S.looks, lights=[L for L in (m.lamp(l, time) for l in S.lights) if L], images=m.screen_images())
    if hasattr(m, "lamp_targets"):  # S03 room.py: the lit lights' glow targets start lit ("emission:<light>" 1)
        glow = m.lamp_targets(S.lights, look["lights"])
        if glow:
            look["targets"] = glow
            look["state0"] = {f"emission:{n}": 1.0 for n in glow}
    q = {}
    st = getattr(m, "settled", None)
    return dict(
        reserved_instances=set(getattr(S, "used", {})),
        scene=_scene(S),
        look=look,
        qinit=q,
        gaps=[],
        skipped=skipped,
        cameras=dict(S.cameras),
        settled=(st(f"{state}|{'wet' if raining else 'dry'}") if st else {}),
        lights=lights_check("s03", look, lights),
        light_names=[l.get("name") for l in S.lights if isinstance(l, dict)],
    )


def _s03_after_rows(m, S):
    """benchmark/s03/room.build after its rows (parity, read only): fx equalities (phone cord, mailbox key, BP cuff, washer laundry),
    soft goods attached to their supports, hanger/pole exclusions, the wheelchair cushion's spring columns."""
    from robocare.behaviors.library import entry_and_porch, laundry_and_plants, vital_signs

    if "big_button_phone_corded" in S.used and "phone_handset_big_button" in S.used:
        S.equality += entry_and_porch.phone_equality()
    if "mailbox_wall_lockable" in S.used and "key_tagged_mailbox" in S.used:
        S.equality += entry_and_porch.mailbox_equality()
    if "blood_pressure_monitor_arm" in S.used and "blood_pressure_cuff_tubed" in S.used:
        S.equality += vital_signs.bp_equality()
    laundry = {"laundry_bag_mesh": "bag"} if "laundry_bag_mesh" in S.used else {}
    if "bal_washer" in S.used and laundry:
        S.equality += laundry_and_plants.washer_equality("bal_washer", laundry, names=laundry_and_plants.NAMES_S03)
    S.soft_attached = m.attach_soft(S)
    if '<body name="crank_rack_carrier"' in S.world:
        for inst in sorted(S.used):
            if inst.startswith("laundry_") and f'<body name="{inst}_hanger"' in S.world:
                S.contact += f'<exclude body1="crank_rack_carrier" body2="{inst}_hanger"/>'
    if "wheelchair_cushion" in S.used:
        from benchmark.shared import soft

        soft.after_put(S, S.used["wheelchair_cushion"], "wheelchair_cushion")
