"""Test rig of the resident tests: the nursing bed (or the wheelchair), the pillow, a floor and the resident, with the same engine
settings as the whole room. Also used by the workshop's check tools."""
import mujoco
import numpy as np

from roboaide.resident import body as dynamic


def bench_scene(state="semi", body=True, posture="auto", fit_body=True, extra_world="", record_forces=True, calib="fresh"):
    """A small scene with only the nursing bed (or the wheelchair), the pillow, a floor and the resident, with the engine settings
    of the whole room (roboaide/physics/model.py). state is lying, semi, edge or wheelchair; the bed, the wheelchair and the
    resident's opening posture are set like the state of the same name in benchmark/s01/room.py.
    Returns dict(model, data, human, body, advance): advance() takes one physics step (body.physics_step: mj_step1, friction
    direction reference, mj_step2, body.step()). No quilt (the soft quilt is not part of this rig).
    calib: "fresh" (default) computes the posture offsets in this scene (calibrate_here, cached by scene fingerprint; a different
    bed or bed height recomputes them); "stored" uses the table stored in body.yaml (calibrated on a frozen baseline bed, kept only
    for comparison)."""
    from benchmark.s01 import room as s01
    from roboaide.physics.model import build
    from roboaide.physics.asset import Asset
    from roboaide.resident import contact_body
    S = s01.Scene()
    S.state, S.lite = state, False
    S.world += '<geom name="floor" type="plane" pos="0 0 0" size="6 6 0.1" group="3" friction="0.35 0.005 0.0001"/>'
    # bed, mattress and pillow as in the whole room (low bed, lift frame lowered with ref set, BED_X_SHIFT, section holds, semi-reclined
    # support pillow; the mattress is the rigid segment pad by default)
    s01.place_bed(S)
    # parallelogram coupling of the bed rails (added automatically from meta by Scene.put in the whole room)
    if not S.meta_equality:
        S.equality += (S.used["bed"].meta.get("equality") or "").replace("{P}", "bed_")
    if state == "wheelchair":
        wxy, wyaw = s01.wheelchair_at(state)
        wa = Asset("wheelchair")
        S.put(wa, wxy, yaw=wyaw, fixed=False, raw=True, prefix="wheelchair")
        S.put(Asset("wheelchair_cushion"), wxy, yaw=wyaw, fixed=False, raw=True, prefix="wheelchair_cushion")
        S.equality += wa.meta["equality"].replace("{P}", "wheelchair_")
    S.world += extra_world
    human = s01.make_resident(state)
    if fit_body:
        contact_body.install(human)
    sc = dict(assets=S.mesh, world=S.world, contact=S.contact, equality=S.equality, actuator=S.actuator)
    model, data = build(sc, [human])
    s01.set_bed(model, data, {"height": s01.BED_HEIGHT, **s01.STATES[state][2]})      # the opening bed height shared by the whole room
    s01.set_wheelchair(model, data, state)
    mujoco.mj_forward(model, data)
    s01.STATES[state][0](human)
    mujoco.mj_forward(model, data)
    out = dict(model=model, data=data, human=human, body=None, scene=S)
    if body:
        # posture name given explicitly (the state name), not detected
        b = dynamic.Body(model, data, human=human, posture=state if posture == "auto" else posture, record_forces=record_forces)
        out["body"] = b

        out["advance"] = b.physics_step                 # mj_step1 -> friction direction reference -> mj_step2 -> body.step()
        # the opening is already a settled posture with the spring zeros in the file: no calibration that would push back to it
        if calib == "fresh" and getattr(human, "_opening", None):
            out["calib_log"], out["calib_cached"] = [], False
            out["calib_data"] = mujoco.MjData(model)
            mujoco.mj_copyData(out["calib_data"], model, data)
        elif calib == "fresh":
            # compute the posture offsets for this scene (not the body.yaml table calibrated on a frozen baseline bed)
            # Lower first, then calibrate: the opening posture often hangs a few centimetres above the support, and offsets calibrated
            # with the pelvis pinned in mid-air make the body sag more once it lands.
            from roboaide.resident import opening
            sb = opening.Body(model, data, human)
            q_open = data.qpos[sb.qadr:sb.qadr + 7].copy()
            lift, _ = opening.lift_out(model, data, sb)
            out["lift_m"] = lift.round(4).tolist()
            out["lowered_m"] = opening.lower_onto(model, data, sb) if not np.any(lift) else 0.0
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            _, out["calib_log"], out["calib_cached"] = dynamic.calibrate_here(b, b.physics_step)
            # the state with the pelvis pinned during calibration: the calibration is verified in that same pose (on the opening pose the
            # error reads larger, e.g. lying hip 11.9 deg and semi elbow 4.3 deg vs 0.2 / 1.7 deg)
            out["calib_data"] = mujoco.MjData(model)
            mujoco.mj_copyData(out["calib_data"], model, data)
            # back to the opening pose: the small-scene tests release from the opening posture (matching the pose stored in Human)
            data.qpos[sb.qadr:sb.qadr + 7] = q_open
            data.qvel[:] = 0
            mujoco.mj_forward(model, data)
            if record_forces:                            # steps taken during calibration are not part of the force record
                from roboaide.resident.contact_force import Recorder
                b.forces = Recorder(model, data, b.prefix)
    else:
        from roboaide.physics import step as sim_contact
        out["advance"] = lambda: sim_contact.step(model, data)  # the room-wide step function (with the friction cap)
    return out
