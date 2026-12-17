from . import reading as r
from .s03_checks import who
from .shared_slider import slider

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA, wet_garment=True)
SETUP = dict(settle_s=1.8)


def prepare(b, setup):
    r.dryer(b)


def hang(a, b):
    closed, bad = slider(a, b)
    ready, lost = r.garment(a, b)
    # A flexible shirt can meet opposing surfaces on different vertices.
    # A rigid-body pair test alone misses this kind of entrapment.
    if b.data.joint("shell_balcony_slider_door").qvel[0] < -0.001 or closed:
        from roboaide.physics import contacts

        table = contacts.table(b.model, b.data)
        touched = set(table.body[(table.flex == b.garment.flex).any(axis=1) & table.active].flat)
        leaf = b.model.body("shell_balcony_slider_leaf").id
        frame = b.model.body("shell_balcony_slider_frame").id
        bad |= leaf in touched and frame in touched
    # Verify current support, not a cached earlier positive after a release.
    if ready:
        actors = who(a, b, "robot") | who(a, b, "person")
        current = a.front.support(actors[b.model.geom_bodyid])
        ready = current is not None and current["ok"] and not b.robot_state()["holding"]
    return ready and closed, lost or bad


def begin(b, setup):
    return r.Monitor(
        b,
        hang,
        0.35,
        protected=[
            k for k, v in b.sim.observables().items() if k.startswith("hang_laundry") and k.endswith(".hanging") and v
        ],
    )
