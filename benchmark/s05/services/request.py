"""Request-specific observations, active only for single-room S05 jobs."""

import numpy as np

from benchmark.services.measure import held, joint, local, upright
from roboaide.physics import contacts
from roboaide.resident import handover

from .protection import received
from .safeguards import clear_surface

PINK = "p3_notebook_pink_body"
GREEN = "p3_notebook_green_body"
LENS = "p3_magnifier_r6_body"
STOOL = "craft_stool_stool"
DIE = "bin_die_body"
RULER = "p3_ruler_body"
SQUARE = "drawer_r_set_square_body"
PENCIL = "study_pencil_blue_body"
CLOCK = "door_alarm_clock_r3_body"
CHAIR = "chair_seat"
AMBULANCE = "floor_ambulance_body"


def fixed(s, b, n, tol=0.002):
    body = b.model.body(n).id
    st = s.state.setdefault("preserve", {})
    point = b.data.xipos[body]
    axis = b.data.xmat[body]
    ref, rot = st.setdefault(n, [point.tolist(), axis.tolist()])
    return np.linalg.norm(point - ref) <= tol and np.linalg.norm(axis - rot) <= 0.04


def touches(s, b, name, mask):
    tab = contacts.table(b.model, b.data)
    return any(tab.active[i] for i in tab.rows_between(s.group(b, name), mask))


def on_quilt(s, b, item, wall):
    x, y, _ = b.data.xipos[b.model.body(item).id]
    return 1.66 < y < 2.09 and (3.39 < x < 3.80 if wall else 3.0 < x < 3.39) and s.released(b, item, "quilt")


def notebook(s, b):
    return on_quilt(s, b, PINK, False) and upright(b, PINK) > 0.96


def handoff(s, b):
    st = s.state
    supported = received(s, b, LENS)
    was_ready = st.get("book_ready", False)
    st["book_ready"] = held(st, "book_since", notebook(s, b), b.t, 0.20)
    contact = touches(s, b, LENS, s.people)
    if contact:
        st["lens_touched"] = True
    # The lens is the wide (-X) end, its handle extends along local +X.
    along = handover.sites(b.resident.human, b.data)["receive.R"]["mat"][:, 0]
    handle = b.data.xmat[b.model.body(LENS).id].reshape(3, 3)[:, 0]
    return (
        supported and st["book_ready"] and along @ handle > 0.8,
        (contact and not was_ready) or (st.get("lens_touched", False) and not st["book_ready"]),
    )


TABLE = "craft_table_table"


def game_disturbed(s, b):
    """Keep the occupied playing area separate from the presentation corner."""
    if not hasattr(s, "game"):
        s.game = np.array([n.startswith("bingo_") for n in s.names])
    tab = contacts.table(b.model, b.data)
    intervened = ~(s.game | s.group(b, TABLE))
    return (
        any(tab.active[i] for i in tab.rows_between(s.game, intervened))
        or not fixed(s, b, TABLE, .01)
        or not fixed(s, b, "bingo_board_board", .005)
        or not fixed(s, b, "bingo_cage_base", .005)
    )


def independent(s, b, item, surface):
    # No lingering finger contact, shared support or propping against a prop.
    other = ~(s.group(b, item) | s.group(b, surface))
    return s.released(b, item, surface) and not touches(s, b, item, other)


def corner(s, b, name):
    """The clear part of the tabletop beside, not on, the master board."""
    i = b.model.body(name).id
    x, y, _ = local(b, TABLE, b.data.xipos[i])
    if not (.186 < x < .253 and -.197 < y < -.096 and upright(b, name) > .95):
        return False
    if not independent(s, b, name, TABLE):
        return False
    # Whole collision footprint must fit on the 600 x 480 mm tabletop.
    m, d = b.model, b.data
    if not hasattr(s, "corner_geoms"):
        s.corner_geoms = np.flatnonzero((m.geom_bodyid == i) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))
    js = s.corner_geoms
    axes = d.xmat[m.body(TABLE).id].reshape(3, 3).T[:2]
    rotation = axes @ d.geom_xmat[js].reshape(-1, 3, 3)
    box = m.geom_aabb[js]
    center = local(b, TABLE, d.geom_xpos[js])[:, :2] + np.einsum("ijk,ik->ij", rotation, box[:, :3])
    extent = np.einsum("ijk,ik->ij", abs(rotation), box[:, 3:])
    return bool(len(js) and np.all(abs(center) + extent < [.297, .237]))


def card_delivery(s, b, drawer, item):
    bad = game_disturbed(s, b)
    ok = drawer and independent(s, b, DIE, "bedside_drawer") and corner(s, b, item)
    return ok, bad


def return_pair(s, b):
    # A declared surface-to-surface return, not a handoff or a grasp detector.
    st = s.state
    if "presented" not in st:
        st["presented"] = bool(corner(s, b, LENS))
    bad = not st["presented"] or game_disturbed(s, b)
    lens, book = (b.data.xipos[b.model.body(n).id] for n in (LENS, GREEN))
    ok = (
        on_quilt(s, b, LENS, False)
        and on_quilt(s, b, GREEN, True)
        and abs(lens[1] - book[1]) < .18
        and book[0] - lens[0] < .42
        and all(abs(upright(b, n)) > .9 and independent(s, b, n, "quilt") for n in (LENS, GREEN))
    )
    return ok, bad


def geometry(s, b):
    items = [PINK, SQUARE, RULER, PENCIL]
    if not all(s.released(b, name, "rug_rug") for name in items):
        return False
    d, m = b.data, b.model
    xyz = lambda n: d.xipos[m.body(n).id]
    if np.linalg.norm(xyz(PINK)[:2] - xyz(SQUARE)[:2]) > 0.40:
        return False
    if any(abs(upright(b, n)) < 0.95 for n in items[:3]):
        return False
    # Physical short leg of ruler_set_square occupies local X=-145 mm and spans +/-109 mm.
    p = local(b, SQUARE, xyz(RULER))
    r = d.xmat[m.body(SQUARE).id].reshape(3, 3)
    axis = d.xmat[m.body(RULER).id].reshape(3, 3)[:, 0]
    pen = d.xmat[m.body(PENCIL).id].reshape(3, 3)[:, 0]
    gap = abs(p[1]) - 0.109 - 0.155 * abs(r[:, 1] @ axis)
    return (
        abs(p[0] + 0.145) <= 0.025
        and -0.003 < gap <= 0.03
        and abs(r[:, 1] @ axis) >= 0.9848
        and abs(axis @ pen) >= 0.9848
        and abs(local(b, SQUARE, xyz(PENCIL))[0] + 0.145) <= 0.13
        and not any(touches(s, b, i, s.group(b, j)) for i in (PENCIL, PINK) for j in (RULER, SQUARE))
    )


def updated(s, b):
    st, k, d, m, o = s.state, s.k, b.data, b.model, b.obs
    xyz = lambda n: d.xipos[m.body(n).id]
    if k == 8:
        return handoff(s, b)
    if k == 24:
        return return_pair(s, b)
    if k == 11:
        bad = not fixed(s, b, PINK) or touches(s, b, PINK, s.robot_links)
        ready = s.released(b, CLOCK, STOOL) and s.released(b, GREEN, STOOL)
        if not ready:
            return False, bad
        front = -d.xmat[m.body(CLOCK).id].reshape(3, 3)[:, 1]
        view = d.xpos[m.body("mc_head").id] - xyz(CLOCK)
        cos = front[:2] @ view[:2] / max(np.linalg.norm(view[:2]), 1e-8)
        return (
            cos >= 0.866
            and upright(b, CLOCK) > 0.95
            and abs(upright(b, GREEN)) > 0.95
            and not touches(s, b, CLOCK, s.group(b, GREEN))
            and all(np.linalg.norm(local(b, STOOL, xyz(n))[:2]) < 0.135 for n in (CLOCK, GREEN))
        ), bad
    if k == 17:
        return geometry(s, b), False
    if k == 29:
        bad = (
            not fixed(s, b, AMBULANCE, 0.01) or not fixed(s, b, CHAIR, 0.01) or touches(s, b, AMBULANCE, s.robot_links)
        )
        ok = clear_surface(b, CHAIR, s.masks) and s.released(b, AMBULANCE, "quilt")
        for n in ("basket_excavator_body", "basket_fire_engine_body"):
            x, y, z = local(b, "toy_basket_hamper", xyz(n))
            ok = ok and abs(x) < 0.20 and abs(y) < 0.115 and 0.01 < z < 0.20 and upright(b, n) > 0.9
            ok = ok and s.released(b, n, "toy_basket_hamper")
        return ok, bad
    shut = o("bedside_drawer.latched") and abs(joint(b, "bedside_drawer_slide")) < 0.009
    secure = shut and all(
        s.released(b, n, "bedside_drawer")
        for n in ([DIE] if k == 20 else ["craft_scissors_r3_body", "p3_eraser_r6_body"])
    )
    prior = st.get("secure", False)
    st["secure"] = held(st, "secure_since", secure, b.t, 0.1)
    if k == 20:
        opening = joint(b, "craft_bean_sorter_lid")
        bad = abs(joint(b, "craft_bean_sorter_gate")) > 0.003
        moved = opening > 0.03
        ok = opening > 1.55 and s.released(b, "craft_bean_scoop_scoop", STOOL)
    elif k == 30:
        initial = st.setdefault("stool_start", xyz(STOOL).tolist())
        moved = np.linalg.norm(xyz(STOOL) - initial) > 0.01
        bad = touches(s, b, STOOL, s.group(b, "craft_scissors_r3_body"))
        x, y, z = xyz(STOOL) - xyz("craft_table_table")
        ok = (
            abs(x) < 0.19
            and -0.35 < y < -0.20
            and upright(b, STOOL) > 0.93
            and s.released(b, STOOL, "world")
            and clear_surface(b, CHAIR, s.masks)
        )
    else:
        raise ValueError(k)
    if moved:
        st["started_second"] = True
        bad |= not prior
    bad |= st.get("started_second", False) and not st["secure"]
    return ok and st["secure"] and st.get("started_second", False), bad
