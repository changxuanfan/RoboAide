"""Tiny weld and dispenser fixture. No room assets, robot, renderer or evaluator."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import mujoco

from benchmark.home import bindings as behaviors
from robocare.behaviors import TYPES, World, devices
from robocare.physics import contacts


def pack(world=World, *, n=3, hold=0.001, count=5, lid=True, gravity=0.0, mobile=False):
    sheets = "".join(
        f'<body name="s{i}"><freejoint name="free{i}"/>'
        '<geom size=".004" mass=".01" contype="2" conaffinity="1"/></body>'
        for i in range(n)
    )
    welds = "".join(f'<weld body1="pack" body2="s{i}" name="w{i}"/>' for i in range(n))
    move = '<freejoint name="base"/>' if mobile else ""
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><option gravity="0 0 {gravity}" timestep=".001"/>
        <worldbody><body name="pack">{move}<geom mass="1" size=".01" contype="0" conaffinity="0"/></body>
        <body name="cover"><joint type="slide" axis="1 0 0" name="lid" range="0 1"/>
        <geom size=".002" contype="0" conaffinity="0"/></body>{sheets}</worldbody>
        <equality>{welds}</equality></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    forces = [f"w{i}" for i in range(n)]
    names = [f"s{i}" for i in range(n)]
    bind = dict(
        forces=forces,
        welds=forces,
        collide=names,
        sheets=names,
        slot="slot",
        access={"box": "slot"},
        takers={"robot": "hand"},
        park={str(i): f"free{i}" for i in range(n)},
    )
    if lid:
        bind["lids"] = {"box": "lid"}
    spec = dict(
        name="box", type="SheetDispenser", bind=bind, params=dict(compartments={"box": {"wipe": count}}, hold_s=hold)
    )
    return world(m, d, [spec], {"slot": dict(body="pack"), "hand": dict(body="cover", pos=[-0.5, 0.0, 0.0])})


def pull(w, i, force, lid=0.5):
    d = w.data
    d.joint("lid").qpos[0] = lid
    d.xfrc_applied[:] = 0
    d.body(f"s{i}").xfrc_applied[2] = force
    d.time += w.dt
    mujoco.mj_forward(w.model, d)
    behaviors.step({"s04": w})


class SheetInputs(unittest.TestCase):
    def test_closed_release_rearm_and_restock(self):
        w = pack()
        b = w.behaviors["box"]
        behaviors.prime(w)
        self.assertTrue(all(v is not None for v in b._inp["forces"]))
        pull(w, 0, 2.0, lid=0.0)
        self.assertGreater(b.s["pull_force"], b.s["release_now"])
        self.assertEqual(b.s["pulled"], 0)
        self.assertEqual(b._inp["forces"][1:], [None, None])
        self.assertIsNone(b._inp["sheets"])
        pull(w, 0, 2.0)
        self.assertEqual(b.s["_wait"], 0)
        pull(w, 1, 2.0)
        self.assertFalse(b.s["exposed"])
        self.assertIsNotNone(b._inp["sheets"][0])
        w.data.joint("free0").qpos[2] = 0.06
        pull(w, 1, 2.0)  # rearming is not itself another pull
        self.assertEqual((b.s["exposed_sheet"], b.s["pulled"]), (1, 1))
        pull(w, 1, 2.0)
        self.assertIsNotNone(b._inp["forces"][1])
        self.assertEqual(b.s["_wait"], 1)
        self.assertEqual(w.command("box", "restock", count=5)["n"], 2)
        saved = w.capture_state()
        for _ in range(2):
            pull(w, 0, 0.0)
            self.assertTrue(all(w.data.eq_active))
            self.assertEqual((b.s["exposed_sheet"], b.s["pool_left"]), (0, 3))
            w.restore_state(saved)

    def test_no_exposure_still_synchronizes(self):
        w = pack(count=0)
        cs = contacts.Contacts.of(w.model, w.data)
        pull(w, 0, 0.0)
        self.assertEqual(cs._t, w.data.time)
        self.assertFalse(cs._held or cs._scope)
        self.assertTrue(w.command("box", "put", compartment="box", item="wipe")["ok"])
        pull(w, 0, 2.0)
        self.assertEqual(w.behaviors["box"].s["exposed_sheet"], 0)
        self.assertTrue(w.command("box", "take", compartment="box", item="wipe")["ok"])
        pull(w, 0, 2.0)
        self.assertEqual(w.behaviors["box"].s["exposed_sheet"], -1)
        self.assertEqual(w.behaviors["box"].s["pulled"], 0)

    def test_nonzero_sleep_record(self):
        from robocare.physics import speed

        w = pack(gravity=-9.81)
        speed.enable_sleep(w.model)
        for _ in range(150):
            mujoco.mj_step(w.model, w.data)
            behaviors.step({"s01": w})
        cs = contacts.Contacts.of(w.model, w.data)
        self.assertEqual(len(cs._eq), 3)
        self.assertGreater(cs._eq[0][2], 0.09)
        self.assertEqual(w.behaviors["box"]._inp["forces"][0], cs._eq[0])

    def test_first_read_after_writer_even_with_empty_pack(self):
        w = pack(count=0)
        cs = contacts.Contacts.of(w.model, w.data)
        pull(w, 0, 0.0)  # establish the HOME gates
        prior = SimpleNamespace(step=lambda inp, dt: {"change": True})

        def change(value):
            self.assertFalse(cs._held or cs._scope)
            w.data.time += 0.123

        w._order.insert(0, (prior, 1, [("n", lambda: cs.table().n)], {"change": change}, {}))
        w._home_gates.insert(0, (None, {"dormant": False}))
        behaviors.step({"s04": w})
        self.assertEqual(cs._t, w.data.time)
        self.assertFalse(cs._held or cs._scope)
        self.assertEqual(w.behaviors["box"]._inp["t"], w.data.time)

    def test_hold_and_restore_on_second_sheet(self):
        w = pack(hold=0.01)
        b = w.behaviors["box"]
        for _ in range(10):
            pull(w, 0, 2.0)
        w.data.joint("free0").qpos[2] = 0.06
        pull(w, 1, 0.0)
        self.assertEqual(b.s["exposed_sheet"], 1)
        for _ in range(9):
            pull(w, 1, 2.0)
        self.assertEqual(b.s["pulled"], 1)
        held = w.capture_state()
        pull(w, 1, 0.0)
        self.assertEqual(b.s["_over"], 0.0)
        w.restore_state(held)
        self.assertTrue(w.command("box", "restock", which=[0])["ok"])
        pull(w, 1, 2.0)
        self.assertEqual((b.s["pulled"], b.s["_wait"]), (2, 1))
        self.assertEqual(b.s["_out"], [False, True, False])

    def test_eager_controls_and_small_pools(self):
        class Replacement(devices.SheetDispenser):
            pass

        for size in (0, 1):
            w = pack(n=size)
            w.step()
            self.assertEqual(len(w.behaviors["box"]._inp["forces"]), size)
        with patch.dict(TYPES, SheetDispenser=Replacement):
            w = pack()
            w.step()
            self.assertTrue(all(v is not None for v in w.behaviors["box"]._inp["forces"]))
        w = pack()
        with patch.object(contacts.Contacts, "CHECK_HELD", True):
            w.step()
            self.assertTrue(all(v is not None for v in w.behaviors["box"]._inp["forces"]))
