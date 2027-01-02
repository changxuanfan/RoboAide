"""Synthetic depth receipts and packed episode archives. No simulator or assets are launched."""

import hashlib
import importlib.util
import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from robocare.harness import records

FULL = all(importlib.util.find_spec(k) is not None for k in ("zstandard", "mujoco"))


class DepthMembers(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.root / "run"
        self.ws = self.run / "workspace"
        (self.ws / "images").mkdir(parents=True)
        self.manifest = dict(scene=dict(id="s02", options=dict(robot="g1")), formal=False, depth_archive="quantized")
        motion = records.MotionWriter(self.run / records.MOTION, 2)
        motion.add(0.0, [1.0, 2.0])
        motion.add(0.1, [1.0, 3.0])
        motion.close()
        (self.run / records.RESULT).write_text('{"state":"finished"}')
        self.other = self.ws / "images/depth_0999_head_depth.npy"
        self.other.write_bytes(b"user data, not a sensor frame")
        self.tar = self.root / "sealed.tar"

    def write(self, *rows):
        (self.run / records.MANIFEST).write_text(json.dumps(self.manifest))
        path = self.run / records.LOG
        path.unlink(missing_ok=True)
        log = records.Log(path)
        for row in rows:
            log.append(row)
        log.close()
        records.finish(self.run)

    def seal(self):
        records.seal(self.run, self.tar, depth_archive="quantized")

    def frame(self, cam, number=1, turns=0, value=0.4678):
        import numpy as np

        from robocare.robots import cameras

        w, h, near, _, model, _ = cameras.depth_table("g1")[cam]
        path = f"images/depth_{number:04d}_{cam}.npy"
        x = np.full((h, w), value, dtype="<f4")
        x[0, :] = np.nan
        x = np.ascontiguousarray(np.rot90(x, turns))
        np.save(self.ws / path, x)
        sha = hashlib.sha256((self.ws / path).read_bytes()).hexdigest()
        h, w = x.shape
        result = dict(
            ok=True,
            camera=cam,
            path=path,
            shape=[h, w],
            dtype="float32",
            unit="m (z along the optical axis)",
            nearest_m=near,
            model=model,
            intrinsics=dict(width=w, height=h),
            turned_quarters=turns,
            valid_fraction=round(float(np.isfinite(x).mean()), 4),
        )
        return dict(
            k="call",
            call=number,
            tool="robot",
            args=dict(op="depth", data=dict(camera=cam)),
            response=dict(result=result),
            depth_sha256=sha,
        )

    def test_legacy_and_modes(self):
        self.manifest.pop("depth_archive")
        self.write()
        with self.assertRaises(records.SealError):
            self.seal()
        records.seal(self.run, self.tar)
        self.assertTrue(records.check_depth_archive(self.tar, "raw"))
        self.assertTrue(records.check_sealed(self.run, self.tar))
        header, frames = records.read_motion(self.tar)
        self.assertEqual(header["n"], 2)
        self.assertEqual([a.tolist() for t, a in frames], [[1.0, 2.0], [1.0, 3.0]])
        with self.assertRaises(records.SealError):
            records.check_depth_archive(self.tar, "quantized")
        with tarfile.open(self.tar, "a") as tar:
            tar.addfile(tarfile.TarInfo("depth_archive/unexpected.rad"))
        with self.assertRaises(records.SealError):
            records.check_depth_archive(self.tar, "raw")
        self.manifest.update(depth_archive="quantized", formal=True)
        self.write()
        for mode in ("quantized", "raw", "other"):
            with self.assertRaises(records.SealError):
                records.seal(self.run, depth_archive=mode)

    @unittest.skipUnless(FULL, "requires depth archive dependencies")
    def test_failed_call_cannot_select_an_unbound_file(self):
        row = self.frame("head_depth")
        del row["depth_sha256"]
        row["response"]["result"]["ok"] = False
        self.write(row)
        self.seal()
        self.assertTrue(records.check_sealed(self.run, self.tar, depth_archive="quantized"))
        with tarfile.open(self.tar) as tar:
            self.assertEqual(json.load(tar.extractfile("depth_archive/index.json"))["files"], [])
            self.assertIn("workspace/images/depth_0001_head_depth.npy", tar.getnames())
        self.other.write_bytes(b"changed")
        self.assertFalse(records.check_sealed(self.run, self.tar, depth_archive="quantized"))

    @unittest.skipUnless(FULL, "requires depth archive dependencies")
    def test_head_wrist_and_lossless_fallback(self):
        self.write(
            self.frame("head_depth"), self.frame("wrist_left_depth", 2, 1), self.frame("wrist_right_depth", 3, 2, 70)
        )
        before = {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        self.seal()
        self.assertEqual(before, {p: p.read_bytes() for p in self.run.rglob("*") if p.is_file()})
        self.assertTrue(records.check_sealed(self.run, self.tar, depth_archive="quantized"))
        self.assertTrue(records.check_depth_archive(self.tar, "quantized"))
        self.assertFalse(records.check_sealed(self.run, self.tar))
        self.assertEqual(list(records.read_log(self.run)), list(records.read_log(self.tar)))
        self.assertEqual(records.read_result(self.run), records.read_result(self.tar))
        with tarfile.open(self.tar) as tar:
            index = json.load(tar.extractfile("depth_archive/index.json"))["files"]
            self.assertEqual(
                [(x["role"], x["units_per_m"]) for x in index], [("head", 100), ("wrist", 1000), ("wrist", 0)]
            )
            self.assertFalse(set(tar.getnames()) & {x["source"] for x in index})
            self.assertEqual(tar.extractfile(str(self.other.relative_to(self.run))).read(), self.other.read_bytes())
        # A changed source must fail even when it would round to the same integer.
        self.frame("head_depth", value=0.46781)
        self.assertFalse(records.check_sealed(self.run, self.tar, depth_archive="quantized"))
        with self.assertRaises(records.SealError):
            self.seal()  # existing output cannot be overwritten
        self.assertTrue(records.check_depth_archive(self.tar, "quantized"))

    @unittest.skipUnless(FULL, "requires depth archive dependencies")
    def test_fail_closed(self):
        for damage in (
            "missing",
            "hash",
            "unbound",
            "link",
            "shape",
            "dtype",
            "path",
            "camera",
            "duplicate",
            "reserved",
            "crc",
        ):
            with self.subTest(damage=damage):
                row = self.frame("head_depth")
                result = row["response"]["result"]
                p = self.ws / result["path"]
                if damage == "missing":
                    p.unlink()
                if damage == "hash":
                    self.frame("head_depth", value=0.46781)
                if damage == "unbound":
                    del row["depth_sha256"]
                if damage == "link":
                    p.unlink()
                    p.symlink_to(self.other)
                if damage in ("shape", "dtype", "path", "camera"):
                    result[damage] = "../arbitrary.npy"
                self.write(row, *([row] if damage == "duplicate" else []))
                if damage == "reserved":
                    (self.run / "depth_archive").touch()
                if damage == "crc":
                    with (self.run / records.LOG).open("ab") as f:
                        f.write(b"{")
                with self.assertRaises(records.SealError):
                    self.seal()
                self.assertFalse(self.tar.exists())
                self.assertEqual(self.other.read_bytes(), b"user data, not a sensor frame")
                p.unlink(missing_ok=True)
                (self.run / "depth_archive").unlink(missing_ok=True)

    @unittest.skipUnless(FULL, "requires depth archive dependencies")
    def test_unindexed_recovery(self):
        self.write(self.frame("head_depth"))
        self.seal()
        bad = self.root / "bad.tar"
        for action in ("missing", "altered", "duplicate", "index", "scale"):
            with self.subTest(action=action), tarfile.open(self.tar) as src, tarfile.open(bad, "w") as dst:
                for member in src:
                    data = src.extractfile(member).read()
                    if member.name.endswith(".rad"):
                        if action == "missing":
                            continue
                        if action == "altered":
                            data = data[:-1] + bytes([data[-1] ^ 1])
                        if action == "duplicate":
                            dst.addfile(member, io.BytesIO(data))
                    if member.name == "depth_archive/index.json":
                        if action == "index":
                            continue
                        if action == "scale":
                            data = data.replace(b'"units_per_m":100', b'"units_per_m":101')
                    dst.addfile(member, io.BytesIO(data))
            with self.assertRaises(records.SealError):
                records.check_depth_archive(bad, "quantized")
            self.assertFalse(records.check_sealed(self.run, bad, depth_archive="quantized"))
