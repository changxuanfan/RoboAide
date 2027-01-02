"""Round trips of standalone archives; no simulation or real sensor files required."""

import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

if importlib.util.find_spec("numpy") is None or importlib.util.find_spec("zstandard") is None:
    raise unittest.SkipTest("Depth archival tests need the full project dependencies")

import numpy as np

from robocare.harness import depth_archive as codec
from tools import depth_archive as archive


def npy(x):
    stream = io.BytesIO()
    np.save(stream, x, allow_pickle=False)
    return stream.getvalue()


class DepthArchive(unittest.TestCase):
    def test_exact_and_fallback_keep_npy_bytes(self):
        x = np.array([[0.04, 1.23456], [0.6, np.nan]], dtype="<f4", order="F")
        x.view("<u4")[1, 1] = 0x7FC01234
        data = npy(x)
        self.assertEqual(archive.unpack(archive.pack(data)), data)
        v2 = io.BytesIO()
        np.lib.format.write_array(v2, x, version=(2, 0), allow_pickle=False)
        self.assertEqual(archive.unpack(archive.pack(v2.getvalue())), v2.getvalue())
        for scale, bad in [
            (1000, np.inf),
            (1000, -np.inf),
            (1000, 0),
            (1000, -1),
            (100, 0.009),
            (100, 656),
            (1000, 66),
        ]:
            x[0, 0] = bad
            data = npy(x)
            self.assertEqual(archive.pack(data, scale), archive.pack(data))
            self.assertEqual(codec.verify(data, archive.pack(data, scale), scale), 0)
            self.assertEqual(archive.unpack(archive.pack(data, scale)), data)

    def test_quantization_and_nan_mask(self):
        x = np.array([[6.5535, 0.04025, np.nan], [np.nan, 0.9, 1.0625]], dtype="<f4", order="F")
        for k in [1000, 100]:
            for image in (x, x[:, :1], x[:, 2:3], np.full((2, 2), np.nan, dtype="<f4")):
                blob = archive.pack(npy(image), k)
                self.assertEqual(archive.HEADER.unpack_from(blob)[1], k)
                self.assertEqual(codec.verify(npy(image), blob, k), k)
                y = np.load(io.BytesIO(archive.unpack(blob)), allow_pickle=False)
                self.assertEqual(y.dtype, image.dtype)
                np.testing.assert_array_equal(np.isnan(y), np.isnan(image))
                np.testing.assert_allclose(y, image, atol=0.5 / k + 3e-7, rtol=0)

    def test_reject_bad_input_and_corruption(self):
        data = npy(np.array([[1, np.nan]], dtype="<f4"))
        for bad in (b"not an array", data[:-1], data + b"!", npy(np.zeros((2, 2))), npy(np.zeros(3, dtype="<f4"))):
            with self.assertRaises(ValueError):
                archive.pack(bad)
        blob = archive.pack(data, 1000)
        for bad in (blob[1:], blob[:-1], blob + b"!", blob[:60] + bytes([blob[60] ^ 1]) + blob[61:]):
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive.unpack(bad)
        # Even with a fresh outer checksum, a wrong mask digest must fail.
        wrong = bytearray(blob[:-32])
        wrong[archive.HEADER.size - 1] ^= 1
        with self.assertRaisesRegex(ValueError, "mask"):
            archive.unpack(bytes(wrong) + archive.SHA(wrong).digest())

    def test_verify_policy_and_source(self):
        data = npy(np.array([[1.125, np.nan]], dtype="<f4"))  # 112.5 head steps rounds to 112
        exact, head, wrist = (codec.pack(data, k) for k in (0, 100, 1000))
        self.assertEqual(codec.verify(data, exact, 0), 0)
        self.assertEqual(codec.verify(data, head, 100), 100)
        for blob, requested in [(head, 0), (head, 1000), (wrist, 100), (exact, 100), (exact, 1)]:
            with self.assertRaises(ValueError):
                codec.verify(data, blob, requested)
        for wrong in ([[1.13, np.nan]], [[np.nan, 1.125]], [[1.125], [np.nan]]):
            with self.assertRaises(ValueError):
                codec.verify(data, codec.pack(npy(np.array(wrong, dtype="<f4")), 100), 100)
        x = np.array([[np.inf, np.nan]], dtype="<f4")
        fallback = codec.pack(npy(x), 1000)
        x.view("<u4")[0, 1] ^= 1  # same NaN mask, different source bytes
        with self.assertRaisesRegex(ValueError, "source bytes"):
            codec.verify(npy(x), fallback, 1000)

    def test_source_cli_without_install(self):
        self.assertIs(archive.pack, codec.pack)
        self.assertIs(archive.verify, codec.verify)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "depth.npy"
            path.write_bytes(npy(np.array([[0.025, np.nan]], dtype="<f4")))
            cmd = [sys.executable, "-IB", str(Path(archive.__file__).resolve())]
            subprocess.run([*cmd, "pack", "depth.npy", "frame.rad"], cwd=root, check=True, capture_output=True)
            subprocess.run([*cmd, "restore", "frame.rad", "copy.npy"], cwd=root, check=True, capture_output=True)
            self.assertEqual((root / "copy.npy").read_bytes(), path.read_bytes())

    def test_cli_opt_in_and_exclusive_writes(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            root = Path(folder)
            path = root / "source.npy"
            original = npy(np.array([[1.23456, np.nan]], dtype="<f4"))
            path.write_bytes(original)
            cases = [
                ("", None),
                ("--role head", None),
                ("--lossless --role wrist", None),
                ("--quantize", None),
                ("--quantize --role other", None),
                ("--quantize --role head", 10),
                ("--quantize --role wrist", 1),
            ]
            for i, (flags, expected) in enumerate(cases):
                target = root / f"{i}.rad"
                restored = root / f"{i}.npy"
                args = ["pack", str(path), str(target), *flags.split()]
                with redirect_stdout(io.StringIO()) as out:
                    archive.main(args)
                    self.assertEqual(json.loads(out.getvalue())["spacing_mm"], expected)
                    archive.main(["restore", str(target), str(restored)])
                if expected is None:
                    self.assertEqual(restored.read_bytes(), original)
                with self.assertRaises(SystemExit):
                    archive.main(args)
                with self.assertRaises(SystemExit):
                    archive.main(["restore", str(target), str(path)])
                self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(SystemExit):
                archive.main(["pack", str(path), str(root / "bad"), "--quantize", "--role", "wrist", "--lossless"])


def test_all_quantized_depth_codes_preserve_binary64_reference():
    for scale in codec.UNITS_PER_M.values():
        codes = np.arange(65536, dtype="<u2").reshape(256, 256)
        reference = (codes.astype(np.float64) / scale).astype("<f4")
        reference[0, 0] = np.nan
        src = io.BytesIO()
        np.save(src, reference)
        packed = codec.pack(src.getvalue(), scale)
        assert codec.HEADER.unpack_from(packed)[1] == scale
        assert codec.depth(codec.unpack(packed)).tobytes() == reference.tobytes()
