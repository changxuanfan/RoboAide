"""Round trips of standalone archives; no simulation or real sensor files required."""
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

if importlib.util.find_spec('numpy') is None or importlib.util.find_spec('zstandard') is None:
    raise unittest.SkipTest('Depth archival tests need the full project dependencies')

import numpy as np

from tools import depth_archive as archive


def npy(x):
    stream = io.BytesIO()
    np.save(stream, x, allow_pickle=False)
    return stream.getvalue()


class DepthArchive(unittest.TestCase):
    def test_exact_and_fallback_keep_npy_bytes(self):
        x = np.array([[0.04, 1.23456], [0.6, np.nan]], dtype='<f4', order='F')
        x.view('<u4')[1, 1] = 0x7FC01234
        data = npy(x)
        self.assertEqual(archive.unpack(archive.pack(data)), data)
        v2 = io.BytesIO()
        np.lib.format.write_array(v2, x, version=(2, 0), allow_pickle=False)
        self.assertEqual(archive.unpack(archive.pack(v2.getvalue())), v2.getvalue())
        for scale, bad in [(1000, np.inf), (1000, -np.inf), (1000, 0), (1000, -1), (100, 0.009), (100, 656), (1000, 66)]:
            x[0, 0] = bad
            data = npy(x)
            self.assertEqual(archive.pack(data, scale), archive.pack(data))
            self.assertEqual(archive.unpack(archive.pack(data, scale)), data)

    def test_quantization_and_nan_mask(self):
        x = np.array([[6.5535, 0.04025, np.nan], [np.nan, 0.9, 1.0625]], dtype='<f4', order='F')
        for k in [1000, 100]:
            for image in (x, x[:, :1], x[:, 2:3], np.full((2, 2), np.nan, dtype='<f4')):
                blob = archive.pack(npy(image), k)
                self.assertEqual(archive.HEADER.unpack_from(blob)[1], k)
                y = np.load(io.BytesIO(archive.unpack(blob)), allow_pickle=False)
                self.assertEqual(y.dtype, image.dtype)
                np.testing.assert_array_equal(np.isnan(y), np.isnan(image))
                np.testing.assert_allclose(y, image, atol=0.5 / k + 3e-7, rtol=0)

    def test_reject_bad_input_and_corruption(self):
        data = npy(np.array([[1, np.nan]], dtype='<f4'))
        for bad in (b'not an array', data[:-1], data + b'!', npy(np.zeros((2, 2))), npy(np.zeros(3, dtype='<f4'))):
            with self.assertRaises(ValueError):
                archive.pack(bad)
        blob = archive.pack(data, 1000)
        for bad in (blob[1:], blob[:-1], blob + b'!', blob[:60] + bytes([blob[60] ^ 1]) + blob[61:]):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                archive.unpack(bad)
        # Even with a fresh outer checksum, a wrong mask digest must fail.
        wrong = bytearray(blob[:-32])
        wrong[archive.HEADER.size - 1] ^= 1
        with self.assertRaisesRegex(ValueError, 'mask'):
            archive.unpack(bytes(wrong) + archive.SHA(wrong).digest())

    def test_cli_opt_in_and_exclusive_writes(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stderr(io.StringIO()):
            root = Path(folder)
            path = root / 'source.npy'
            original = npy(np.array([[1.23456, np.nan]], dtype='<f4'))
            path.write_bytes(original)
            cases = [('', None), ('--role head', None), ('--lossless --role wrist', None), ('--quantize', None),
                     ('--quantize --role other', None), ('--quantize --role head', 10), ('--quantize --role wrist', 1)]
            for i, (flags, expected) in enumerate(cases):
                target = root / f'{i}.rad'
                restored = root / f'{i}.npy'
                args = ['pack', str(path), str(target), *flags.split()]
                with redirect_stdout(io.StringIO()) as out:
                    archive.main(args)
                    self.assertEqual(json.loads(out.getvalue())['spacing_mm'], expected)
                    archive.main(['restore', str(target), str(restored)])
                if expected is None:
                    self.assertEqual(restored.read_bytes(), original)
                with self.assertRaises(SystemExit):
                    archive.main(args)
                with self.assertRaises(SystemExit):
                    archive.main(['restore', str(target), str(path)])
                self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(SystemExit):
                archive.main(['pack', str(path), str(root / 'bad'), '--quantize', '--role', 'wrist', '--lossless'])
