"""The OBJ text is a byte-level contract with existing collision archives."""

import io
import unittest
import zlib

import numpy as np

from robocare.physics import collision_pack as pack


class CollisionTextTests(unittest.TestCase):
    def test_rounding_and_faces(self):
        p = pack.Piece(
            "a.obj",
            np.array([[1.25, -0.0, -1.25], [2.75, 0.25, -2.75], [0.0, 1.0, 2.0], [2.0, 3.0, 4.0]]),
            [[0, 1, 2], [3, 1, 2, 0]],
            1,
            "# abc\r\n",
            "\n# end\n",
        )
        expected = (
            "# abc\r\nv 1.2 -0.0 -1.2\nv 2.8 0.2 -2.8\nv 0.0 1.0 2.0\nv 2.0 3.0 4.0\nf 1 2 3\nf 4 2 3 1\n\n# end\n"
        )
        self.assertEqual(pack.obj_text(p), expected)
        data = io.BytesIO()
        pack.write(data, [p])
        data.seek(0)
        self.assertEqual(pack.listing(data), [(p.name, zlib.crc32(expected.encode()), len(expected.encode()))])
        data.seek(0)
        pieces, _ = pack.read(data)
        self.assertEqual(pack.obj_text(pieces[0]), expected)

    def test_shortest_round_trip(self):
        original = "# fmt\nv 0 -0 1e-07\nv 1 1.125 3\nv -1.375 1e+25 1\nf 1 2 3\n"
        p = pack.from_obj_text("nested/m.obj", original)
        self.assertEqual(p.decimals, -1)
        self.assertTrue(p.exact)
        self.assertEqual(pack.obj_text(p), original)

    def test_noncontiguous_block_boundaries(self):
        rows = (np.arange(2051 * 6, dtype=np.float64).reshape(-1, 6) - 123) / 8
        for n in (0, 1, 1023, 1024, 1025, 2051):
            verts = rows[:n, ::-2]
            for decimals in (0, 6, 17):
                with self.subTest(n=n, decimals=decimals):
                    expected = "".join("v " + " ".join("%.*f" % (decimals, x) for x in row) + "\n" for row in verts)
                    self.assertEqual(pack.obj_text(pack.Piece("b.obj", verts, [], decimals)), expected)

    def test_scalar_fallback(self):
        for shape in ((1, 1, 3), (1, 3, 1), (2, 2), (2, 4)):
            with self.subTest(shape=shape), self.assertRaises(TypeError):
                pack.obj_text(pack.Piece("bad.obj", np.zeros(shape), []))
        with self.assertRaises(TypeError):
            pack.obj_text(pack.Piece("bad.obj", np.zeros((1, 3)), [], 3.0))
        p = pack.Piece("c.obj", np.eye(3), [iter([2, 1, 0])], False)
        self.assertEqual(pack.obj_text(p), "v 1 0 0\nv 0 1 0\nv 0 0 1\nf 3 2 1\n")
