"""Exercise the child bootstrap with local doubles, without importing Anny or torch."""
import ast
import builtins
import gzip
import hashlib
import io
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
from unittest import TestCase
from unittest.mock import Mock


def child_code(source):
    path = Path(__file__).resolve().parents[1] / 'roboaide/resident/body_model.py'
    child = next(ast.literal_eval(n.value) for n in ast.parse(path.read_bytes()).body
                 if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', None) == '_ANNY_CHILD')
    # Pin this in-memory copy to the fixture, keeping the actual hash check and file read.
    return re.sub(r'[0-9a-f]{64}', hashlib.sha256(source).hexdigest(), child, count=1)


class AnnyChildTest(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source = root / 'full_model.py'
        self.source.write_bytes(b'# test module\n')
        self.code = child_code(self.source.read_bytes())
        self.target = root / 'rows.gz'
        self.original = Mock()
        self.model = Record(__file__=str(self.source), load_blend_shape=self.original)
        self.anny = Record(__version__='0.6.2')
        self.torch = Record(float64=float, get_default_device=lambda: Record(type='cpu'),
                            zeros=self.zeros)

    @staticmethod
    def zeros(shape, dtype):
        rows = [(0.,) * shape[1]] * shape[0]
        return Record(numpy=lambda: rows)

    def build(self, callback):
        streams = Record(argv=['child'], stdin=Record(buffer=io.BytesIO()),
                         stdout=Record(buffer=io.BytesIO()), stderr=None)
        modules = {'anny': self.anny, 'anny.models': Record(full_model=self.model), 'torch': self.torch, 'sys': streams}

        def local_import(name, *args):
            return modules[name] if name in modules else builtins.__import__(name, *args)

        self.anny.create_fullbody_model = Mock(side_effect=lambda **kw: callback(self.model.load_blend_shape))
        try:
            exec(self.code, {'__builtins__': dict(vars(builtins), __import__=local_import)})
        finally:
            self.assertIs(self.model.load_blend_shape, self.original)
        self.anny.create_fullbody_model.assert_called_once()

    def test_unknown_or_changed_installation(self):
        self.anny.__version__ = '0.0.0'
        self.build(lambda fn: self.assertIs(fn, self.original))
        del self.anny.__version__
        self.build(lambda fn: self.assertIs(fn, self.original))
        self.anny.__version__ = '0.6.2'
        device = self.torch.get_default_device
        del self.torch.get_default_device
        self.build(lambda fn: self.assertIs(fn, self.original))
        self.torch.get_default_device = device
        self.source.write_bytes(b'# different build\n')
        self.build(lambda fn: self.assertIs(fn, self.original))
        del self.model.__file__
        self.build(lambda fn: self.assertIs(fn, self.original))

    def parse(self, fn):
        self.assertIsNot(fn, self.original)
        transform = Record(apply=lambda tensor: [tuple(2 * v for v in row) for row in tensor.numpy()])
        self.result = fn(self.target, 3, transform, float)

    def test_sparse_rows_and_last_write(self):
        self.target.write_bytes(gzip.compress(b'2 1 2 3\n0 1e-2 -2 0\n2 3 2 1\n'))
        self.build(self.parse)
        self.assertEqual(self.result, [(.02, -4., 0.), (0., 0., 0.), (6., 4., 2.)])

    def test_bad_rows_propagate_and_restore(self):
        for row in (b'-1 1 2 3', b'3 1 2 3', b'1 2 3', b'1 2 3 4 5', b'0 bad 2 3'):
            self.target.write_bytes(gzip.compress(row))
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.build(self.parse)
