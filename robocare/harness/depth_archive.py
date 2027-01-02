"""RAD1 depth arrays. Import this module only when explicitly archiving or restoring."""

import hashlib
import io
import struct

import numpy as np
import zstandard as zstd

# Magic/version, units per metre (0 = exact NPY), height, width, NaN count, NaN mask digest.
HEADER = struct.Struct("<4sHIII32s")
MAGIC = b"RAD1"
UNITS_PER_M = {"head": 100, "wrist": 1000}
SCALES = {0, *UNITS_PER_M.values()}
MAX_BYTES = 16 << 20
SHA = hashlib.sha256


def depth(data):
    """Read a bounded, non-pickled NPY; check the length before constructing any array."""
    f = io.BytesIO(data)
    version = np.lib.format.read_magic(f)
    reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(version)
    if not reader or len(data) > MAX_BYTES:
        raise ValueError("Expected a depth NPY v1 or v2 up to 16 MiB")
    shape, fortran, dtype = reader(f)
    if len(shape) != 2 or min(shape) < 1 or dtype != np.dtype("<f4"):
        raise ValueError("Expected a 2D little-endian float32 array in metres")
    if len(data) != f.tell() + 4 * shape[0] * shape[1]:
        raise ValueError("Unexpected depth payload length")
    return np.frombuffer(data, dtype=dtype, offset=f.tell()).reshape(shape, order="F" if fortran else "C")


def header(x, scale):
    invalid = np.isnan(x)
    return HEADER.pack(MAGIC, scale, *x.shape, int(invalid.sum()), SHA(np.packbits(invalid)).digest())


def _scale(x, scale):
    if type(scale) is not int or scale not in SCALES:
        raise ValueError("Unsupported depth scale")
    # Zero is reserved for NaN. Never clip a valid pixel or turn infinity into a missing value.
    if scale and np.any((x < np.float32(1 / scale)) | (x > np.float32(65535 / scale))):
        return 0
    return scale


def pack(data, scale=0):
    x = depth(data)
    scale = _scale(x, scale)
    if scale:
        # Scale in binary64 before nearest-even rounding. Work only on
        # private arrays, including for Fortran-order and read-only NPYs.
        scaled = np.multiply(x, scale, dtype=np.float64, order="C")
        np.rint(scaled, out=scaled)
        scaled[np.isnan(scaled)] = 0
        q = scaled.astype("<u2")
        del scaled
        words = np.empty_like(q)
        words[:, 0] = q[:, 0]
        np.subtract(q[:, 1:], q[:, :-1], out=words[:, 1:])
    else:
        # Include the original NPY header and every NaN bit pattern in the reversible transform.
        words = np.frombuffer(data, dtype="<u4").copy()
        words[1:] ^= words[:-1]
    lanes = np.ascontiguousarray(words).view(np.uint8).reshape(-1, words.itemsize).T.copy()
    blob = header(x, scale) + zstd.ZstdCompressor(level=3).compress(lanes)
    return blob + SHA(blob).digest()


def unpack(blob):
    if len(blob) < HEADER.size + 32 or SHA(memoryview(blob)[:-32]).digest() != blob[-32:]:
        raise ValueError("Depth archive checksum mismatch")
    magic, scale, h, w, _, _ = HEADER.unpack_from(blob)
    if magic != MAGIC or scale not in SCALES or not 0 < h * w <= MAX_BYTES // 4:
        raise ValueError("Invalid depth archive header")
    frame = memoryview(blob)[HEADER.size : -32]
    n = zstd.frame_content_size(frame)
    if not 0 < n <= MAX_BYTES or (scale and n != 2 * h * w) or (not scale and n % 4):
        raise ValueError("Unexpected depth frame length")
    lanes = zstd.ZstdDecompressor().decompress(frame, allow_extra_data=False)
    words = np.frombuffer(lanes, np.uint8).reshape(2 if scale else 4, -1).T.copy()
    if scale:
        q = words.view("<u2").reshape(h, w)
        np.cumsum(q, axis=1, dtype="<u2", out=q)
        x = np.divide(q, scale, dtype="<f4")
        x[q == 0] = np.nan
        buf = io.BytesIO()
        np.save(buf, x, allow_pickle=False)
        data = buf.getvalue()
    else:
        data = np.bitwise_xor.accumulate(words.view("<u4").ravel(), dtype="<u4").tobytes()
        x = depth(data)
    if header(x, scale) != blob[: HEADER.size]:
        raise ValueError("Depth shape or NaN mask mismatch")
    return data


def verify(data, blob, scale):
    """Check an archive against its source NPY and requested units per metre. Return the actual scale."""
    x = depth(data)
    actual = _scale(x, scale)
    restored = unpack(blob)
    if header(x, actual) != blob[: HEADER.size]:
        raise ValueError("Depth archive scale, shape or NaN mask differs from source")
    if actual == 0:
        if restored != data:
            raise ValueError("Lossless depth archive differs from source bytes")
    else:
        # Compare nearest-even codes, not a tolerance that could admit an adjacent bin at a tie.
        y = depth(restored)
        expected = np.rint(x.astype(np.float64) * actual)
        observed = np.rint(y.astype(np.float64) * actual)
        if not np.array_equal(expected, observed, equal_nan=True):
            raise ValueError("Depth archive does not contain the nearest codes")
    return actual
