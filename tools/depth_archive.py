"""Archive or restore a single depth NPY outside a run. See docs/depth-archive.md."""
import argparse
import hashlib
import io
import json
import struct
from pathlib import Path

import numpy as np
import zstandard as zstd

# Magic/version, units per metre (0 = exact NPY), height, width, NaN count, NaN mask digest.
HEADER = struct.Struct('<4sHIII32s')
MAGIC = b'RAD1'
UNITS_PER_M = {'head': 100, 'wrist': 1000}
SCALES = {0, *UNITS_PER_M.values()}
MAX_BYTES = 16 << 20
SHA = hashlib.sha256


def depth(data):
    """Read a bounded, non-pickled NPY; check the length before constructing any array."""
    f = io.BytesIO(data)
    version = np.lib.format.read_magic(f)
    reader = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}.get(version)
    if not reader or len(data) > MAX_BYTES:
        raise ValueError('Expected a depth NPY v1 or v2 up to 16 MiB')
    shape, fortran, dtype = reader(f)
    if len(shape) != 2 or min(shape) < 1 or dtype != np.dtype('<f4'):
        raise ValueError('Expected a 2D little-endian float32 array in metres')
    if len(data) != f.tell() + 4 * shape[0] * shape[1]:
        raise ValueError('Unexpected depth payload length')
    return np.frombuffer(data, dtype=dtype, offset=f.tell()).reshape(shape, order='F' if fortran else 'C')


def header(x, scale):
    invalid = np.isnan(x)
    return HEADER.pack(MAGIC, scale, *x.shape, int(invalid.sum()), SHA(np.packbits(invalid)).digest())


def pack(data, scale=0):
    x = depth(data)
    if scale not in SCALES:
        raise ValueError('Unsupported depth scale')
    # Zero is reserved for NaN. Never clip a valid pixel or turn infinity into a missing value.
    if scale and np.any((x < np.float32(1 / scale)) | (x > np.float32(65535 / scale))):
        scale = 0
    if scale:
        q = np.rint(np.where(np.isnan(x), 0, x).astype(np.float64) * scale).astype('<u2')
        words = np.diff(q, axis=1, prepend=np.zeros((len(q), 1), dtype='<u2')).astype('<u2')
    else:
        # Include the original NPY header and every NaN bit pattern in the reversible transform.
        words = np.frombuffer(data, dtype='<u4').copy()
        words[1:] ^= words[:-1]
    lanes = np.ascontiguousarray(words).view(np.uint8).reshape(-1, words.itemsize).T.copy().tobytes()
    blob = header(x, scale) + zstd.ZstdCompressor(level=3).compress(lanes)
    return blob + SHA(blob).digest()


def unpack(blob):
    if len(blob) < HEADER.size + 32 or SHA(blob[:-32]).digest() != blob[-32:]:
        raise ValueError('Depth archive checksum mismatch')
    magic, scale, h, w, _, _ = HEADER.unpack_from(blob)
    if magic != MAGIC or scale not in SCALES or not 0 < h * w <= MAX_BYTES // 4:
        raise ValueError('Invalid depth archive header')
    frame = blob[HEADER.size:-32]
    n = zstd.frame_content_size(frame)
    if not 0 < n <= MAX_BYTES or (scale and n != 2 * h * w) or (not scale and n % 4):
        raise ValueError('Unexpected depth frame length')
    lanes = zstd.ZstdDecompressor().decompress(frame, allow_extra_data=False)
    words = np.frombuffer(lanes, np.uint8).reshape(2 if scale else 4, -1).T.copy()
    if scale:
        q = np.cumsum(words.view('<u2').reshape(h, w), axis=1, dtype='<u2')
        x = np.where(q == 0, np.nan, q.astype(np.float64) / scale).astype('<f4')
        buf = io.BytesIO()
        np.save(buf, x, allow_pickle=False)
        data = buf.getvalue()
    else:
        data = np.bitwise_xor.accumulate(words.view('<u4').ravel(), dtype='<u4').tobytes()
        x = depth(data)
    if header(x, scale) != blob[:HEADER.size]:
        raise ValueError('Depth shape or NaN mask mismatch')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('action', choices=('pack', 'restore'))
    parser.add_argument('source', type=Path)
    parser.add_argument('destination', type=Path, help='New file; existing paths are never replaced')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--lossless', action='store_true', help='Preserve the entire NPY (default)')
    mode.add_argument('--quantize', action='store_true', help='Opt in to approximate depth for a known camera role')
    parser.add_argument('--role', help='head (10 mm) or wrist (1 mm); any other role stays lossless')
    args = parser.parse_args(argv)
    if args.action == 'restore' and (args.quantize or args.lossless or args.role):
        parser.error('Restore uses the scale stored in the archive')
    try:
        with args.source.open('rb') as f:
            raw = f.read(MAX_BYTES + (1 << 20) + 1)
        if len(raw) > MAX_BYTES + (1 << 20):
            raise ValueError('Input exceeds the archive size limit')
        if args.action == 'pack':
            scale = UNITS_PER_M.get(args.role, 0)
            blob = output = pack(raw, scale if args.quantize else 0)
        else:
            blob = raw
            output = unpack(blob)
        _, scale, h, w, invalid, _ = HEADER.unpack_from(blob)
        with args.destination.open('xb') as f:
            f.write(output)
    except (OSError, ValueError, EOFError, zstd.ZstdError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(lossless=not scale, spacing_mm=1000 / scale if scale else None, shape=[h, w],
                          nan_pixels=invalid, input_bytes=len(raw), output_bytes=len(output))))


if __name__ == '__main__':
    main()
