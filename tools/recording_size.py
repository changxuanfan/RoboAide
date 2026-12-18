"""Read-only recording inventory. Count real bytes and records without replay or pickle loading."""
import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from roboaide.harness import records


def inventory(folder, archive=False):
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f'Expected an unpacked run directory, got {folder}')
    sizes = collections.Counter()
    files = collections.Counter()
    lines = collections.Counter()
    motion = collections.Counter()
    frames = collections.Counter()
    packed = collections.Counter()
    for f in folder.rglob('*'):
        if f.is_symlink() or not f.is_file():
            continue
        name = f.name if f.parent == folder else 'workspace_other'
        if f.name.startswith('depth_') and f.suffix == '.npy':
            name = 'depth'
        elif f.suffix.lower() in {'.jpg', '.jpeg'}:
            name = 'jpeg'
        sizes[name] += f.stat().st_size
        files[name] += 1
        if name == 'depth' and archive:
            from roboaide.harness import depth_archive as codec
            data = f.read_bytes()
            camera = 'wrist' if 'wrist' in f.name else 'head' if 'head' in f.name else None
            if not camera:
                raise ValueError(f'Unknown camera {f.name}')
            for label, scale in [('lossless', 0), ('quantized', codec.UNITS_PER_M[camera])]:
                blob = codec.pack(data, scale)
                codec.verify(data, blob, scale)
                packed[label] += len(blob)
    if not files[records.MOTION] or not files[records.LOG]:
        raise ValueError('Missing motion or log')
    with (folder / records.MOTION).open('rb') as f:
        prev = 0
        for kind, payload, end in records._frames(f):
            label = ('header', 'key', 'delta')[kind]
            motion[label] += end - prev
            frames[label] += 1
            prev = end
        if not frames['header'] or prev != sizes[records.MOTION]:
            raise ValueError('Incomplete motion stream')
    with (folder / records.LOG).open('rb') as f:
        for raw in f:
            row = records._parse_line(raw[:-1]) if raw.endswith(b'\n') else None
            if row is None:
                raise ValueError('Incomplete log')
            lines[row['k']] += 1
    result = dict(files=sum(files.values()), bytes=sum(sizes.values()), file_counts=files,
                  file_bytes=sizes, log_rows=lines, motion_frames=frames, motion_bytes=motion)
    if packed:
        result['estimated_depth_payload_bytes'] = packed
    if files['contacts.jsonl']:
        from roboaide.harness.contact_events import review
        result['contacts'] = review(folder)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='+')
    parser.add_argument('--depth', action='store_true', help='also round-trip RAD1 in memory')
    args = parser.parse_args()
    print(json.dumps({str(d): inventory(d, args.depth) for d in args.directories}, indent=2))
