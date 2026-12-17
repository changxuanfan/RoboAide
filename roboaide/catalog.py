"""Explore the public RoboAide requests without a simulator installation."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / 'benchmark'


def requests():
    """Load the 240 public requests and verify the original task files."""
    payload = (ROOT / 'requests.json').read_bytes()
    if hashlib.sha256(payload).hexdigest() != 'e5e792fe1f62c016502564db6f9a10064e99415554e6982cc800bc1f2fdcd957':
        raise ValueError('Public request index changed')
    rows = json.loads(payload)
    expected = {f'{p}{room:02}-{i:02}' for room in range(1, 7) for p, n in [('D', 30), ('X', 10)] for i in range(1, n + 1)}
    if len(rows) != 240 or {r['id'] for r in rows} != expected:
        raise ValueError('Expected one request for each of 240 services')
    assigned = Counter((r['robot'], r['id'][0]) for r in rows)
    if assigned != {(robot, p): n for robot in ('g1', 'tiago_dual', 'rby1a') for p, n in [('D', 60), ('X', 20)]}:
        raise ValueError('Unexpected robot assignment')
    if {r['id']: r['starts'] for r in rows if r['starts'] != 1} != {'D06-22': 2, 'X01-01': 2}:
        raise ValueError('Unexpected opening counts')
    found = set()
    for row in rows:
        key = row['id']
        scene = 'home' if key.startswith('X') else 's' + key[1:3]
        path = Path(row['file'])
        if (row['scene'] != scene or len(path.parts) != 4 or path.parts[:2] != (scene, 'tasks')
                or path.name != 'public.yaml' or '..' in path.parts or path in found):
            raise ValueError(f'Invalid task path: {key}')
        found.add(path)
        task = ROOT / path
        if task.resolve(strict=True) != task or hashlib.sha256(task.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError(f'Public request changed: {key}')
        if not row['instruction'].strip() or not row['opening'].strip():
            raise ValueError(f'Empty public request: {key}')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='Verify the public catalog and source-file hashes')
    mode.add_argument('--show', metavar='ID', help='Print a request and its opening, for example D02-10')
    mode.add_argument('--json', action='store_true', help='Print all requests in JSON format')
    args = parser.parse_args()
    rows = requests()
    if args.check:
        print('Verified 240 public requests: 180 single-room, 60 cross-room; 80 per robot. No simulation or grading.')
    elif args.show is not None:
        row = next((r for r in rows if r['id'] == args.show.upper()), None)
        if row is None:
            parser.error(f'Unknown request: {args.show}')
        print(f"{row['id']} | {row['scene']} | {row['robot']} | opening {row['ordinal'] + 1} of {row['starts']}\n\nOpening: {row['opening']}\n\nRequest: {row['instruction']}")
        if row.get('scene_brief'):
            print('\nScene:', row['scene_brief'])
        if row.get('house_rules'):
            print('\nHouse rules:')
            for rule in row['house_rules']:
                print('-', rule)
    elif args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        for row in rows:
            print(f"{row['id']}  {row['robot']:10}  {row['instruction']}")


if __name__ == '__main__':
    main()
