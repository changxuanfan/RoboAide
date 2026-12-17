"""Run authored grading examples, without constructing a scene, calling a model or estimating policy performance."""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import yaml

from .catalog import ROOT, requests
from .harness import grader, task
from .harness.agent.schema import validate


@dataclass
class Example:
    grader_spec: dict
    trace: dict

    def synthetic(self):
        return self.trace


def load(row):
    """Check record structure and policy payload. Scene bindings still require full validation."""
    folder = ROOT / Path(row['file']).parent
    public = validate(yaml.safe_load((folder / task.PUBLIC_FILE).read_bytes()), task.PUBLIC_SCHEMA, 'public')
    private = yaml.safe_load((folder / task.PRIVATE_FILE).read_bytes())
    synthetic = yaml.safe_load((folder / task.SYNTHETIC_FILE).read_bytes())
    if set(private) != {'meta', *task.PRIVATE_SECTIONS}:
        raise ValueError('Unexpected evaluator sections')
    meta = validate(private['meta'], task.META_SCHEMA, 'meta')
    for name, schema in task.PRIVATE_SECTIONS.items():
        section = validate(private[name], schema, name)
        if not section['canary'].startswith(task.CANARY_PREFIX):
            raise ValueError('Missing evaluator marker')
    if not synthetic['canary'].startswith(task.CANARY_PREFIX) or not synthetic['cases']:
        raise ValueError('Missing example fixtures')
    if meta['split'] != 'dev' or meta['scene'] != row['scene'] or meta['scene_options']['robot'] != row['robot']:
        raise ValueError('Unexpected development assignment')
    if meta['id'] != f"{row['scene']}-{folder.name}" or task.DEVELOPMENT[row['scene']].get(folder.name) != row['id']:
        raise ValueError('Task identity mismatch')
    if private['randomization']['episodes'] != row['starts'] or row['ordinal'] + 1 != row['starts']:
        raise ValueError('Opening selection mismatch')
    if private['role_card']['goal'] != public['instruction']:
        raise ValueError('Request mismatch')
    if 'manual' in public:
        raise ValueError('Unexpected additional manual in this selection')
    payload = task.Task.public_payload(SimpleNamespace(public=public, manual=''))
    text = json.dumps(payload, ensure_ascii=False)
    if set(payload) != {'instruction', 'opening', 'scene_brief', 'house_rules', 'manual', 'tool_profile'}:
        raise ValueError('Unexpected model-facing fields')
    if any(k in text for k in (folder.name, meta['id'], task.CANARY_PREFIX, 'task_id', 'task_class')):
        raise ValueError('Unexpected model-facing metadata')
    return Example(private['grader'], synthetic)


def check(row):
    example = load(row)
    results = grader.check_task(example)
    if len(results) != len(example.trace['cases']) or any(not passed for _, passed, _ in results):
        raise ValueError(f"Grading mismatch in {row['id']}")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('request', nargs='?', help='One request ID, e.g. D02-10; default: all 240')
    parser.add_argument('--verbose', action='store_true', help='Report the example count for each service')
    args = parser.parse_args()
    rows = requests()
    if args.request is not None:
        rows = [r for r in rows if r['id'] == args.request.upper()]
        if not rows:
            parser.error('Unknown request')
    count = starts = 0
    for row in rows:
        size = len(check(row))
        starts += row['starts']
        count += size
        if args.verbose:
            print(f"{row['id']}: {size} matched")
    if args.request is None and (count, starts) != (741, 242):
        raise ValueError('Unexpected fixture or opening count')
    print(f"{count} authored examples matched. Services: {len(rows)}. Declared starts: {starts}.")
    print('This is a grading-logic check, not scene validation or robot performance.')


if __name__ == '__main__':
    main()
