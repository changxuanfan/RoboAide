"""Public request/schema tests and a generic grading example. No scene or policy is run."""
import io
import json
import unittest
from collections import Counter
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from roboaide import catalog
from roboaide.harness import cli, grader


class PublicCatalog(unittest.TestCase):
    def test_catalog_matches_original_requests(self):
        records = catalog.requests()
        self.assertEqual(len(records), 240)
        self.assertEqual(Counter(r['scene'] for r in records), {'home': 60, **{f's0{i}': 30 for i in range(1, 7)}})
        for row in records:
            path = catalog.ROOT / row['file']
            public = yaml.safe_load(path.read_bytes())
            self.assertEqual(public, {k: v for k, v in row.items() if k not in {'id', 'robot', 'scene', 'file', 'sha256', 'ordinal', 'starts'}})

    def test_public_validation_does_not_read_evaluator_files(self):
        output = io.StringIO()
        with patch('roboaide.harness.task.Task', side_effect=AssertionError('unexpected evaluator read')), redirect_stdout(output):
            self.assertEqual(cli.main(['validate', 'services', '--public']), 0)
        self.assertEqual(output.getvalue().count('PASS  '), 240)

    def test_public_validation_is_not_deep_validation(self):
        with self.assertRaisesRegex(SystemExit, '--deep'):
            cli.main(['validate', 'services', '--public', '--deep'])

    def test_development_examples(self):
        from roboaide import examples

        rows = catalog.requests()
        self.assertEqual(sum(r['starts'] for r in rows), 242)
        self.assertEqual(sum(len(examples.check(r)) for r in rows), 741)

    def test_standalone_grader(self):
        # A made-up indicator, unrelated to the contents or answers of any service.
        signal = {'obs': {'key': 'example.indicator', 'value': True}}
        task = SimpleNamespace(grader_spec={'stages': [{'id': 'demo', 'success': signal}]})
        for lit in (False, True):
            case = {'done_at': 1, 'signals': [
                {'atom': signal, 'values': [[0, lit]]},
                {'atom': {'person_contact': {}}, 'values': [[0, False]]},
                {'atom': {'fast_near_person': {}}, 'values': [[0, False]]},
            ]}
            self.assertEqual(grader.run_case(task, case)['success'], lit)

    def test_json_index(self):
        raw = json.loads((catalog.ROOT / 'requests.json').read_bytes())
        self.assertEqual(len({r['file'] for r in raw}), len(raw))
        self.assertNotIn('grader', raw[0])


if __name__ == '__main__':
    unittest.main()
