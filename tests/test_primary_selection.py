"""Opt-in catalog plans, without a simulator, controller or model call."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from roboaide import catalog
from roboaide.harness import config
from roboaide.harness.task import find_tasks

ROBOTS = ('stretch3', 'tiago_dual', 'rby1a', 'g1')


def folders(scene):
    return [Path(d).name for d in find_tasks(catalog.ROOT / scene / 'tasks')]


def request(scene):
    return dict(name=f'pilot-{scene}', scene=scene, select=dict(tasks='primary', models=['first']),
                models={key: dict(harness='codex', model='unused') for key in ('first', 'second')},
                dev=dict(profile='standard'))


class PrimarySelection(unittest.TestCase):
    def test_one_assigned_robot_and_opening_per_request(self):
        rows = catalog.requests()
        plans = []
        for scene in ('home', 's01', 's02', 's03', 's04', 's05', 's06'):
            cfg = config.validate(request(scene), folders(scene), ROBOTS)
            eps = config.episodes(cfg)
            self.assertIs(cfg['formal'], False)
            self.assertEqual(len(eps), 60 if scene == 'home' else 30)
            self.assertEqual(set(cfg['select']['robots']), {e['robot'] for e in eps})
            self.assertCountEqual(eps, [dict(task=Path(r['file']).parent.name, robot=r['robot'], model='first',
                                            episode=r['ordinal']) for r in rows if r['scene'] == scene])
            plans.extend(eps)
        self.assertEqual(len(plans), 240)
        self.assertEqual(len({config.episode_name(e) for e in plans}), 240)
        self.assertEqual(Counter(e['robot'] for e in plans), dict(g1=80, tiago_dual=80, rby1a=80))
        self.assertEqual(Counter(r['id'][0] for r in rows), {'D': 180, 'X': 60})
        self.assertEqual({e['task'] for e in plans if e['episode']}, {'pass-the-pacifier', 'x01-01'})
        names = {config.episode_name(e) for e in plans}
        self.assertIn('d02-06__tiago_dual__first__00', names)
        self.assertIn('pass-the-pacifier__g1__first__01', names)
        self.assertIn('x01-01__tiago_dual__first__01', names)
        self.assertTrue({'file-parcel-notice', 'find-helicopter', 'pass-the-pacifier', 'clear-trolley-and-park'}
                        <= {e['task'] for e in plans})

    def test_chosen_models_and_frozen_continuation(self):
        raw = request('home')
        raw['select']['models'] = ['second', 'first']
        cfg = config.validate(raw, folders('home'), ROBOTS)
        eps = config.episodes(cfg)
        self.assertEqual(Counter(e['model'] for e in eps), dict(first=60, second=60))
        self.assertEqual([e['model'] for e in eps if e['task'] == 'x01-01'], ['second', 'first'])
        self.assertIn('60 primary requests (assigned robot and opening) x 2 models = 120 episodes', config.plan_text(cfg))
        with tempfile.TemporaryDirectory() as tmp:
            config.freeze(cfg, tmp, release='example')
            with patch.object(catalog, 'requests', side_effect=AssertionError('do not reselect frozen rows')):
                saved = config.load_frozen(tmp)
                self.assertEqual(config.episodes(saved), eps)
            resumed = config.freeze(config.with_machine(cfg, {'parallel': 2}), tmp, release='example')
            self.assertEqual(config.episodes(resumed), eps)
            next(row for row in cfg['select']['primary'] if row['task'] == 'x01-01')['episode'] = 0
            with self.assertRaisesRegex(config.ConfigError, 'frozen'):
                config.freeze(cfg, tmp, release='example')

    def test_invalid_or_incomplete_primary_never_expands(self):
        known = folders('s02')
        raw = request('s02')
        for override in ({'robots': 'all'}, {'robots': ['tiago_dual']}, {'episodes': 1}, {'episodes': 2},
                         {'primary': []}, {'models': ['first', 'first']}):
            with self.subTest(override=override), self.assertRaises(config.ConfigError):
                config.validate(dict(raw, select=raw['select'] | override), known, ROBOTS)
        for dev in ({}, {'robot': 'standin'}, {'robot': 'g1'}):
            with self.subTest(dev=dev), self.assertRaises(config.ConfigError):
                config.validate(dict(raw, dev=dev), known, ROBOTS)
        with self.assertRaises(config.ConfigError):
            config.validate(raw, known[1:], ROBOTS)
        with self.assertRaises(config.ConfigError):
            config.validate(raw, known, ['g1'])
        with patch.object(catalog, 'requests', side_effect=ValueError('bad catalog')), self.assertRaises(config.ConfigError):
            config.validate(raw, known, ROBOTS)
        with self.assertRaises(config.ConfigError):
            config.validate(request('s06'), [*folders('s06'), 'd06-22'], ROBOTS)
        rows = catalog.requests()
        row = next(r for r in rows if r['id'] == 'D02-06')
        for ordinal in (-1, 1, False):
            row['ordinal'] = ordinal
            with patch.object(catalog, 'requests', return_value=rows), self.assertRaisesRegex(config.ConfigError, 'opening'):
                config.validate(raw, known, ROBOTS)

    def test_legacy_selection_does_not_consult_catalog(self):
        raw = request('s02')
        raw['select'] = dict(tasks='services', robots=['g1', 'tiago_dual'], models=['first'], episodes=2)
        with patch.object(catalog, 'requests', side_effect=AssertionError('legacy selection')):
            cfg = config.validate(raw, folders('s02'), ROBOTS)
            self.assertNotIn('primary', cfg['select'])
            self.assertEqual(len(config.episodes(cfg)), 120)
            self.assertIn('30 tasks x 2 robots x 1 models x 2 episodes = 120 episodes', config.plan_text(cfg))
