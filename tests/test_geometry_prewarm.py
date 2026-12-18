"""Test HOME scheduling and pipe lifetime without running Anny, torch or a scene."""
import subprocess
import threading
import time
from unittest import TestCase
from unittest.mock import patch

from benchmark.home import build, people, shell
from roboaide.resident import body_model as bm

ECHO = '''import pickle, struct, sys
print('boot', file=sys.stderr)
while h := sys.stdin.buffer.read(8):
    kw = pickle.loads(sys.stdin.buffer.read(struct.unpack('<Q', h)[0]))
    b = pickle.dumps(({'bone_labels': kw}, {}))
    sys.stdout.buffer.write(struct.pack('<Q', len(b)) + b)
    sys.stdout.buffer.flush()
'''
HANG = 'import time; time.sleep(30)'
EXIT = "import sys; sys.exit('bad geometry')"
SHORT = "import sys; sys.stdout.buffer.write(b'ab')"
DUMMIES = (ECHO, HANG, EXIT, SHORT)


class GeometryPrewarm(TestCase):
    def setUp(self):
        self.enterContext(patch.object(bm, '_ANNY_CHILD', ECHO))
        self.enterContext(patch.object(bm, '_session', 0))
        self.enterContext(patch.object(bm, '_child', None))
        self.procs = []
        popen = subprocess.Popen

        def spawn(cmd, **kwargs):
            self.assertIn(cmd[2], DUMMIES)
            self.assertEqual(tuple(cmd[3:]), bm._STATIC)
            proc = popen(cmd, **kwargs)
            self.procs.append(proc)
            return proc

        self.enterContext(patch.object(subprocess, 'Popen', side_effect=spawn))

    def tearDown(self):
        self.assertEqual((bm._session, bm._child), (0, None))
        for p in self.procs:
            self.assertIsNotNone(p.returncode)
            self.assertTrue(all(f.closed for f in (p.stdin, p.stdout, p.stderr)))

    def test_one_owner_and_no_dummy_requests(self):
        arrays = bm._AnnyArrays()
        self.assertFalse(bm.prewarm_anny())
        with bm.anny_session():
            with bm.anny_session():
                self.assertFalse(bm.prewarm_anny())
            self.assertTrue(bm.prewarm_anny())
            c = bm._child
            self.assertFalse(bm.prewarm_anny())
            with bm.anny_session():
                self.assertFalse(bm.prewarm_anny())
                arrays({'age': .8})
                self.assertEqual(arrays.bone_labels, {'age': .8})
            self.assertIs(bm._child, c)
            arrays({'age': .1})
            self.assertEqual(arrays.bone_labels, {'age': .1})
            self.assertFalse(c._prewarming)
        self.assertFalse(c.t.is_alive())
        with bm.anny_session():
            arrays({'age': .3})
            self.assertFalse(bm.prewarm_anny())
        self.assertEqual(len(self.procs), 2)

    def test_failure_and_next_session(self):
        for script, message in ((EXIT, 'bad geometry'), (SHORT, 'closed its pipe|exited with')):
            with self.subTest(script=script), patch.object(bm, '_ANNY_CHILD', script):
                with self.assertRaisesRegex(RuntimeError, message), bm.anny_session():
                    self.assertTrue(bm.prewarm_anny())
                    bm._AnnyArrays()({})
                self.assertIsNone(bm._child)
        with bm.anny_session():
            self.assertTrue(bm.prewarm_anny())
            self.assertEqual(bm._AnnyArrays()({}), {})

    def test_host_work_and_normal_shutdown_have_no_deadline(self):
        with patch.object(bm, '_ANNY_TIMEOUT_S', .2):
            for early in (False, True):
                with bm.anny_session():
                    if early:
                        bm.prewarm_anny()
                        time.sleep(.24)  # time spent building rooms before any request
                    bm._AnnyArrays()({'age': .8})
                    proc = bm._child.p
                    wait = self.enterContext(patch.object(proc, 'wait', wraps=proc.wait))
                wait.assert_called_once_with()
                self.assertEqual(proc.returncode, 0)

    def test_shutdown_after_a_reply_and_lazy_error_are_normal(self):
        for early in (False, True):
            with self.assertRaisesRegex(ValueError, 'later error'), bm.anny_session():
                if early:
                    bm.prewarm_anny()
                bm._AnnyArrays()({})
                proc = bm._child.p
                wait = self.enterContext(patch.object(proc, 'wait', wraps=proc.wait))
                raise ValueError('later error')
            wait.assert_called_once_with()
            self.assertEqual(proc.returncode, 0)

    def test_deadline_and_failure_before_request(self):
        with patch.object(bm, '_ANNY_CHILD', HANG), patch.object(bm, '_ANNY_TIMEOUT_S', .15):
            with self.assertRaisesRegex(RuntimeError, 'timed out'), bm.anny_session():
                bm.prewarm_anny()
                bm._AnnyArrays()({})
            with self.assertRaisesRegex(ValueError, 'bad room'), bm.anny_session():
                bm.prewarm_anny()
                raise ValueError('bad room')
            self.assertLess(self.procs[-1].returncode, 0)

    def test_drain_start_failure(self):
        with patch.object(threading.Thread, 'start', side_effect=RuntimeError('no thread')):
            with self.assertRaisesRegex(RuntimeError, 'no thread'), bm.anny_session():
                bm.prewarm_anny()

    def test_home_order_and_lazy_paths(self):
        events = []

        def room(*args, **kwargs):
            events.append(('room', len(self.procs)))
            return {'scene': dict.fromkeys(('assets', 'world', 'equality', 'actuator', 'contact'), '')}

        def cast(plan):
            events.append(('cast', len(self.procs)))
            if plan:
                bm._AnnyArrays()({'age': .8})
            return [('old_person', 'resident')] if plan else []

        def walls(*args, **kwargs):
            events.append(('shell', len(self.procs)))
            return {'rows': []}

        self.enterContext(patch.object(build.RM, 'PLAN_CUT', None))
        self.enterContext(patch.object(build.RM, 'local', room))
        self.enterContext(patch.object(build, 'load_home', return_value={}))
        self.enterContext(patch.object(build, '_room_selfcollide', return_value=[]))
        self.enterContext(patch.object(build, 'cameras', return_value=[]))
        self.enterContext(patch.object(shell, 'build', walls))
        self.enterContext(patch.object(people, 'humans', cast))
        self.enterContext(patch.object(people, 'extra_equality', return_value=''))
        spec = self.enterContext(patch.object(build, 'scene_spec', side_effect=ValueError('stop before spec')))
        for plan, opt, order, n in (({}, True, ['cast', 'room', 'shell'], 0),
                                    ({'old_person': 's01/armchair'}, True, ['room', 'shell', 'cast'], 1),
                                    ({'old_person': 's01/armchair'}, False, ['cast', 'room', 'shell'], 2)):
            events.clear()
            with self.assertRaisesRegex(ValueError, 'stop before spec'), bm.anny_session():
                build.build(people=plan, humans=('prior',), _prewarm_cast=opt)
            self.assertEqual([name for name, count in events], order)
            self.assertEqual(dict(events)['room'], n)
            self.assertEqual(len(self.procs), n)
            self.assertEqual(spec.call_args.args[1], ['prior', 'resident'] if plan else ['prior'])
