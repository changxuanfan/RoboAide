"""A reserved, local-only simulated rehearsal with source-qualified reset."""
from benchmark.home.practice_guard import Rehearsal as begin
from benchmark.home.practice_guard import begin_capture, prepare

__all__ = ['begin', 'begin_capture', 'prepare']
SCENE_STATE = 'x01'
SETUP = {'settle_s': .6}
EPISODES = 1
INITIAL = {}
