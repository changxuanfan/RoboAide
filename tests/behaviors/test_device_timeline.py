"""The native visual output must behave like a bound Timeline.record."""

from types import SimpleNamespace

from robocare.behaviors.core import Timeline, World


def _world():
    w = World.__new__(World)
    w.model, w.data = None, SimpleNamespace(time=1.0)
    w._writers_seen = {}
    w.timeline = Timeline()
    return w


def test_timeline_same_tick_and_restore():
    w = _world()
    put = w._writer0("emission", "lamp", "test", "lamp")
    ref = Timeline()
    for n, v in enumerate([0.0, 0.0, [1, 0.7, 0.4, 0.2], [1, 0.7, 0.4, 0.2], 0.0, 0.0, 1.0]):
        if n == 3:
            w.timeline.state = {}
            ref.state = {}
        w.data.time = 1.0 + (n // 4) * 0.01
        put(v)
        ref.record(w.data.time, "emission:lamp", v)
        assert w.timeline.events == ref.events
        assert w.timeline.state == ref.state
    assert w.timeline.at(1.0) == ref.at(1.0)


def test_timeline_custom_bound_method():
    w = _world()
    other = Timeline()
    w.timeline.record = other.record
    put = w._writer0("visible", "cup", "test", "cup")
    put(True)
    assert not w.timeline.events
    assert other.events == [(1.0, "visible:cup", True)]
    seen = []
    w.timeline.record = lambda *args: seen.append(args)
    w._writer0("text", "screen", "test", "display")("on")
    assert seen == [(1.0, "text:screen", "on")]
