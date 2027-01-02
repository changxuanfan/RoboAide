"""Minimal test assertions for the public visibility checks."""

import sys


class Check:
    def __init__(self, title):
        self.fail = 0
        print(f"== {title}")

    def ok(self, name, cond, detail=""):
        self.fail += 0 if cond else 1
        print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  [{str(detail)[:200]}]" if detail != "" else ""))
        return bool(cond)

    def raises(self, name, fn, exc, must_contain=()):
        try:
            fn()
        except exc as e:
            msg = str(e)
            return self.ok(name, all(s in msg for s in must_contain), msg.replace("\n", " ")[:220])
        return self.ok(name, False, "no error raised")

    def done(self):
        print(f"== {'all passed' if not self.fail else f'{self.fail} failed'}")
        sys.exit(1 if self.fail else 0)
