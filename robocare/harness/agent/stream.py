"""Client output and accounting shared by the two CLI adapters."""

from contextlib import closing


def send_prompt(process, prompt):
    try:
        with closing(process.stdin):
            process.stdin.write(prompt)
    except OSError:
        # A child may close its input early. Its status and output decide the result.
        return False
    return True


class ClientStream:
    """One episode, with at most one reader thread active across retries."""

    counters = ("input", "cached_input", "cache_write", "output")

    def __init__(self, tool, session, note, *, paired):
        self.tool = tool
        self.session = self.saved_session = session
        self.note = note
        self.paired = paired
        self.seen = set()
        self._turn_ids = set()
        self._active = self._complete = self._overlap = False
        self._reported = self._partial = False
        self.previous = dict.fromkeys((*self.counters, "requests"), 0)
        self.current = self.previous.copy()
        self.verdict = None

    def totals(self):
        return {k: n + self.current[k] for k, n in self.previous.items()}

    def restore(self, notes):
        """Recover counters and deduplication IDs before starting a new CLI."""
        for row in notes:
            kind = row["what"]
            if kind == "usage":
                request = row.get("request")
                if request is not None:
                    if request in self.seen:
                        continue
                    self.seen.add(request)
                for key in self.counters:
                    self.previous[key] += int(row.get(key) or 0)
                self.previous["requests"] += 1
                self._reported = True
                self._partial = not row.get("complete")
            elif kind == "usage_snapshot":
                self.previous.update({k: row["usage"][k] for k in self.previous})
                self._reported = True
                self._partial = not row["complete"]
                self.seen.update(row.get("seen", ()))
            elif kind in ("model_running", "model_continued"):
                self._partial = True
        self._complete = self._reported and not self._partial

    def report(self):
        if not self._reported:
            return {}
        return dict(usage=self.totals(), complete=self._complete and not self._partial)

    def start_turn(self):
        if self._active and not self._complete:
            self._partial = True
        self._active, self._complete, self._overlap = True, False, False
        self._turn_ids.clear()
        self.previous = self.totals()
        self.current = dict.fromkeys(self.previous, 0)
        self.verdict = None

    def save_session(self):
        # Retry after a simulator restart until the journal acknowledges the ID.
        current = self.session
        if current and current != self.saved_session and self.note("model_session", id=current, keep=True):
            self.saved_session = current

    def read(self, process):
        try:
            for raw in process.stdout:
                event = self.tool.parse(raw.decode("utf-8", "replace"))
                if event:
                    self.accept(event)
        except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
            self.verdict = dict(event="end", ok=False, detail={"reason": "invalid model event"})
        finally:
            if hasattr(process.stdout, "close"):
                process.stdout.close()

    def accept(self, event):
        kind = event["event"]
        if kind == "session":
            self.session = event["id"]
            self.save_session()
        elif kind == "usage":
            self._usage(event)
        elif kind == "waited":
            # This affects diagnostics only. All retries count toward wall time.
            what = "model_retry_charged" if self.paired else "model_waited"
            self.note(what, seconds=event["seconds"], why=event.get("why"))
        if kind == "end" or event.get("end"):
            self.verdict = event if kind == "end" else dict(event="end", ok=True, detail={})
            if event.get("totals"):
                # Some resumed clients replay prior request IDs. Their terminal
                # aggregate cannot safely replace the deduplicated deltas.
                if not self._overlap:
                    self.current.update({k: int(event["totals"].get(k) or 0) for k in self.counters})
                    self._reported = self._complete = True
                if report := self.report():
                    self.note("usage_snapshot", keep=True, **report)

    def _usage(self, event):
        request = event.get("request")
        if request is not None:
            if request in self.seen:
                if request not in self._turn_ids:
                    self._overlap = True
                return
            self.seen.add(request)
            self._turn_ids.add(request)
        for key in self.counters:
            self.current[key] += int(event.get(key) or 0)
        self.current["requests"] += 1
        self._reported = self._active = True
        self._complete = bool(event.get("end"))
        self.note(
            "usage",
            keep=True,
            complete=self._complete and not self._partial,
            **{k: v for k, v in event.items() if k not in ("event", "end")},
        )
