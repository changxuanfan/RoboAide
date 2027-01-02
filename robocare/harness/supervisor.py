"""Keep one CLI client and one simulator connected across recoverable exits."""

import errno
import os
import subprocess
import threading
import time
from contextlib import nullcontext

from . import lifetime, records
from .agent import model_tools
from .agent.models import event_text
from .agent.rpc import Closed, Timeout
from .agent.serialization import read_json
from .agent.stream import ClientStream, send_prompt

TOOL_END_WAIT_S = 60


class Supervisor:
    """One launch with shared retry accounting for either child process."""

    def __init__(
        self,
        run_dir,
        tool,
        binary,
        cwd,
        plog,
        sock,
        ws,
        session,
        *,
        paired,
        cleanup,
        connect,
        stop_child,
        launch,
        stop,
        max_resumes,
        delays,
    ):
        self.run_dir, self.tool, self.binary = run_dir, tool, binary
        self.cwd, self.plog, self.sock, self.ws = cwd, plog, sock, ws
        self.cleanup, self.connect, self.stop_child = cleanup, connect, stop_child
        self.launch, self.stop = launch, stop
        self.max_resumes, self.delays = max_resumes, delays
        self.resumes = 0
        self.turn_events = False
        self.offer = None
        self.sent_delivery = None
        self.prepared = False
        self.setup_error = None
        self.proc = self.reader = self.control = None
        self.stream = ClientStream(tool, session, self.note, paired=paired)

    def check_cancelled(self):
        if self.stop is not None and self.stop.is_set():
            raise InterruptedError("Batch interrupted")

    def finished(self):
        return os.path.exists(os.path.join(self.run_dir, records.RESULT))

    def note(self, what, **kw):
        try:
            reply = self.control.note(what, **kw)
            return not isinstance(reply, dict) or "rpc_error" not in reply
        except (Closed, Timeout, AttributeError):
            return False

    def keep_pending_session(self):
        # Registered first so both journal writers stop before this callback.
        session = self.stream.session
        if self.finished():
            return
        if session and session != self.stream.saved_session:
            records.append_note(self.run_dir, "model_session", id=session)
        if report := self.stream.report():
            # The reader can lose its control socket before the last usage event.
            records.append_note(self.run_dir, "usage_snapshot", seen=sorted(self.stream.seen), **report)

    def start(self):
        self.check_cancelled()
        if not self.prepared:
            try:
                self.tool.prepare(self.binary, self.cwd)
            except Exception as exc:
                if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT, errno.EROFS):
                    raise
                self.setup_error = f"{type(exc).__name__}: {exc}"[:500]
                return
            self.prepared = True
        self.check_cancelled()
        continuing = self.stream.session is not None
        # Queue for a launch slot before the first timed handshake.
        try:
            with self.launch() if not self.offer else nullcontext():
                started = self.start_ready(continuing)
            if started:
                self.note("model_continued" if self.offer else "model_running", continuing=continuing)
                self.offer = None
        except threading.BrokenBarrierError:
            return

    def start_ready(self, continuing):
        try:
            hello = self.control.hello()
        except (Closed, Timeout, AttributeError):
            return False
        self.check_cancelled()
        if hello.get("finished"):
            return False
        system, first = model_tools.opening_texts(hello)
        self.turn_events = hello.get("turn_events", False)
        if hello.get("awaiting_actions") and not self.offer:
            try:
                self.offer = self.control.turn_end()
            except (Closed, Timeout):
                return False
            if self.offer.get("finished"):
                return False
            if not self.offer.get("events"):
                self.setup_error = "Missing results for suspended turn"
                return False
        if self.offer:
            if not continuing:
                self.setup_error = "Missing session for asynchronous action results"
                return False
            first = event_text(self.offer)
        elif continuing:
            last = None
            for call in records.records(self.run_dir, "call"):
                if call.get("tool") != "<external>":
                    last = call
            first = model_tools.resume_text(last)
        cmd = self.tool.command(
            system, self.sock, self.ws, self.cwd, session_id=self.stream.session, resume=continuing, binary=self.binary
        )
        prompt = self.tool.stdin(first)
        with getattr(self.stop, "spawn_lock", nullcontext()):
            self.check_cancelled()
            self.proc = subprocess.Popen(
                lifetime.bound(cmd, group=True),
                cwd=self.cwd,
                env=self.tool.environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.plog,
                start_new_session=True,
            )
            threads = []
            self.cleanup.callback(self.stop_child, self.proc, threads)
        # Read the CLI preamble while sending the prompt to avoid pipe deadlock.
        self.stream.start_turn()
        self.reader = threading.Thread(target=self.stream.read, args=(self.proc,), daemon=True)
        self.reader.start()
        threads.append(self.reader)
        if self.offer:
            if not send_prompt(self.proc, prompt):
                self.setup_error = "Failed to send asynchronous action results"
                return False
            try:
                self.sent_delivery = self.offer["delivery"]
                self.control.acknowledge(self.sent_delivery)
                self.sent_delivery = None
            except (Closed, Timeout):
                # After a simulator restart the same client is still running.
                return False
        else:
            writer = threading.Thread(target=send_prompt, args=(self.proc, prompt), daemon=True)
            writer.start()
            threads.append(writer)
        return True

    def retry(self):
        if self.resumes >= self.max_resumes:
            return False
        delay = self.delays[min(self.resumes, len(self.delays) - 1)] if self.delays else 0
        end = time.monotonic() + delay
        while (remaining := end - time.monotonic()) > 0:
            self.check_cancelled()
            if self.finished():
                return False
            time.sleep(min(remaining, 0.2))
        if self.finished():
            return False
        self.resumes += 1
        return True

    def recover_server(self):
        records.append_note(self.run_dir, "crash", who="simulation", returncode=self.server.returncode)
        if self.server.returncode == os.EX_NOINPUT:
            raise records.RunModeError(
                "Missing Lumen opening. Check the scene pack revision and run ./robocare.sh prepare-lumen for the selected tasks."
            )
        if not self.retry():
            return "sim_crash"
        records.EpisodeRecords.rewind(self.run_dir)
        if self.control is not None:
            self.control.chan.close()
        self.server, self.control = self.connect(True)
        if self.control is None:
            return "sim_connect_timeout" if self.server.poll() is None else None
        if self.proc is None:
            self.start()
        else:
            # The surviving client may be waiting for a deduplicated reply.
            try:
                self.control.hello()
                if self.sent_delivery is not None:
                    self.control.acknowledge(self.sent_delivery)
                    self.sent_delivery = self.offer = None
                self.stream.save_session()
            except (Closed, Timeout):
                if self.server.poll() is None:
                    return "sim_handshake_failed"
        return None

    def client_exited(self):
        # The reader may still be waiting for a journal acknowledgement.
        self.reader.join(timeout=5)
        if self.reader.is_alive():
            return "model_tool_output_timeout"
        verdict = self.stream.verdict or {}
        if self.proc.returncode == 0 and verdict.get("ok"):
            try:
                if self.turn_events:
                    offer = self.control.turn_end()
                    if offer.get("finished"):
                        return None
                    if offer.get("events"):
                        if not self.stream.session:
                            return "model_session_missing"
                        self.offer = offer
                        self.proc = None
                        self.start()
                        return None
                self.control.bye("agent_stopped")
            except (Closed, Timeout):
                pass
            self.check_cancelled()
            try:
                self.server.wait(timeout=TOOL_END_WAIT_S)
            except subprocess.TimeoutExpired:
                return "sim_stop_timeout"
            return None
        self.note("model_paused", returncode=self.proc.returncode, detail=verdict.get("detail"))
        if not self.retry():
            return "model_tool_failed"
        self.proc = None
        self.start()
        return None

    def watch(self):
        while True:
            self.check_cancelled()
            if self.setup_error is not None:
                return "model_tool_setup_failed"
            if self.server.poll() is not None:
                if self.finished():
                    return None
                reason = self.recover_server()
            elif self.proc is None:
                return "model_tool_not_started"
            elif self.proc.poll() is not None:
                reason = self.client_exited()
            else:
                time.sleep(0.2)
                continue
            if reason:
                return reason

    def run(self, resume, manifest):
        self.cleanup.callback(self.keep_pending_session)
        self.server, self.control = self.connect(resume)
        if self.control is not None:
            self.start()
        reason = self.watch()
        _stop_clients(self.proc, self.reader, self.server, self.plog, self.run_dir)
        return _publish_session(
            self.run_dir,
            manifest,
            self.stream,
            self.tool,
            self.binary,
            self.cwd,
            self.resumes,
            self.setup_error,
            reason,
        )


def _stop_clients(proc, reader, server, plog, run_dir):
    if proc is not None and proc.poll() is None:
        if os.path.exists(os.path.join(run_dir, records.RESULT)):
            try:
                # A hard time limit may close the RPC socket mid-turn. The MCP
                # bridge waits for crash recovery and cannot finish that turn.
                # Preserve the normal grace period for a voluntary done call.
                reason = read_json(os.path.join(run_dir, records.RESULT)).get("reason")
                proc.wait(timeout=0 if reason == "timeout" else TOOL_END_WAIT_S)
            except subprocess.TimeoutExpired:
                pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    if reader is not None:
        reader.join(timeout=5)
    if server.poll() is None:
        server.kill()
        server.wait()
    plog.close()


def _publish_session(run_dir, manifest, stream, tool, binary, cwd, resumes, setup_error, give_up):
    session = stream.session
    if (
        session and tool.name != "codex" and not records.minimal(manifest)
    ):  # Codex resumes by ID; keep its transcript out of the episode.
        dst = os.path.join(run_dir, "model_session")
        os.makedirs(dst, exist_ok=True)
        names = tool.account_names(binary)  # Claude Code tells the model the account's e-mail address
        for f in tool.session_files(cwd, session):
            if os.path.isfile(f):
                with (
                    open(f, encoding="utf-8", errors="surrogateescape") as src,
                    open(
                        os.path.join(dst, os.path.basename(f)), "w", encoding="utf-8", errors="surrogateescape"
                    ) as out,
                ):
                    for line in src:
                        out.write(records.without_machine_names(line, names))
    if not os.path.exists(os.path.join(run_dir, records.RESULT)):
        if setup_error is not None:
            records.append_note(run_dir, "model_tool_setup_failed", error=setup_error)
        records.append_note(run_dir, "gave_up", why=give_up or "sim_crash", resumes=resumes)
        records.fold_process_log(run_dir)
        return dict(state="interrupted", terminated=give_up or "sim_crash", resumes=resumes)
    records.append_note(run_dir, "model_tool", tool=tool.name, session=session, resumes=resumes, **stream.report())
    records.finish(run_dir)
    return records.outcome(records.read_result(run_dir))
