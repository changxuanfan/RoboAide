"""Running a model through its own command-line tool: Claude Code (`claude -p`) or Codex (`codex exec`).

The tool runs its own agent loop, keeps its own session file and manages its own prompt cache. We give it three things and nothing
else: the text of the task, one MCP server with the robot's tools (agent/tool_server.py), and an empty working directory. Its
built-in tools (shell, file editing, web search, sub-agents) are switched off. We never write into the CLI's session files. The runner may copy
Claude Code session files into `model_session/`; it does not copy Codex session files.

Each tool is described by a small class with the same methods:
    prepare(binary, folder)   whatever must exist before the first start (Codex: a model catalog without sub-agents)
    command(...)   the argument list of a fresh run or of a run that continues a session
    environment()  the environment variables the process gets
    stdin(text)    what is written to its standard input (the user message)
    parse(line)    one line of its output stream -> None or an event dict:
                       {"event": "session", "id": ...}
                       {"event": "usage", "input": n, "cached_input": n, "cache_write": n, "output": n}      one model request or turn
                       {"event": "waited", "seconds": x}                                                      a retry wait reported by the tool
                       {"event": "end", "ok": bool, "detail": ..., "totals": {...}}                           the tool's own verdict; totals,
                                                                                when given, are the token counts of the whole run of the process
    session_files(cwd, session_id)   locate session files; the runner only calls this for Claude Code

The Codex launch path was exercised with CLI 0.178.0 and gpt-6.3-astra. Earlier integration tests used Claude Code
2.1.316, 2.1.332 and 2.1.333. Two details affect the adapters.
  - Claude Code's stream reports a request's output tokens as they stood when the response began; the final `result` line has the
    true totals, which is why the runner waits for it.
  - Codex gives current models one built-in tool, `exec` (JavaScript in a sandbox that has no file system, no network and no process
    access), and the model calls the robot's tools from inside it. That is how those models use any tool in Codex, so it stays on.
    Sub-agent tools are offered whenever the model's catalog entry asks for them, whatever the feature flags say: see Codex.prepare.
"""
import glob
import json
import os
import sys

from .rpc import TOOL_TIMEOUT_S

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SERVER_NAME = "robot"
KEEP_ENV = ("PATH", "LANG", "LC_ALL", "USER", "LOGNAME", "TERM", "TZ", "SSL_CERT_FILE", "SSL_CERT_DIR", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")


def _model_home(home, key):
    # Personal login can use a custom path. Resolve before changing to the neutral directory.
    path = home or os.environ.get(key)
    return os.path.abspath(path) if path else None


def bridge_command(socket_path, workspace, python=None):
    """The command with which a model tool starts the robot's MCP server. -I: no PYTHON* variables, no user site, no current folder."""
    boot = ("import os, sys; os.environ.pop('CODEX_HOME', None); os.environ.pop('CLAUDE_CONFIG_DIR', None); "
            "sys.path.insert(0, %r); from roboaide.harness.agent import tool_server; sys.exit(tool_server.main())" % ROOT)
    return [python or sys.executable, "-I", "-B", "-c", boot, "--socket", socket_path, "--workspace", workspace]


def opening_texts(hello):
    """(system text, first user message) for a model tool, from the simulation's opening message. The same texts the plain
    tool-calling loop uses (agent/models.py)."""
    from .models import _cameras_text
    from .util import text as prompt
    task = hello["task"]
    none = prompt("agent/none")
    lineup = any(t.get("name") == "robot" for t in hello.get("tools", []))       # the four robots have one tool named robot; the test stand-in has skills
    system = prompt("system" if lineup else "system_standin", opening=task["opening"], rules="\n".join("- " + r for r in task.get("house_rules", [])) or none,
                    manual=task.get("manual") or none, scene=task.get("scene_brief") or none, cameras=_cameras_text(task.get("cameras")))
    first = prompt("agent/instruction", instruction=task["instruction"]) if task.get("instruction") else prompt("agent/no_instruction")
    first += "\n" + prompt("agent/budget", hours=f"{task['budget']['time_s'] / 3600:g}")
    return system, first


def resume_text(last_call):
    """What a model is told when its session continues after an interruption. `last_call`: the last finished call's record."""
    from .util import text as prompt
    if not last_call:
        return prompt("agent/resumed")
    return prompt("agent/resumed") + "\n" + prompt("agent/resumed_last_call", tool=last_call["tool"], args=json.dumps(last_call["args"], ensure_ascii=False),
                                                   response=json.dumps(last_call["response"], ensure_ascii=False))


class ClaudeCode:
    name = "claude_code"

    def __init__(self, spec, home=None):
        self.isolated = bool(home)
        self.spec, self.home = spec, _model_home(home, "CLAUDE_CONFIG_DIR")

    def command(self, system, socket_path, workspace, cwd, session_id=None, resume=False, binary="claude"):
        """socket_path None: no robot server at all (probe())."""
        mcp = dict(mcpServers={} if socket_path is None else
                   {SERVER_NAME: dict(type="stdio", command=(c := bridge_command(socket_path, workspace))[0], args=c[1:])})
        # --restricted: the documented mode for evaluation harnesses (no command-running tools, only managed settings and what the
        # flags pass). --tools "": no built-in tools at all. --permission-mode dontAsk: whatever is not allow-listed is refused
        # without a prompt. On a resume the tool does not restore these flags by itself, so they are passed every time.
        cmd = [binary, "-p", "--model", self.spec["model"], "--restricted", "--tools", "", "--strict-mcp-config", "--mcp-config", json.dumps(mcp),
               "--allowedTools", f"mcp__{SERVER_NAME}__*", "--permission-mode", "dontAsk", "--disable-slash-commands",
               "--input-format", "stream-json", "--output-format", "stream-json", "--verbose"]
        if self.spec.get("effort"):
            cmd += ["--effort", str(self.spec["effort"])]
        if resume:
            cmd += ["--resume", session_id]
        else:
            cmd += ["--system-prompt", system] + (["--session-id", session_id] if session_id else [])
        return cmd

    def environment(self):
        # A key in the environment would silently take precedence over the subscription login and be billed: it is passed only when
        # the model entry names it (api_key_env).
        keys = () if self.isolated else ("CLAUDE_CODE_OAUTH_TOKEN",)
        if self.spec.get("api_key_env"):
            keys += (self.spec["api_key_env"],)
        env = {k: os.environ[k] for k in KEEP_ENV + ("HOME", "XDG_CONFIG_HOME") + keys if k in os.environ}
        # Tool calls may run long and return images: no idle timeout, a generous call timeout, and an output limit above the size
        # of a few images (over the limit a result is written to a file instead of being shown to the model).
        env.update(MCP_TOOL_TIMEOUT=str(TOOL_TIMEOUT_S * 1000), CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT="0", MCP_TIMEOUT="60000", MAX_MCP_OUTPUT_TOKENS="1000000",
                   DISABLE_AUTOUPDATER="1", CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1")
        if self.home:
            env["CLAUDE_CONFIG_DIR"] = self.home
        return env

    def prepare(self, binary, folder):
        pass

    def stdin(self, text):
        return (json.dumps(dict(type="user", message=dict(role="user", content=[dict(type="text", text=text)])), ensure_ascii=False) + "\n").encode()

    def parse(self, line):
        try:
            d = json.loads(line)
        except ValueError:
            return None
        if not isinstance(d, dict):
            return None
        t = d.get("type")
        if t == "system" and d.get("subtype") == "init" and d.get("session_id"):
            return dict(event="session", id=d["session_id"], model=d.get("model"))
        if t == "system" and d.get("subtype") == "api_retry":          # the model service refused or was down: that wait is not the model's time
            return dict(event="waited", seconds=float(d.get("retry_delay_ms") or 0) / 1000.0, why=d.get("error"))
        if t == "assistant":
            u = (d.get("message") or {}).get("usage") or {}
            if u:
                return dict(event="usage", input=u.get("input_tokens", 0), cached_input=u.get("cache_read_input_tokens", 0),
                            cache_write=u.get("cache_creation_input_tokens", 0), output=u.get("output_tokens", 0), request=(d.get("message") or {}).get("id"))
        if t == "result":
            u = d.get("usage") or {}
            totals = dict(input=u.get("input_tokens", 0), cached_input=u.get("cache_read_input_tokens", 0), cache_write=u.get("cache_creation_input_tokens", 0),
                          output=u.get("output_tokens", 0)) if u else None
            return dict(event="end", ok=not d.get("is_error"), totals=totals,
                        detail=dict(subtype=d.get("subtype"), turns=d.get("num_turns"), cost_usd=d.get("total_cost_usd"), api_ms=d.get("duration_api_ms"),
                                    session=d.get("session_id")))
        return None

    def account_names(self, binary="claude"):
        """What identifies the account this tool is logged in with (e-mail address, organisation): Claude Code puts the address into
        what the model reads, so it is in the session file; the copy kept with an episode has these replaced."""
        import subprocess
        try:
            r = subprocess.run([binary, "auth", "status"], env=self.environment(), capture_output=True, text=True, timeout=60)
            status = json.loads(r.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return []
        return [str(status[k]) for k in ("email", "orgName", "orgId") if status.get(k)] if isinstance(status, dict) else []

    def session_files(self, cwd, session_id):
        home = self.home or os.path.join(os.path.expanduser("~"), ".claude")
        found = set()
        # how Claude Code names a project folder: from its working folder as the process sees it, i.e. with symbolic links resolved;
        # the folder as given is tried too
        for path in dict.fromkeys((os.path.realpath(cwd), os.path.abspath(cwd))):
            slug = "".join(ch if ch.isalnum() else "-" for ch in path)
            found.update(glob.glob(os.path.join(home, "projects", slug, session_id + "*")))
        return sorted(found)


class Codex:
    name = "codex"
    # Built-in tools switched off (feature names from `codex features list`, version 0.165).
    OFF = ("shell_tool", "unified_exec", "view_image", "image_generation", "multi_agent", "multi_agent_v2", "apps", "browser_use", "computer_use",
           "plugins", "memories", "sleep_tool", "goals", "hooks", "skill_search", "tool_suggest")

    def __init__(self, spec, home=None):
        self.spec, self.home = spec, _model_home(home, "CODEX_HOME")
        self.catalog = None

    def prepare(self, binary, folder):
        """Write a copy of the tool's own model catalog in which no model asks for sub-agents, and use it for this run. A catalog
        entry with `multi_agent_version` set gives the model the sub-agent tools even with the features disabled."""
        import subprocess
        r = subprocess.run([binary, "debug", "models"], env=self.environment(), capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            raise RuntimeError(f"`{binary} debug models` failed: {r.stderr.strip()[-300:]}")
        catalog = json.loads(r.stdout)
        for m in catalog["models"]:
            m["multi_agent_version"] = None
        self.catalog = os.path.join(folder, "models.json")
        with open(self.catalog, "w", encoding="utf-8") as f:
            json.dump(catalog, f)

    def command(self, system, socket_path, workspace, cwd, session_id=None, resume=False, binary="codex"):
        """socket_path None: no robot server at all (probe())."""
        cfg = []
        if socket_path is not None:
            c = bridge_command(socket_path, workspace)
            s = f"mcp_servers.{SERVER_NAME}"
            cfg = [f"{s}.command={json.dumps(c[0])}", f"{s}.args={json.dumps(c[1:])}", f"{s}.tool_timeout_sec={TOOL_TIMEOUT_S}", f"{s}.startup_timeout_sec=60",
                   f'{s}.default_tools_approval_mode="approve"', f"{s}.required=true"]
        cfg += ['approval_policy="never"', 'web_search="disabled"', "project_doc_max_bytes=0", f"developer_instructions={json.dumps(system)}"]
        if self.spec.get("effort"):
            cfg.append(f"model_reasoning_effort={json.dumps(str(self.spec['effort']))}")
        if self.catalog:
            cfg.append(f"model_catalog_json={json.dumps(self.catalog)}")
        # --sandbox belongs to exec, not the resume subcommand (Codex 0.178 rejects it after resume).
        cmd = [binary, "exec", "-s", "read-only"] + (["resume", session_id] if resume else [])
        cmd += ["--json", "--skip-git-repo-check", "--ignore-user-config", "--ignore-rules", "-m", self.spec["model"]]
        if not resume:
            cmd += ["-C", cwd]
        for f in self.OFF:
            cmd += ["--disable", f]
        for kv in cfg:
            cmd += ["-c", kv]
        return cmd + ["-"]                                   # the user message comes on standard input

    def environment(self):
        keys = (self.spec["api_key_env"],) if self.spec.get("api_key_env") else ()       # the saved login is used unless a key is named
        env = {k: os.environ[k] for k in KEEP_ENV + ("HOME", "XDG_CONFIG_HOME") + keys if k in os.environ}
        if self.home:
            env["CODEX_HOME"] = self.home
        return env

    def stdin(self, text):
        return text.encode()

    def parse(self, line):
        try:
            d = json.loads(line)
        except ValueError:
            return None
        if not isinstance(d, dict):
            return None
        t = d.get("type")
        if t == "thread.started" and d.get("thread_id"):
            return dict(event="session", id=d["thread_id"])
        if t == "turn.completed":
            u = d.get("usage") or {}
            return dict(event="usage", input=u.get("input_tokens", 0), cached_input=u.get("cached_input_tokens", 0), cache_write=0,
                        output=u.get("output_tokens", 0), reasoning=u.get("reasoning_output_tokens", 0), end=True)
        if t in ("turn.failed", "error"):
            return dict(event="end", ok=False, detail={k: v for k, v in d.items() if k != "type"})
        return None

    def account_names(self, binary="codex"):
        return []                                           # `codex login status` names no account, and none is in its session files

    def session_files(self, cwd, session_id):
        home = self.home or os.path.join(os.path.expanduser("~"), ".codex")
        return sorted(glob.glob(os.path.join(home, "sessions", "**", f"*{session_id}*"), recursive=True))


TOOLS = {"claude_code": ClaudeCode, "codex": Codex}


def version(binary, env):
    """What `<binary> --version` prints (first line), or None. Written into the log at every start of the tool."""
    import subprocess
    try:
        r = subprocess.run([binary, "--version"], env=env, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return (r.stdout.strip().splitlines() or [None])[0] if r.returncode == 0 else None


def probe(spec, binary, home=None, timeout_s=300):
    """One short request through the model tool, without the robot's tools, before a batch builds any room: is the model there
    for this login, does the tool run with our flags, does an answer come back. Returns dict(ok, seconds, model = what the tool
    says it used (Claude Code; Codex does not say), usage, error). It costs a few thousand tokens of the tool's own prompt."""
    import shutil
    import subprocess
    import tempfile
    import time

    from .util import text as fixed
    tool = make(spec, home)
    folder = tempfile.mkdtemp(prefix="gr-probe-")
    out = dict(ok=False, seconds=0.0, model=None, usage=None, error=None)
    t0 = time.time()
    try:
        tool.prepare(binary, folder)
        cmd = tool.command(fixed("agent/probe_system"), None, folder, folder, binary=binary)
        r = subprocess.run(cmd, input=tool.stdin(fixed("agent/probe")), env=tool.environment(), cwd=folder, capture_output=True, timeout=timeout_s)
        ended = None
        for line in r.stdout.decode("utf-8", "replace").splitlines():
            ev = tool.parse(line)
            if not ev:
                continue
            if ev["event"] == "session" and ev.get("model"):
                out["model"] = ev["model"]
            elif ev["event"] == "usage":
                out["usage"] = {k: v for k, v in ev.items() if k not in ("event", "request", "end")}
                ended = True if ev.get("end") else ended
            elif ev["event"] == "end":
                ended = bool(ev["ok"])
                if ev.get("totals"):
                    out["usage"] = ev["totals"]
                if not ev["ok"]:
                    out["error"] = json.dumps(ev.get("detail"), ensure_ascii=False)[:400]
        out["ok"] = bool(ended) and r.returncode == 0
        if not out["ok"] and not out["error"]:
            tail = (r.stderr.decode("utf-8", "replace").strip() or r.stdout.decode("utf-8", "replace").strip()).splitlines()
            out["error"] = (tail[-1] if tail else f"exit code {r.returncode}, no output")[:400]
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        out["error"] = (str(e) or type(e).__name__)[:400]
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def make(spec, home=None):
    if spec.get("kind") not in TOOLS:
        raise ValueError(f"unknown model tool {spec.get('kind')!r} (known: {sorted(TOOLS)})")
    return TOOLS[spec["kind"]](spec, home)
