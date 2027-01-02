"""Adapt Anthropic Messages and Chat Completions to the same tool loop.

Preserve provider response blocks across turns. Tests inject a transport so that
request formatting, retries and tool results can be checked without model calls.
"""

import json
import os

from .prompts import text as prompt
from .serialization import atomic_text, read_json

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"


class UrllibTransport:
    """HTTP POST from the standard library. Returns (status code, parsed JSON). A connection that fails, times out or breaks off
    before the whole reply arrived is reported as 503, so that it is retried."""

    def post(self, url, headers, body, timeout=600.0):
        import http.client
        import urllib.error
        import urllib.request

        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read())
            except Exception:
                return e.code, {"error": {"message": str(e)}}
        except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError) as e:
            return 503, {"error": {"message": f"no complete reply: {type(e).__name__}: {e}"}}


class FakeTransport:
    """For tests: gives prepared answers in order and records every request received."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def post(self, url, headers, body, timeout=600.0):
        self.requests.append(dict(url=url, headers=dict(headers), body=json.loads(json.dumps(body))))
        r = self.replies.pop(0)
        return r if isinstance(r, tuple) else (200, r)


class ModelError(RuntimeError):
    pass


class _Base:
    def __init__(
        self, model, api_key_env, transport=None, max_tokens=16000, url=None, extra_body=None, retries=3, audit=None
    ):
        self.model, self.api_key_env, self.max_tokens = model, api_key_env, max_tokens
        self.transport = transport or UrllibTransport()
        self.url, self.extra_body, self.retries, self.audit = url, dict(extra_body or {}), retries, audit
        self.system, self.tools, self.messages = "", [], []
        self.usage = dict(input_tokens=0, output_tokens=0, requests=0)

    def _key(self):
        k = os.environ.get(self.api_key_env or "", "")
        if not k:
            raise ModelError(
                f"environment variable {self.api_key_env} is not set (the key reaches the agent process only through the one variable the manifest names)"
            )
        return k

    def _post(self, headers, body):
        import time

        last = None
        for i in range(self.retries + 1):
            status, data = self.transport.post(self.url, headers, body)
            self.usage["requests"] += 1
            if self.audit:
                self.audit(
                    dict(request=body, status=status, response=data)
                )  # no key in the request body (it is in the headers)
            if status == 200:
                return data
            last = (status, data)
            if status in (408, 409, 429) or status >= 500:
                time.sleep(min(2**i, 30) if not isinstance(self.transport, FakeTransport) else 0)
                continue
            break
        raise ModelError(f"the model API returned {last[0]}: {json.dumps(last[1], ensure_ascii=False)[:300]}")

    def start(self, system, tools, first_user):
        self.system, self.tools = system, tools
        self.messages = [dict(role="user", content=first_user)]

    def state(self):
        return dict(system=self.system, tools=self.tools, messages=self.messages, usage=self.usage)

    def load_state(self, st):
        self.system, self.tools, self.messages, self.usage = st["system"], st["tools"], st["messages"], st["usage"]


class AnthropicModel(_Base):
    def __init__(self, model, api_key_env="ANTHROPIC_API_KEY", effort=None, version=ANTHROPIC_VERSION, **kw):
        super().__init__(model, api_key_env, **kw)
        self.url = self.url or ANTHROPIC_URL
        self.effort, self.version = effort, version

    def complete(self):
        """Sends one request. Returns {"text", "tool_calls": [{"id", "name", "input"}], "stop": tool / end / length / refusal / pause}."""
        body = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system,
            messages=self.messages,
            tools=[
                dict(name=t["name"], description=t["description"], input_schema=t["parameters"]) for t in self.tools
            ],
        )
        if self.effort:
            body["output_config"] = dict(effort=self.effort)
        body.update(self.extra_body)
        data = self._post(
            {"x-api-key": self._key(), "anthropic-version": self.version, "content-type": "application/json"}, body
        )
        u = data.get("usage", {})
        self.usage["input_tokens"] += u.get("input_tokens", 0)
        self.usage["cached_input"] = self.usage.get("cached_input", 0) + (u.get("cache_read_input_tokens") or 0)
        self.usage["cache_write"] = self.usage.get("cache_write", 0) + (u.get("cache_creation_input_tokens") or 0)
        self.usage["output_tokens"] += u.get("output_tokens", 0)
        content = data.get("content", [])
        self.messages.append(dict(role="assistant", content=content))  # put back unchanged (thinking blocks included)
        stop = {
            "tool_use": "tool",
            "end_turn": "end",
            "max_tokens": "length",
            "refusal": "refusal",
            "pause_turn": "pause",
            "stop_sequence": "end",
        }.get(data.get("stop_reason"), "end")
        calls = [
            dict(id=b["id"], name=b["name"], input=b.get("input", {})) for b in content if b.get("type") == "tool_use"
        ]
        if stop == "length" and calls:
            calls = []  # truncated tool calls are not run
        return dict(
            text="".join(b.get("text", "") for b in content if b.get("type") == "text"), tool_calls=calls, stop=stop
        )

    def add_tool_results(self, results):
        """results: [(tool_use_id, result as JSON text, is error[, images [(media type, base64)]])], all in one user message; images become
        image content blocks inside tool_result."""
        blocks = []
        for r in results:
            i, c, e, imgs = (list(r) + [[]])[:4]
            content = (
                c
                if not imgs
                else [dict(type="text", text=c)]
                + [dict(type="image", source=dict(type="base64", media_type=mt, data=d)) for mt, d in imgs]
            )
            blocks.append(dict(type="tool_result", tool_use_id=i, content=content, **({"is_error": True} if e else {})))
        self.messages.append(dict(role="user", content=blocks))

    def add_user(self, text):
        self.messages.append(dict(role="user", content=text))

    def drop_last_assistant(self):
        """Not needed for resending other than pause_turn; after length it removes the half-written tool_use, so that the next request is not
        refused for a missing tool_result."""
        last = self.messages[-1]
        if last["role"] == "assistant":
            last["content"] = [b for b in last["content"] if b.get("type") != "tool_use"] or [
                dict(type="text", text="(output truncated)")
            ]


class ChatCompletionsModel(_Base):
    def __init__(self, model, api_key_env="OPENAI_API_KEY", url=None, **kw):
        super().__init__(model, api_key_env, url=url, **kw)
        if not self.url:
            raise ModelError("the chat-completions adapter needs a url in the configuration")

    def complete(self):
        body = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[dict(role="system", content=self.system)] + self.messages,
            tools=[
                dict(
                    type="function",
                    function=dict(name=t["name"], description=t["description"], parameters=t["parameters"]),
                )
                for t in self.tools
            ],
        )
        body.update(self.extra_body)
        data = self._post({"authorization": "Bearer " + self._key(), "content-type": "application/json"}, body)
        u = data.get("usage", {})
        self.usage["input_tokens"] += u.get("prompt_tokens", 0)
        details = u.get("prompt_tokens_details") or {}
        if isinstance(details, dict) and "cached_tokens" in details:
            self.usage["cached_input"] = self.usage.get("cached_input", 0) + (details["cached_tokens"] or 0)
        self.usage["output_tokens"] += u.get("completion_tokens", 0)
        ch = data["choices"][0]
        msg = ch["message"]
        reason = ch.get("finish_reason")
        if reason in ("length", "content_filter"):
            # Partial function records may not even contain an ID. Discard
            # the entire set before parsing or adding it to message history.
            stop = "length" if reason == "length" else "refusal"
            return dict(text=msg.get("content") or "", tool_calls=[], stop=stop)
        self.messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        calls = []
        for tc in msg.get("tool_calls") or []:
            try:
                inp = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                inp = {"__invalid_json__": tc["function"].get("arguments", "")[:200]}
            calls.append(dict(id=tc["id"], name=tc["function"]["name"], input=inp))
        return dict(text=msg.get("content") or "", tool_calls=calls, stop="tool" if calls else "end")

    def add_tool_results(self, results):
        pics = []
        for r in results:
            i, c, e, imgs = (list(r) + [[]])[:4]
            self.messages.append(dict(role="tool", tool_call_id=i, content=c))
            pics += [dict(type="image_url", image_url=dict(url=f"data:{mt};base64,{d}")) for mt, d in imgs]
        if pics:  # a chat-completions tool message cannot carry images: a user message right after gives them
            self.messages.append(
                dict(
                    role="user",
                    content=[dict(type="text", text="Images taken by the tool calls above (in the order of images):")]
                    + pics,
                )
            )

    def add_user(self, text):
        self.messages.append(dict(role="user", content=text))

    def drop_last_assistant(self):
        # Pre-fix conversations can end in an incomplete assistant turn.
        if self.messages and self.messages[-1].get("role") == "assistant":
            self.messages.pop()


def validate_chat(spec):
    """Validate the generic API before allocating a scene or probing any host."""
    from urllib.parse import urlparse

    url = urlparse(spec.get("url") or "")
    if url.scheme not in ("http", "https") or not url.hostname:
        raise ValueError("Chat requires an HTTP(S) --robot-url and an explicit --robot-key-env")
    if not spec.get("api_key_env"):
        raise ValueError("Set --robot-key-env explicitly for a custom --robot-url")
    if spec.get("effort"):
        raise ValueError("--effort is unsupported by the generic Chat API")


def make_model(spec, transport=None, audit=None):
    kw = dict(
        transport=transport, max_tokens=spec.get("max_tokens", 16000), extra_body=spec.get("extra_body"), audit=audit
    )
    if spec["kind"] == "anthropic":
        return AnthropicModel(
            spec["model"],
            spec.get("api_key_env", "ANTHROPIC_API_KEY"),
            effort=spec.get("effort"),
            url=spec.get("url"),
            version=spec.get("api_version", ANTHROPIC_VERSION),
            **kw,
        )
    validate_chat(spec)
    return ChatCompletionsModel(spec["model"], spec["api_key_env"], url=spec["url"], **kw)


def opening_texts(hello):
    """Build the same opening for CLI and API clients."""
    task = hello["task"]
    none = prompt("agent/none")
    live_robot = any(tool.get("name") == "robot" for tool in hello.get("tools", []))
    system = prompt(
        "system" if live_robot else "system_standin",
        opening=task["opening"],
        rules="\n".join("- " + r for r in task.get("house_rules", [])) or none,
        manual=task.get("manual") or none,
        scene=task.get("scene_brief") or none,
        cameras=_cameras_text(task.get("cameras")),
    )
    first = (
        prompt("agent/instruction", instruction=task["instruction"])
        if task.get("instruction")
        else prompt("agent/no_instruction")
    )
    return system, first


def _cameras_text(c):
    if not c or not (c.get("fixed") or c.get("robot")):
        return prompt("agent/cameras_none")
    lines = []
    for camera in c.get("fixed", ()):
        lines.append(
            prompt(
                "agent/camera_fixed",
                name=camera["name"],
                desc=camera.get("desc", ""),
                pos=camera["pos"],
                look_at=camera["look_at"],
                fovy=camera["fovy"],
            )
        )
    for camera in c.get("robot", ()):
        lines.append(prompt("agent/camera_body", name=camera["name"], mount=camera["mount"]))
    lines.append(
        prompt(
            "agent/cameras_footer",
            width=c["image_size"][0],
            height=c["image_size"][1],
            max_per_call=c["max_per_call"],
        )
    )
    return "\n".join(lines)


def load_images(result, root="."):
    """Reads the images registered in a tool result (paths relative to the workspace) as [(media type, base64)]. Unreadable ones are skipped."""
    import base64

    out = []
    for im in (result or {}).get("images", ()) if isinstance(result, dict) else ():
        try:
            with open(os.path.join(root, im["path"]), "rb") as f:
                out.append(("image/jpeg", base64.b64encode(f.read()).decode()))
        except (OSError, KeyError):
            pass
    return out


def event_text(offer):
    """A factual event envelope shared with both CLI clients."""
    return json.dumps({"action_events": offer["events"]}, separators=(",", ":"))


class ToolLoopAgent:
    """The robot agent: a standard tool-call loop. Every tool the model asks for goes over RPC to the sim server to run, and the result goes back."""

    def __init__(self, model, state_path=None, max_turns=None, image_root="."):
        self.model, self.state_path, self.max_turns, self.image_root = model, state_path, max_turns, image_root

    def _save(self, pending=None, *, delivery=None):
        if self.state_path:
            state = self.model.state()
            if pending:
                state["pending"] = pending
            if delivery:
                state["delivery"] = delivery
            with atomic_text(self.state_path) as stream:
                json.dump(state, stream, ensure_ascii=False)

    def _execute(self, client, calls):
        # Keys are saved before the first RPC. A committed call returns its
        # original reply after a restart, including in a multi-call turn.
        results, finished = [], False
        for tc in calls:
            if finished:
                results.append((tc["id"], json.dumps(dict(error="the episode has already ended")), True, []))
                continue
            args = tc["input"]
            if not isinstance(args, dict):
                # An empty object would make a malformed done claim completion. Let the server refuse and log the call.
                args = {"__invalid_json__": json.dumps(args)[:200]}
            reply = client.call(tc["name"], args, key=tc["key"])
            finished = bool(reply.get("finished"))
            result = reply.get("result", {})
            error = isinstance(result, dict) and result.get("ok") is False
            results.append(
                (tc["id"], json.dumps(reply, ensure_ascii=False), error, load_images(result, self.image_root))
            )
        self.model.add_tool_results(results)
        self._save()
        return finished

    def _next_event(self, client):
        offer = client.turn_end()
        if offer.get("finished"):
            return "finished"
        if not offer.get("events"):
            client.bye("model_end_turn")
            return "model_end_turn"
        self.model.add_user(event_text(offer))
        # Persist the result before acknowledging. Restoring the same history
        # can repeat the receipt without appending another user message.
        self._save(delivery=offer["delivery"])
        client.acknowledge(offer["delivery"])
        return None

    def run(self, client):
        hello = client.hello()
        if hello.get("finished"):
            return "already_finished"
        if self.state_path and os.path.exists(self.state_path):
            state = read_json(self.state_path)
            self.model.load_state(state)
            if delivery := state.get("delivery"):
                client.acknowledge(delivery)
            elif hello.get("awaiting_actions"):
                if reason := self._next_event(client):
                    return reason
            else:
                if pending := state.get("pending"):
                    if self._execute(client, pending):
                        return "finished"
                elif self.model.messages and self.model.messages[-1].get("role") == "assistant":
                    # Older files had no RPC keys. Never resubmit an ambiguous action.
                    self.model.drop_last_assistant()
                self.model.add_user(prompt("agent/resumed"))
        else:
            system, first = opening_texts(hello)
            self.model.start(system, hello["tools"], first)
        nudges = 0
        turns = 0
        while self.max_turns is None or turns < self.max_turns:
            turns += 1
            turn = self.model.complete()
            if turn["stop"] == "refusal":
                client.bye("model_refusal")
                return "model_refusal"
            if turn["stop"] == "pause":
                self._save()
                continue
            if turn["stop"] == "length":
                self.model.drop_last_assistant()
                nudges += 1
                if nudges > 2:
                    client.bye("model_max_tokens")
                    return "model_max_tokens"
                self.model.add_user(prompt("agent/truncated"))
                self._save()
                continue
            if not turn["tool_calls"]:
                if hello.get("turn_events") and (self.max_turns is None or turns < self.max_turns):
                    self._save()
                    if reason := self._next_event(client):
                        return reason
                    continue
                client.bye("model_end_turn")
                return "model_end_turn"
            calls = [dict(tc, key=os.urandom(16).hex()) for tc in turn["tool_calls"]]
            self._save(pending=calls)
            if self._execute(client, calls):
                return "finished"
        client.bye("max_turns")
        return "max_turns"
