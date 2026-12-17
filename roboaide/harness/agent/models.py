"""Adapters to real models. Used only in the agent process; tests run them on a fake transport (FakeTransport) and send no network requests.

One adapter per API, both giving the layer above the same shape of "one turn":
    AnthropicModel          Anthropic Messages API (POST /v1/messages); tool calls are tool_use / tool_result blocks in content
    ChatCompletionsModel    the generic chat-completions shape (tools=[{"type": "function", ...}], tool_calls in the answer, results sent back
                            as messages with role=tool)

Why plain HTTP instead of the official SDK: the project adds no third-party dependencies, and the virtual environment has no anthropic
package. With the SDK installed, only the one request in AnthropicModel.complete would change.

Model id, API version, max_tokens and effort are configuration (written to the episode manifest), not hard-coded. Some API matters:
  - Current Claude models do not accept temperature / top_p / top_k (sending them gives a 400), so no sampling parameters are sent by default;
    reproducibility comes from a fixed model id plus recording every request and answer. APIs that do need them (other vendors'
    chat-completions) get them through extra_body in the configuration.
  - tool_choice is not forced (new models do not support any / tool); it is auto, and the system prompt says the model can act only through tools.
  - The answer's content goes back into the message history unchanged (it may hold thinking blocks, which must not be touched). The results of
    several tool_use blocks in one turn go into one user message.
  - stop_reason: tool_use -> run the tools; end_turn -> the model stopped by itself; max_tokens -> let it continue (at most twice);
    refusal -> end, recorded as model_refusal; pause_turn -> send again unchanged.
  - No server-side model fallbacks: the evaluation tests the model named in the manifest, and a refusal is recorded as it is.
"""
import json
import os

from .util import text as prompt

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2026-10-21"


class UrllibTransport:
    """HTTP POST from the standard library. Returns (status code, parsed JSON)."""

    def post(self, url, headers, body, timeout=600.0):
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


class FakeTransport:
    """For tests: gives prepared answers in order and records every request received."""

    def __init__(self, replies):
        self.replies, self.requests = list(replies), []

    def post(self, url, headers, body, timeout=600.0):
        self.requests.append(dict(url=url, headers=dict(headers), body=json.loads(json.dumps(body))))
        r = self.replies.pop(0)
        return (r if isinstance(r, tuple) else (200, r))


class ModelError(RuntimeError):
    pass


class _Base:
    def __init__(self, model, api_key_env, transport=None, max_tokens=16000, url=None, extra_body=None, retries=3, audit=None):
        self.model, self.api_key_env, self.max_tokens = model, api_key_env, max_tokens
        self.transport = transport or UrllibTransport()
        self.url, self.extra_body, self.retries, self.audit = url, dict(extra_body or {}), retries, audit
        self.system, self.tools, self.messages = "", [], []
        self.usage = dict(input_tokens=0, output_tokens=0, requests=0)

    def _key(self):
        k = os.environ.get(self.api_key_env or "", "")
        if not k:
            raise ModelError(f"environment variable {self.api_key_env} is not set (the key reaches the agent process only through the one variable the manifest names)")
        return k

    def _post(self, headers, body):
        import time
        last = None
        for i in range(self.retries + 1):
            status, data = self.transport.post(self.url, headers, body)
            self.usage["requests"] += 1
            if self.audit:
                self.audit(dict(request=body, status=status, response=data))        # no key in the request body (it is in the headers)
            if status == 200:
                return data
            last = (status, data)
            if status in (408, 409, 429) or status >= 500:
                time.sleep(min(2 ** i, 30) if not isinstance(self.transport, FakeTransport) else 0)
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
        body = dict(model=self.model, max_tokens=self.max_tokens, system=self.system, messages=self.messages,
                    tools=[dict(name=t["name"], description=t["description"], input_schema=t["parameters"]) for t in self.tools])
        if self.effort:
            body["output_config"] = dict(effort=self.effort)
        body.update(self.extra_body)
        data = self._post({"x-api-key": self._key(), "anthropic-version": self.version, "content-type": "application/json"}, body)
        u = data.get("usage", {})
        self.usage["input_tokens"] += u.get("input_tokens", 0)
        self.usage["output_tokens"] += u.get("output_tokens", 0)
        content = data.get("content", [])
        self.messages.append(dict(role="assistant", content=content))            # put back unchanged (thinking blocks included)
        stop = {"tool_use": "tool", "end_turn": "end", "max_tokens": "length", "refusal": "refusal", "pause_turn": "pause", "stop_sequence": "end"}.get(data.get("stop_reason"), "end")
        calls = [dict(id=b["id"], name=b["name"], input=b.get("input") or {}) for b in content if b.get("type") == "tool_use"]
        if stop == "length" and calls:
            calls = []                                                       # truncated tool calls are not run
        return dict(text="".join(b.get("text", "") for b in content if b.get("type") == "text"), tool_calls=calls, stop=stop)

    def add_tool_results(self, results):
        """results: [(tool_use_id, result as JSON text, is error[, images [(media type, base64)]])], all in one user message; images become
        image content blocks inside tool_result."""
        blocks = []
        for r in results:
            i, c, e, imgs = (list(r) + [[]])[:4]
            content = c if not imgs else [dict(type="text", text=c)] + [dict(type="image", source=dict(type="base64", media_type=mt, data=d)) for mt, d in imgs]
            blocks.append(dict(type="tool_result", tool_use_id=i, content=content, **({"is_error": True} if e else {})))
        self.messages.append(dict(role="user", content=blocks))

    def add_user(self, text):
        self.messages.append(dict(role="user", content=text))

    def drop_last_assistant(self):
        """Not needed for resending other than pause_turn; after length it removes the half-written tool_use, so that the next request is not
        refused for a missing tool_result."""
        last = self.messages[-1]
        if last["role"] == "assistant":
            last["content"] = [b for b in last["content"] if b.get("type") != "tool_use"] or [dict(type="text", text="(output truncated)")]


class ChatCompletionsModel(_Base):
    def __init__(self, model, api_key_env="OPENAI_API_KEY", url=None, **kw):
        super().__init__(model, api_key_env, url=url, **kw)
        if not self.url:
            raise ModelError("the chat-completions adapter needs a url in the configuration")

    def complete(self):
        body = dict(model=self.model, max_tokens=self.max_tokens, messages=[dict(role="system", content=self.system)] + self.messages,
                    tools=[dict(type="function", function=dict(name=t["name"], description=t["description"], parameters=t["parameters"])) for t in self.tools])
        body.update(self.extra_body)
        data = self._post({"authorization": "Bearer " + self._key(), "content-type": "application/json"}, body)
        u = data.get("usage", {})
        self.usage["input_tokens"] += u.get("prompt_tokens", 0)
        self.usage["output_tokens"] += u.get("completion_tokens", 0)
        ch = data["choices"][0]
        msg = ch["message"]
        self.messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        calls = []
        for tc in msg.get("tool_calls") or []:
            try:
                inp = json.loads(tc["function"].get("arguments") or "{}")
            except json.JSONDecodeError:
                inp = {"__invalid_json__": tc["function"].get("arguments", "")[:200]}
            calls.append(dict(id=tc["id"], name=tc["function"]["name"], input=inp))
        stop = {"tool_calls": "tool", "stop": "end", "length": "length", "content_filter": "refusal"}.get(ch.get("finish_reason"), "end")
        return dict(text=msg.get("content") or "", tool_calls=calls, stop="tool" if calls else stop)

    def add_tool_results(self, results):
        pics = []
        for r in results:
            i, c, e, imgs = (list(r) + [[]])[:4]
            self.messages.append(dict(role="tool", tool_call_id=i, content=c))
            pics += [dict(type="image_url", image_url=dict(url=f"data:{mt};base64,{d}")) for mt, d in imgs]
        if pics:                                                 # a chat-completions tool message cannot carry images: a user message right after gives them
            self.messages.append(dict(role="user", content=[dict(type="text", text="Images taken by the tool calls above (in the order of images):")] + pics))

    def add_user(self, text):
        self.messages.append(dict(role="user", content=text))

    def drop_last_assistant(self):
        pass


def make_model(spec, transport=None, audit=None):
    kw = dict(transport=transport, max_tokens=spec.get("max_tokens", 16000), extra_body=spec.get("extra_body"), audit=audit)
    if spec["kind"] == "anthropic":
        return AnthropicModel(spec["model"], spec.get("api_key_env", "ANTHROPIC_API_KEY"), effort=spec.get("effort"), url=spec.get("url"),
                              version=spec.get("api_version", ANTHROPIC_VERSION), **kw)
    return ChatCompletionsModel(spec["model"], spec.get("api_key_env", "OPENAI_API_KEY"), url=spec.get("url"), **kw)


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


class ToolLoopAgent:
    """The robot agent: a standard tool-call loop. Every tool the model asks for goes over RPC to the sim server to run, and the result goes back."""

    def __init__(self, model, state_path=None, max_turns=400, image_root="."):
        self.model, self.state_path, self.max_turns, self.image_root = model, state_path, max_turns, image_root

    def _save(self):
        if self.state_path:
            tmp = self.state_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump(self.model.state(), f, ensure_ascii=False)
            os.replace(tmp, self.state_path)

    def run(self, client):
        hello = client.hello()
        if hello.get("finished"):
            return "already_finished"
        task = hello["task"]
        if self.state_path and os.path.exists(self.state_path) and hello.get("calls_done", 0) > 0:
            with open(self.state_path) as f:
                self.model.load_state(json.load(f))                     # resume: continue the last conversation
            self.model.add_user(prompt("agent/resumed"))
        else:
            lineup = any(t.get("name") == "robot" for t in hello.get("tools", []))      # the line-up robot layer has a single robot tool
            none = prompt("agent/none")
            system = prompt("system" if lineup else "system_standin", opening=task["opening"], rules="\n".join("- " + r for r in task.get("house_rules", [])) or none,
                            manual=task.get("manual") or none, scene=task.get("scene_brief") or none,
                            cameras=_cameras_text(task.get("cameras")), scoring=task.get("scoring_rules") or none)
            first = prompt("agent/instruction", instruction=task["instruction"]) if task.get("instruction") else prompt("agent/no_instruction")
            first += "\n" + prompt("agent/budget", hours=f"{task['budget']['time_s'] / 3600:g}")
            self.model.start(system, hello["tools"], first)
        nudges = 0
        for _ in range(self.max_turns):
            turn = self.model.complete()
            self._save()
            if turn["stop"] == "refusal":
                client.bye("model_refusal")
                return "model_refusal"
            if turn["stop"] == "pause":
                continue
            if turn["stop"] == "length":
                self.model.drop_last_assistant()
                nudges += 1
                if nudges > 2:
                    client.bye("model_max_tokens")
                    return "model_max_tokens"
                self.model.add_user(prompt("agent/truncated"))
                continue
            if not turn["tool_calls"]:
                client.bye("model_end_turn")                            # the model stopped by itself without calling done
                return "model_end_turn"
            results, finished = [], False
            for tc in turn["tool_calls"]:
                if finished:
                    results.append((tc["id"], json.dumps(dict(error="the episode has already ended"), ensure_ascii=False), True, []))
                    continue
                r = client.call(tc["name"], tc["input"] if isinstance(tc["input"], dict) else {})
                finished = bool(r.get("finished"))
                res = r.get("result", {})
                results.append((tc["id"], json.dumps(r, ensure_ascii=False), isinstance(res, dict) and res.get("ok") is False, load_images(res, self.image_root)))
            self.model.add_tool_results(results)
            self._save()
            if finished:
                return "finished"
        client.bye("max_turns")
        return "max_turns"
