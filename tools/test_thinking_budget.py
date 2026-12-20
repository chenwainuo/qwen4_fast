#!/usr/bin/env python3
"""
Tests for the thinking budget in tools/serve.py (--thinking-budget). No GPU, no weights, no dependencies:
the engine and the tokenizer are faked, the HTTP handler is the real one.

    python3 tools/test_thinking_budget.py
"""
from __future__ import annotations

import contextlib
import http.client
import importlib.util
import io
import json
import re
import subprocess
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import serve  # noqa: E402

# The server before this change is tools/serve.py at the merge base of HEAD with the first of these that git knows:
# a budget of 0 must answer exactly as it did.
BASELINE_REFS = ("upstream/main", "origin/main", "main")

THINK_START, THINK_END = serve.TOK_THINK_START, serve.TOK_THINK_END
TC_START, TC_END = serve.TOK_TOOL_CALL_START, serve.TOK_TOOL_CALL_END
STOP = serve.STOP_TOKEN_IM_END
SPECIAL = {THINK_START, THINK_END, TC_START, TC_END, STOP, serve.STOP_TOKEN_EOS}

MAX_SEQ = 100_000
BUDGET = 40
MAX_TOKENS = 5000
NOTE = "Enough."
ANSWER = "The answer is 42."
TOOL_BODY = "\n<function=read_file>\n<parameter=path>\na.py\n</parameter>\n</function>\n"
TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
LOCK_TIMEOUT_SEC = 5
HTTP_TIMEOUT_SEC = 20


def ids_of(text: str) -> List[int]:
    return [ord(c) for c in text]


def text_of(ids: List[int]) -> str:
    return "".join(chr(i) for i in ids if i not in SPECIAL)


class FakeTokenizer:
    """One token per character; the special tokens resolve to serve.py's fallback ids."""

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return ids_of(text)

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return text_of(ids)

    def apply_chat_template(self, messages: List[Dict[str, Any]], **kwargs: Any) -> List[int]:
        ids = ids_of("".join(f"[{m.get('role')}]{m.get('content')}" for m in messages))
        ids.append(THINK_START)
        if kwargs.get("enable_thinking") is False:
            ids.append(THINK_END)
        return ids


def thinking_token(i: int) -> int:
    return ord("a") + (i % 26)


class FakeWorker:
    """
    Stands in for EngineWorker. The model it plays thinks for `think_len` tokens (None = for ever), then
    answers and stops. Like the real engine it never writes more than max_new tokens, unless `overshoot` is set.
    A prompt that ends in </think> is the server's continuation: it gets the answer straight away.
    """

    def __init__(self, think_len: Optional[int] = None, burst: int = 7, overshoot: int = 0,
                 stop_in_think_at: Optional[int] = None, reopen: bool = False, tool_call: bool = False,
                 sampling_enabled: bool = True):
        self.think_len = think_len
        self.burst = burst
        self.overshoot = overshoot
        self.stop_in_think_at = stop_in_think_at
        self.reopen = reopen
        self.tool_call = tool_call
        self.sampling_enabled = sampling_enabled
        self.default_mode = "hybrid"
        self.lock = threading.Lock()
        self.calls: List[Dict[str, Any]] = []
        self.closed_early = 0

    def answer_ids(self) -> List[int]:
        if self.tool_call:
            return [TC_START] + ids_of(TOOL_BODY) + [TC_END, STOP]
        return ids_of(ANSWER) + [STOP]

    def script(self, prompt_ids: List[int], max_new: int) -> List[int]:
        base_len = len(self.calls[0]["prompt_ids"])
        done = len(prompt_ids) - base_len
        if done and prompt_ids[-1] == THINK_END and self.think_len is None:
            if self.reopen:
                return [THINK_START] + [thinking_token(i) for i in range(max_new + self.overshoot)]
            return self.answer_ids()
        if self.think_len is None:
            full = [thinking_token(i) for i in range(done + max_new + self.overshoot)]
            if self.stop_in_think_at is not None:
                full = full[:self.stop_in_think_at] + [STOP]
        else:
            full = [thinking_token(i) for i in range(self.think_len)] + [THINK_END] + self.answer_ids()
        return full[done:]

    def stream_tokens(self, prompt_ids, max_new, stop_ids, mode=None, temperature=0.0, top_p=1.0, top_k=0, seed=None):
        self.calls.append({
            "prompt_ids": list(prompt_ids), "max_new": max_new, "stop_ids": list(stop_ids), "mode": mode,
            "temperature": temperature, "top_p": top_p, "top_k": top_k, "seed": seed,
        })
        # The real worker holds a plain lock for the whole generation: a second generation started before
        # the first is closed would hang there.
        if not self.lock.acquire(timeout=LOCK_TIMEOUT_SEC):
            raise RuntimeError("engine lock still held by the previous generation")
        finished = False
        try:
            out = self.script(prompt_ids, max_new)[:max_new + self.overshoot]
            if STOP in out:
                out = out[:out.index(STOP) + 1]
            for i in range(0, len(out), self.burst):
                yield ("tokens", out[i:i + self.burst])
            finished = True
            yield ("done", {"completion_tokens": len(out), "prefill_tps": 1000.0, "decode_tps": 100.0, "avg_accept": 2.0})
        finally:
            if not finished:
                self.closed_early += 1
            self.lock.release()


class _TrackingHTTPServer(ThreadingHTTPServer):
    """Says when a request's handler has returned: serve.py writes its log line after the reply is sent."""
    daemon_threads = True

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.handled = threading.Event()

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.handled.set()


class Server:
    def __init__(self, module: Any, worker: FakeWorker, **ctx_kwargs: Any):
        self.worker = worker
        self.ctx = module.ServerContext(
            worker=worker, tokenizer=FakeTokenizer(), model_id="fake", default_reasoning_effort="low",
            default_max_tokens=MAX_TOKENS, backend_desc="fake", max_seq=MAX_SEQ, **ctx_kwargs,
        )
        self.httpd = _TrackingHTTPServer(("127.0.0.1", 0), module.make_handler(self.ctx))
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.log = ""

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    def post(self, path: str, body: Dict[str, Any]) -> Any:
        """Returns the JSON reply, or the list of (event, data) pairs of a stream."""
        self.worker.calls.clear()
        self.httpd.handled.clear()
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=HTTP_TIMEOUT_SEC)
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            conn.close()
            if not self.httpd.handled.wait(HTTP_TIMEOUT_SEC):
                raise RuntimeError("the request handler did not return")
        self.log = err.getvalue()
        if not body.get("stream"):
            return json.loads(raw)
        events: List[Tuple[str, Any]] = []
        name = ""
        for line in raw.splitlines():
            if line.startswith("event: "):
                name = line[len("event: "):]
            elif line.startswith("data: "):
                data = line[len("data: "):]
                events.append((name, data if data == "[DONE]" else json.loads(data)))
        return events


def chat_body(**extra: Any) -> Dict[str, Any]:
    return {"messages": [{"role": "user", "content": "hi"}], "max_completion_tokens": MAX_TOKENS, **extra}


def anthropic_body(**extra: Any) -> Dict[str, Any]:
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": MAX_TOKENS, **extra}


def responses_body(**extra: Any) -> Dict[str, Any]:
    return {"input": "hi", "max_output_tokens": MAX_TOKENS, **extra}


def read_chat_stream(events: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"reasoning": "", "content": "", "tool_calls": [], "order": [], "finish": None, "usage": None}
    for _, d in events:
        if d == "[DONE]":
            continue
        choice = d["choices"][0]
        delta = choice.get("delta") or {}
        for key, kind in (("reasoning_content", "reasoning"), ("content", "content")):
            if delta.get(key):
                out[kind] += delta[key]
                if not out["order"] or out["order"][-1] != kind:
                    out["order"].append(kind)
        out["tool_calls"].extend(delta.get("tool_calls") or [])
        if choice.get("finish_reason"):
            out["finish"] = choice["finish_reason"]
        if d.get("usage"):
            out["usage"] = d["usage"]
    return out


def read_anthropic_stream(events: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"thinking": "", "text": "", "tools": [], "blocks": [], "stop": None, "output_tokens": None}
    for name, d in events:
        if name == "content_block_start":
            out["blocks"].append(d["content_block"]["type"])
            if d["content_block"]["type"] == "tool_use":
                out["tools"].append(d["content_block"]["name"])
        elif name == "content_block_delta":
            out["thinking"] += d["delta"].get("thinking", "")
            out["text"] += d["delta"].get("text", "")
        elif name == "message_delta":
            out["stop"] = d["delta"]["stop_reason"]
            out["output_tokens"] = d["usage"]["output_tokens"]
    return out


class BudgetCase(unittest.TestCase):
    worker_kwargs: Dict[str, Any] = {}
    ctx_kwargs: Dict[str, Any] = {"thinking_budget": BUDGET, "thinking_budget_note": NOTE}

    def setUp(self) -> None:
        self.worker = FakeWorker(**self.worker_kwargs)
        self.srv = Server(serve, self.worker, **self.ctx_kwargs)
        self.addCleanup(self.srv.close)
        self.thinking = text_of([thinking_token(i) for i in range(BUDGET)])
        self.close_ids = ids_of("\n\n" + NOTE) + [THINK_END]
        self.reasoning = self.thinking + "\n\n" + NOTE

    def assert_two_phases(self, budget: int = BUDGET, close_ids: Optional[List[int]] = None) -> None:
        """The second generation reads prompt + the thinking the client was given + the close, nothing else."""
        close_ids = self.close_ids if close_ids is None else close_ids
        calls = self.worker.calls
        self.assertEqual(len(calls), 2)
        first, second = calls
        self.assertEqual(first["max_new"], budget)
        self.assertEqual(second["prompt_ids"], first["prompt_ids"] + [thinking_token(i) for i in range(budget)] + close_ids)
        self.assertEqual(second["max_new"], MAX_TOKENS - budget - len(close_ids))
        self.assertEqual(first["temperature"], 1.0)   # thinking default
        self.assertEqual(second["temperature"], 0.7)  # non-thinking default
        self.assertIn("think_budget_hit=1", self.srv.log)
        self.assertIn(f"phase1={budget} close={len(close_ids)} phase2={len(self.worker.answer_ids())}", self.srv.log)

    def expected_tokens(self, budget: int = BUDGET) -> int:
        return budget + len(self.close_ids) + len(self.worker.answer_ids())


class TestThinkingLoopGuard(unittest.TestCase):
    def setUp(self) -> None:
        class LoopWorker(FakeWorker):
            def script(self, prompt_ids, max_new):
                if prompt_ids[-1] == THINK_END:
                    return self.answer_ids()
                return [ord("x")] * max_new

        self.worker = LoopWorker(burst=12)  # The guard first fires at token 96.
        self.srv = Server(serve, self.worker, thinking_loop_guard=True, thinking_loop_note="")
        self.addCleanup(self.srv.close)

    def test_chat_at_guard_boundary(self) -> None:
        for stream in (False, True):
            for limit, count in ((95, 95), (96, 96), (97, 96), (98, 98)):
                with self.subTest(stream=stream, limit=limit):
                    body = chat_body(max_completion_tokens=limit, stream=stream, stream_options={"include_usage": True})
                    reply = self.srv.post("/v1/chat/completions", body)
                    if stream:
                        reply = next(data for _, data in reply if "usage" in data)
                    self.assertEqual(reply["choices"][0]["finish_reason"], "length")
                    self.assertEqual(reply["usage"]["completion_tokens"], count)
                    self.assertEqual(reply["timings"]["completion_tokens"], count)
                    self.assertEqual(self.srv.ctx.last_completion_tokens, count)
                    self.assertEqual(self.srv.ctx.active_requests, 0)
                    self.assertEqual(len(self.worker.calls), 2 if limit == 98 else 1)

    def test_interrupted_messages_and_responses(self) -> None:
        for stream in (False, True):
            for limit in (96, 97):
                with self.subTest(stream=stream, limit=limit, api="messages"):
                    reply = self.srv.post("/v1/messages", anthropic_body(max_tokens=limit, stream=stream))
                    if stream:
                        reply = next(data for name, data in reply if name == "message_delta")
                    self.assertEqual((reply["delta"] if stream else reply)["stop_reason"], "max_tokens")
                    self.assertEqual(reply["usage"]["output_tokens"], 96)
                with self.subTest(stream=stream, limit=limit, api="responses"):
                    reply = self.srv.post("/v1/responses", responses_body(max_output_tokens=limit, stream=stream))
                    if stream:
                        name, event = reply[-1]
                        self.assertEqual(name, "response.incomplete")
                        self.assertEqual(event["type"], name)
                        reply = event["response"]
                    self.assertEqual(reply["status"], "incomplete")
                    self.assertEqual(reply["incomplete_details"], {"reason": "max_output_tokens"})
                    self.assertEqual(reply["usage"]["output_tokens"], 96)

    def test_guard_followed_by_answer(self) -> None:
        reply = self.srv.post("/v1/chat/completions", chat_body(max_completion_tokens=128))
        self.assertEqual(reply["choices"][0]["finish_reason"], "stop")
        self.assertEqual(reply["usage"]["completion_tokens"], 96 + 1 + len(self.worker.answer_ids()))
        self.assertEqual(reply["timings"]["decode_tokens_per_second"], 100.0)
        self.assertEqual(reply["timings"]["spec_avg_accept"], 2.0)

    def test_reserve_with_guard_disabled(self) -> None:
        self.srv.ctx.thinking_loop_guard = False
        self.srv.ctx.thinking_answer_reserve = 512
        reply = self.srv.post("/v1/chat/completions", chat_body(max_completion_tokens=128))
        self.assertEqual([c["max_new"] for c in self.worker.calls], [64, 63])
        self.assertEqual(reply["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(reply["usage"]["completion_tokens"], 64 + 1 + len(self.worker.answer_ids()))


class TestOverrunOnEveryPath(BudgetCase):
    """A model that would think for ever: every path must return closed reasoning, then the answer."""

    def test_chat_sync(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body())
        msg = r["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], self.reasoning)
        self.assertEqual(msg["content"], ANSWER)
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        prompt_len = len(self.worker.calls[0]["prompt_ids"])
        self.assertEqual(r["usage"], {"prompt_tokens": prompt_len, "completion_tokens": self.expected_tokens(),
                                      "total_tokens": prompt_len + self.expected_tokens()})
        self.assert_two_phases()

    def test_chat_stream(self) -> None:
        r = read_chat_stream(self.srv.post("/v1/chat/completions", chat_body(stream=True, stream_options={"include_usage": True})))
        self.assertEqual(r["reasoning"], self.reasoning)
        self.assertEqual(r["content"], ANSWER)
        self.assertEqual(r["order"], ["reasoning", "content"])  # one continuous stream: reasoning, then content
        self.assertEqual(r["finish"], "stop")
        self.assertEqual(r["usage"]["completion_tokens"], self.expected_tokens())
        self.assert_two_phases()

    def test_anthropic_sync(self) -> None:
        r = self.srv.post("/v1/messages", anthropic_body())
        self.assertEqual([b["type"] for b in r["content"]], ["thinking", "text"])
        self.assertEqual(r["content"][0]["thinking"], self.reasoning)
        self.assertEqual(r["content"][1]["text"], ANSWER)
        self.assertEqual(r["stop_reason"], "end_turn")
        self.assertEqual(r["usage"]["output_tokens"], self.expected_tokens())
        self.assert_two_phases()

    def test_anthropic_stream(self) -> None:
        r = read_anthropic_stream(self.srv.post("/v1/messages", anthropic_body(stream=True)))
        self.assertEqual(r["blocks"], ["thinking", "text"])
        self.assertEqual(r["thinking"], self.reasoning)
        self.assertEqual(r["text"], ANSWER)
        self.assertEqual(r["stop"], "end_turn")
        self.assertEqual(r["output_tokens"], self.expected_tokens())
        self.assert_two_phases()

    def test_responses_sync(self) -> None:
        r = self.srv.post("/v1/responses", responses_body())
        self.assertEqual(r["output_text"], ANSWER)  # this path never returns reasoning
        self.assertEqual(r["status"], "completed")
        self.assertEqual(r["usage"]["output_tokens"], self.expected_tokens())
        self.assert_two_phases()

    def test_responses_stream(self) -> None:
        events = self.srv.post("/v1/responses", responses_body(stream=True))
        deltas = "".join(d["delta"] for name, d in events if name == "response.output_text.delta")
        final = [d for name, d in events if name == "response.completed"][0]["response"]
        self.assertEqual(deltas, ANSWER)
        self.assertEqual(final["output_text"], ANSWER)
        self.assertEqual(final["usage"]["output_tokens"], self.expected_tokens())
        self.assert_two_phases()

    def test_nospec_mode_reaches_both_generations(self) -> None:
        self.worker.burst = 1  # nospec writes one token at a time
        r = self.srv.post("/v1/chat/completions", chat_body(qwen4_mode="nospec"))
        self.assertEqual(r["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual([c["mode"] for c in self.worker.calls], ["nospec", "nospec"])
        self.assert_two_phases()

    def test_request_temperature_is_kept_for_the_answer(self) -> None:
        self.srv.post("/v1/chat/completions", chat_body(temperature=0.2, seed=7))
        self.assertEqual([c["temperature"] for c in self.worker.calls], [0.2, 0.2])
        self.assertEqual([c["seed"] for c in self.worker.calls], [7, 7])


class TestBudgetSources(BudgetCase):
    ctx_kwargs = {"thinking_budget": 0, "thinking_budget_note": NOTE}

    def test_request_fields_in_order(self) -> None:
        for extra, want in (
            ({"thinking_budget": 10, "thinking_token_budget": 11, "reasoning": {"max_tokens": 12}}, 10),
            ({"thinking_token_budget": 11, "reasoning": {"max_tokens": 12}}, 11),
            ({"reasoning": {"max_tokens": 12}, "chat_template_kwargs": {"thinking_budget": 13}}, 12),
            ({"reasoning_budget_tokens": 14, "reasoning": {"max_tokens": 12}}, 14),
            ({"chat_template_kwargs": {"thinking_budget": 13}}, 13),
            ({"chat_template_kwargs": {"reasoning_budget_tokens": 15}}, 15),
        ):
            r = self.srv.post("/v1/chat/completions", chat_body(**extra))
            self.assertEqual(r["choices"][0]["message"]["content"], ANSWER, extra)
            self.assert_two_phases(budget=want)

    def test_anthropic_budget_tokens(self) -> None:
        for stream in (False, True):
            self.srv.post("/v1/messages", anthropic_body(stream=stream, thinking={"type": "enabled", "budget_tokens": 9}))
            self.assert_two_phases(budget=9)

    def test_responses_reasoning_max_tokens(self) -> None:
        r = self.srv.post("/v1/responses", responses_body(reasoning={"effort": "low", "max_tokens": 9}))
        self.assertEqual(r["output_text"], ANSWER)
        self.assert_two_phases(budget=9)

    def test_values_that_are_not_positive_integers_mean_no_budget(self) -> None:
        for bad in (0, -5, "40", 40.0, True, [40]):
            r = self.srv.post("/v1/chat/completions", chat_body(thinking_budget=bad))
            self.assertEqual(len(self.worker.calls), 1, bad)
            self.assertEqual(self.worker.calls[0]["max_new"], MAX_TOKENS)
            self.assertEqual(r["choices"][0]["finish_reason"], "length")

    def test_request_zero_switches_the_server_default_off(self) -> None:
        self.srv.ctx.thinking_budget = BUDGET
        self.srv.post("/v1/chat/completions", chat_body(thinking_budget=0))
        self.assertEqual(len(self.worker.calls), 1)

    def test_thinking_off_means_the_budget_does_nothing(self) -> None:
        self.srv.ctx.thinking_budget = BUDGET
        self.srv.post("/v1/chat/completions", chat_body(reasoning_effort="none", thinking_budget=10))
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(self.worker.calls[0]["max_new"], MAX_TOKENS)
        self.assertEqual(self.worker.calls[0]["prompt_ids"][-1], THINK_END)


class TestNoNote(BudgetCase):
    ctx_kwargs = {"thinking_budget": BUDGET, "thinking_budget_note": ""}

    def test_close_is_the_end_of_thinking_token_alone(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body())
        self.assertEqual(r["choices"][0]["message"]["reasoning_content"], self.thinking)
        self.assertEqual(r["choices"][0]["message"]["content"], ANSWER)
        self.assert_two_phases(close_ids=[THINK_END])


class TestBurstOvershoot(BudgetCase):
    """An engine that writes past max_new: the client and the next prompt get the same capped thinking."""
    worker_kwargs = {"burst": 16, "overshoot": 11}

    def test_sync_and_stream(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body())
        self.assertEqual(r["choices"][0]["message"]["reasoning_content"], self.reasoning)
        self.assertEqual(r["usage"]["completion_tokens"], self.expected_tokens())
        self.assert_two_phases()
        s = read_chat_stream(self.srv.post("/v1/chat/completions", chat_body(stream=True)))
        self.assertEqual(s["reasoning"], self.reasoning)
        self.assert_two_phases()
        a = read_anthropic_stream(self.srv.post("/v1/messages", anthropic_body(stream=True)))
        self.assertEqual(a["thinking"], self.reasoning)
        self.assert_two_phases()


class TestToolCallAfterClose(BudgetCase):
    worker_kwargs = {"tool_call": True}

    def test_chat_sync_and_stream(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body(tools=TOOLS))
        call = r["choices"][0]["message"]["tool_calls"][0]["function"]
        self.assertEqual((call["name"], json.loads(call["arguments"])), ("read_file", {"path": "a.py"}))
        self.assertEqual(r["choices"][0]["finish_reason"], "tool_calls")
        self.assert_two_phases()
        s = read_chat_stream(self.srv.post("/v1/chat/completions", chat_body(tools=TOOLS, stream=True)))
        self.assertEqual(s["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(s["finish"], "tool_calls")
        self.assertEqual(s["reasoning"], self.reasoning)

    def test_anthropic_and_responses(self) -> None:
        a_tools = [{"name": "read_file", "input_schema": TOOLS[0]["function"]["parameters"]}]
        r = self.srv.post("/v1/messages", anthropic_body(tools=a_tools))
        self.assertEqual([b["type"] for b in r["content"]], ["thinking", "tool_use"])
        self.assertEqual(r["content"][1]["input"], {"path": "a.py"})
        self.assertEqual(r["stop_reason"], "tool_use")
        s = read_anthropic_stream(self.srv.post("/v1/messages", anthropic_body(tools=a_tools, stream=True)))
        self.assertEqual((s["blocks"], s["tools"], s["stop"]), (["thinking", "tool_use"], ["read_file"], "tool_use"))
        r_tools = [{"type": "function", "name": "read_file", "parameters": TOOLS[0]["function"]["parameters"]}]
        o = self.srv.post("/v1/responses", responses_body(tools=r_tools))
        self.assertEqual([i["type"] for i in o["output"]], ["function_call"])
        self.assertEqual(json.loads(o["output"][0]["arguments"]), {"path": "a.py"})


class TestThinkingEndsByItself(BudgetCase):
    def run_with(self, think_len: int) -> Dict[str, Any]:
        self.worker.think_len = think_len
        return self.srv.post("/v1/chat/completions", chat_body())

    def test_well_inside_the_budget_is_one_generation_when_the_reply_fits(self) -> None:
        r = self.run_with(5)
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(r["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(r["usage"]["completion_tokens"], 5 + 1 + len(self.worker.answer_ids()))
        self.assertNotIn("thinking-budget", self.srv.log)

    def test_answer_cut_by_the_budget_is_continued_without_a_close(self) -> None:
        r = self.run_with(BUDGET - 10)  # the first generation ends 9 tokens into the answer
        msg = r["choices"][0]["message"]
        first, second = self.worker.calls
        self.assertEqual(msg["reasoning_content"], text_of([thinking_token(i) for i in range(BUDGET - 10)]))
        self.assertEqual(msg["content"], ANSWER)
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(second["prompt_ids"]), len(first["prompt_ids"]) + BUDGET)
        self.assertNotIn(NOTE, text_of(second["prompt_ids"]))
        self.assertEqual(second["max_new"], MAX_TOKENS - BUDGET)
        self.assertEqual(second["temperature"], first["temperature"])
        self.assertEqual(r["usage"]["completion_tokens"], BUDGET - 10 + 1 + len(self.worker.answer_ids()))
        self.assertIn("think_budget_hit=0", self.srv.log)

    def test_end_of_thinking_is_the_last_token_of_the_budget(self) -> None:
        r = self.run_with(BUDGET - 1)
        msg = r["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], text_of([thinking_token(i) for i in range(BUDGET - 1)]))
        self.assertEqual(msg["content"], ANSWER)
        self.assertEqual(self.worker.calls[1]["prompt_ids"][-1], THINK_END)
        self.assertEqual(self.worker.calls[1]["prompt_ids"].count(THINK_END), 1)  # the model's own, no second close
        self.assertIn("think_budget_hit=0", self.srv.log)

    def test_thinking_fills_the_budget_exactly_and_would_have_ended_next(self) -> None:
        r = self.run_with(BUDGET)  # </think> would have been token BUDGET + 1: the server writes the close instead
        self.assertEqual(r["choices"][0]["message"]["reasoning_content"], self.reasoning)
        self.assertEqual(self.worker.calls[1]["prompt_ids"][-len(self.close_ids):], self.close_ids)
        self.assertIn("think_budget_hit=1", self.srv.log)


class TestStopTokenDuringThinking(BudgetCase):
    worker_kwargs = {"stop_in_think_at": 12}

    def test_reply_ends_there(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body())
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        self.assertEqual(r["usage"]["completion_tokens"], 13)


class TestReopenedThinking(BudgetCase):
    """Rule: one forced close per reply. A block re-opened after it runs to max_tokens."""
    worker_kwargs = {"reopen": True}

    def test_no_second_close(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body())
        self.assertEqual(len(self.worker.calls), 2)
        self.assertEqual(r["choices"][0]["finish_reason"], "length")
        self.assertEqual(r["usage"]["completion_tokens"], MAX_TOKENS)
        self.assertTrue(r["choices"][0]["message"]["reasoning_content"].startswith(self.reasoning))


class TestWindowReserve(BudgetCase):
    """A budget larger than the room left: thinking still leaves the answer its allowance."""
    ctx_kwargs = {"thinking_budget": 1_000_000, "thinking_budget_note": NOTE}

    def prompt_len(self) -> int:
        return len(FakeTokenizer().apply_chat_template([{"role": "user", "content": "hi"}]))

    def test_max_tokens_keeps_the_answer_allowance(self) -> None:
        r = self.srv.post("/v1/chat/completions", chat_body())
        first, second = self.worker.calls
        self.assertEqual(first["max_new"], MAX_TOKENS - serve.THINK_BUDGET_MIN_ANSWER_TOKENS)
        self.assertEqual(second["max_new"], serve.THINK_BUDGET_MIN_ANSWER_TOKENS - len(self.close_ids))
        self.assertEqual(r["choices"][0]["message"]["content"], ANSWER)
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")

    def test_near_the_end_of_the_window(self) -> None:
        room = 3000
        self.srv.ctx.max_seq = self.prompt_len() + serve.CONTEXT_MARGIN_TOKENS + room
        for path, body in (("/v1/chat/completions", chat_body(max_completion_tokens=32768)),
                           ("/v1/messages", anthropic_body(max_tokens=32768)),
                           ("/v1/responses", responses_body(max_output_tokens=32768))):
            self.srv.post(path, body)
            first, second = self.worker.calls
            # The allowance does not fit twice into 3,000: thinking and the answer get half each
            self.assertEqual(first["max_new"], room // 2, path)
            self.assertEqual(second["max_new"], room - room // 2 - len(self.close_ids), path)

    def test_no_room_at_all(self) -> None:
        self.srv.ctx.max_seq = self.prompt_len() + serve.CONTEXT_MARGIN_TOKENS + 1
        r = self.srv.post("/v1/chat/completions", chat_body())
        self.assertEqual([c["max_new"] for c in self.worker.calls], [1])
        self.assertEqual(r["choices"][0]["finish_reason"], "length")

    def test_note_is_left_out_when_it_would_take_the_answers_last_tokens(self) -> None:
        room = 6
        self.srv.ctx.max_seq = self.prompt_len() + serve.CONTEXT_MARGIN_TOKENS + room
        self.srv.post("/v1/chat/completions", chat_body())
        first, second = self.worker.calls
        self.assertEqual(second["prompt_ids"], first["prompt_ids"] + [thinking_token(i) for i in range(room // 2)] + [THINK_END])
        self.assertEqual(second["max_new"], room - room // 2 - 1)

    def test_no_close_when_it_would_take_the_last_token(self) -> None:
        room = 2  # one thinking token, then one token left: a close there would leave the answer nothing
        self.srv.ctx.max_seq = self.prompt_len() + serve.CONTEXT_MARGIN_TOKENS + room
        r = self.srv.post("/v1/chat/completions", chat_body())
        first, second = self.worker.calls
        self.assertEqual(second["prompt_ids"], first["prompt_ids"] + [thinking_token(0)])
        self.assertEqual((first["max_new"], second["max_new"]), (1, 1))
        self.assertEqual(r["usage"]["completion_tokens"], room)  # never past the window
        self.assertEqual(r["choices"][0]["finish_reason"], "length")


class TestAnthropicStreamStopSequence(unittest.TestCase):
    """Stop match must stop consumption at once: no trailing billing, generator closed early."""

    def test_breaks_outer_loop_and_bills_only_consumed(self) -> None:
        text = "hi STOP trailing " + ("x" * 500)
        # thinking 5 tokens + THINK_END, then text tokens, then STOP.
        script = [ord("t")] * 5 + [THINK_END] + ids_of(text) + [STOP]

        class Worker(FakeWorker):
            def script(self, prompt_ids, max_new):  # type: ignore[override]
                return list(script)

        worker = Worker(burst=7)
        srv = Server(serve, worker)
        try:
            r = read_anthropic_stream(srv.post("/v1/messages", anthropic_body(stream=True, stop_sequences=["STOP"])))
        finally:
            srv.close()
        # Consumed = thinking(5)+THINK_END(1)+text up to and incl. token completing "STOP".
        # text = "hi STOP..." -> ids: h i space S T O P  => 5+1+7 = 13
        self.assertEqual(r["text"], "hi ")
        self.assertEqual(r["stop"], "stop_sequence")
        self.assertEqual(r["output_tokens"], 13)
        self.assertGreaterEqual(worker.closed_early, 1)
        self.assertFalse(worker.lock.locked())


class TestCancel(unittest.TestCase):
    def test_dropping_the_reply_closes_the_generation_and_starts_no_other(self) -> None:
        worker = FakeWorker()
        ctx = serve.ServerContext(worker=worker, tokenizer=FakeTokenizer(), model_id="fake", default_reasoning_effort="low",
                                  default_max_tokens=MAX_TOKENS, backend_desc="fake", max_seq=MAX_SEQ)
        gen = ctx.stream_reply([1, 2, 3], MAX_TOKENS, (BUDGET, 0.7))
        self.assertEqual(next(iter(gen))[0], "tokens")
        gen.close()
        self.assertEqual((len(worker.calls), worker.closed_early), (1, 1))
        self.assertFalse(worker.lock.locked())


def git_output(*args: str) -> Optional[str]:
    try:
        return subprocess.run(["git", "-C", str(TOOLS_DIR.parent), *args],
                              capture_output=True, text=True, encoding="utf-8", check=True).stdout
    except Exception:
        return None


def load_baseline() -> Any:
    """tools/serve.py as it was before this change. Skips the calling test when git cannot give it."""
    base = next((b.strip() for b in (git_output("merge-base", "HEAD", ref) for ref in BASELINE_REFS) if b), None)
    src = git_output("show", f"{base}:tools/serve.py") if base else None
    if not src:
        raise unittest.SkipTest(f"no merge base with {', '.join(BASELINE_REFS)} is available from git here")
    spec = importlib.util.spec_from_loader("serve_baseline", loader=None)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["serve_baseline"] = mod
    exec(compile(src, "serve_baseline.py", "exec"), mod.__dict__)
    if hasattr(mod.ServerContext, "stream_reply"):
        raise unittest.SkipTest(f"the merge base {base[:7]} already has the thinking budget: nothing older to compare with")
    return mod


class TestBudgetOffIsTheOldServer(unittest.TestCase):
    """No budget anywhere: same engine requests and same reply bytes as the server before this change."""

    REQUESTS = [
        ("/v1/chat/completions", chat_body()),
        ("/v1/chat/completions", chat_body(stream=True, stream_options={"include_usage": True})),
        ("/v1/chat/completions", chat_body(tools=TOOLS, temperature=0.3, seed=5, qwen4_mode="nospec", stop=["zz"])),
        ("/v1/chat/completions", chat_body(reasoning_effort="none", stream=True)),
        ("/v1/messages", anthropic_body()),
        ("/v1/messages", anthropic_body(stream=True)),
        ("/v1/responses", responses_body()),
        ("/v1/responses", responses_body(stream=True)),
    ]
    VOLATILE = re.compile(r'(chatcmpl-|msg_|resp_|call_|fc_)[0-9a-f]+|"created(_at)?": \d+')

    def record(self, module: Any, worker_kwargs: Dict[str, Any]) -> List[Any]:
        out: List[Any] = []
        srv = Server(module, FakeWorker(**worker_kwargs))
        try:
            for path, body in self.REQUESTS:
                reply = srv.post(path, body)
                out.append((self.VOLATILE.sub("X", json.dumps(reply)), list(srv.worker.calls),
                            [line for line in srv.log.splitlines() if line.startswith("[gen]")]))
        finally:
            srv.close()
        return out

    def test_same_as_baseline(self) -> None:
        baseline = load_baseline()
        for worker_kwargs in ({}, {"think_len": 30}, {"think_len": 30, "tool_call": True}, {"stop_in_think_at": 12}):
            old = self.record(baseline, worker_kwargs)
            new = self.record(serve, worker_kwargs)
            self.assertEqual(old, new, worker_kwargs)
            self.assertTrue(all(len(calls) == 1 for _, calls, _ in new))

    def test_budget_off_returns_the_workers_own_generator(self) -> None:
        worker = FakeWorker()
        ctx = serve.ServerContext(worker=worker, tokenizer=FakeTokenizer(), model_id="fake", default_reasoning_effort="low",
                                  default_max_tokens=MAX_TOKENS, backend_desc="fake", max_seq=MAX_SEQ)
        self.assertIsNone(ctx.extract_thinking_budget({}, True))
        gen = ctx.stream_reply([1, 2, 3], 9, None, mode="nospec", temperature=0.5, top_p=0.9, top_k=3, seed=4)
        self.assertEqual(gen.gi_code, FakeWorker.stream_tokens.__code__)
        list(gen)
        self.assertEqual(worker.calls, [{"prompt_ids": [1, 2, 3], "max_new": 9, "stop_ids": ctx.stop_ids, "mode": "nospec",
                                         "temperature": 0.5, "top_p": 0.9, "top_k": 3, "seed": 4}])


if __name__ == "__main__":
    unittest.main(verbosity=2)
