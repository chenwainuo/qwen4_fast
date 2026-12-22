"""Tool-call contract tests — see docs/tool-call-contract.md.

A captured tool-call block is structured into tool_calls / function_call /
tool_use only when the request declared that function name. Everything else —
no tools declared, a function nobody declared, a block that does not parse —
is the model's text: it is passed through verbatim in content, counted in the
[gen] line, and gets one [warn] line. finish_reason stays "stop" (or
end_turn / completed), never "tool_calls" for text.
"""

import io
import json
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock, patch

from tools.serve import TAG_TC_END, TAG_TC_START, ServerContext, ToolCallGate, make_handler


def ids(text):
    return list(map(ord, text))


# Fake tokenizer: special ids decode to their literal tags (the same strings the
# real Qwen4 tokenizer produces) so passthrough text stays assertable; every
# other id is one character.
TC_START = TAG_TC_START
TC_END = TAG_TC_END
SPECIAL = {501: TC_START, 502: TC_END}


def fake_decode(id_list, **kw):
    return "".join(SPECIAL.get(i, chr(i)) for i in id_list)


TOOL = [501, *ids("<function=demo></function>"), 502]
MALFORMED = [501, *ids("private"), 502]
RAW_TOOL = TC_START + "<function=demo></function>" + TC_END
RAW_MALFORMED = TC_START + "private" + TC_END

DEMO = {"type": "function", "function": {"name": "demo", "parameters": {"type": "object", "properties": {}}}}
OTHER = {"type": "function", "function": {"name": "other", "parameters": {"type": "object", "properties": {}}}}
ANTH_DEMO = {"name": "demo", "description": "d", "input_schema": {"type": "object", "properties": {}}}
ANTH_OTHER = {"name": "other", "description": "d", "input_schema": {"type": "object", "properties": {}}}


def base_ctx(events):
    ctx = Mock(stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
               id_think_start=601, id_think_end=602, model_id="model")
    ctx.tokenizer = SimpleNamespace(decode=fake_decode)

    def factory(*args, **kwargs):
        def gen():
            for ev in events:
                yield ev
        return gen()
    ctx.stream_reply.side_effect = factory
    return ctx


# ---------------------------------------------------------------- chat

def run_chat(tokens, tools, stream, stop_strings=()):
    events = [("tokens", tokens), ("done", {"completion_tokens": 20})]
    ctx = base_ctx(events)
    handler = Mock()
    handler._peer_closed.return_value = False
    with redirect_stderr(io.StringIO()) as log:
        if stream:
            out = []
            handler.wfile = io.BytesIO()
            handler._send_sse = lambda obj: out.append(obj) or True
            make_handler(ctx)._handle_stream(
                handler, "id", 0, "model", [1], 1, 128, False, tools, list(stop_strings), True)
            deltas = [e["choices"][0]["delta"] for e in out if e.get("choices")]
            content = "".join(d.get("content", "") for d in deltas)
            tcs = [tc for d in deltas for tc in d.get("tool_calls", [])]
            finish = [e["choices"][0]["finish_reason"] for e in out if e.get("choices")][-1]
        else:
            sent = []
            handler._send_json = lambda code, obj: sent.append((code, obj))
            make_handler(ctx)._handle_non_stream(
                handler, "id", 0, "model", [1], 1, 128, False, tools, list(stop_strings))
            choice = sent[0][1]["choices"][0]
            content = choice["message"]["content"]
            tcs = choice["message"].get("tool_calls", [])
            finish = choice["finish_reason"]
    return content, tcs, finish, log.getvalue()


class ChatContractTests(unittest.TestCase):
    def check(self, tokens, tools, expected_content, counter=None, warn=None, tools_n=None, calls=0):
        for stream in (False, True):
            with self.subTest(stream=stream):
                content, tcs, finish, log = run_chat(tokens, tools, stream)
                self.assertEqual(content, expected_content)
                self.assertEqual([c["function"]["name"] for c in tcs], ["demo"] * calls)
                self.assertEqual(finish, "tool_calls" if calls else "stop")
                self.assertIn(f"tool_calls={calls} ", log)
                if tools_n is not None:
                    self.assertIn(f"tools={tools_n} ", log)
                if counter:
                    self.assertIn(f"{counter}=1", log)
                if warn:
                    self.assertIn(f"[warn] {warn} req=", log)
                else:
                    self.assertNotIn("[warn]", log)

    def test_no_tools_tag_is_text(self):
        self.check(ids("hi ") + TOOL, None, "hi " + RAW_TOOL,
                   "tc_text_no_tools", "tool_call_text_without_tools", tools_n=0)

    def test_undeclared_function_is_text(self):
        self.check(ids("hi ") + TOOL, [OTHER], "hi " + RAW_TOOL,
                   "tc_undeclared_fn", "tool_call_undeclared_fn", tools_n=1)

    def test_declared_but_unparseable_is_text(self):
        self.check(ids("hi ") + MALFORMED, [DEMO], "hi " + RAW_MALFORMED,
                   "tool_parse_failed", "tool_call_parse_failed", tools_n=1)

    def test_declared_function_structures(self):
        self.check(ids("hi ") + TOOL, [DEMO], "hi ", tools_n=1, calls=1)

    def test_rejected_tool_blocks_keep_text_order(self):
        for tokens, raw in [(MALFORMED, RAW_MALFORMED), ([501, 502], TC_START + TC_END),
                            ([501, *ids("<function=demo><parameter=x>1"), 502],
                             TC_START + "<function=demo><parameter=x>1" + TC_END)]:
            with self.subTest(raw=raw):
                self.check(ids("before") + tokens + ids("after"), [DEMO], "before" + raw + "after",
                           "tool_parse_failed", "tool_call_parse_failed")
        self.check(ids("before") + TOOL + ids("after"), [OTHER], "before" + RAW_TOOL + "after",
                   "tc_undeclared_fn", "tool_call_undeclared_fn")

    def test_unclosed_tool_blocks_keep_raw_text(self):
        for tokens, raw in [([501], TC_START), (TOOL[:-1], RAW_TOOL[:-len(TC_END)])]:
            with self.subTest(raw=raw):
                self.check(ids("before") + tokens, [DEMO], "before" + raw,
                           "tool_parse_failed", "tool_call_parse_failed")

    def test_stop_keeps_earlier_calls_and_skips_later_calls(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                text, calls, finish, _ = run_chat(TOOL + ids("okSTOP") + TOOL, [DEMO], stream, ["STOP"])
                self.assertEqual((text, len(calls), finish), ("ok", 1, "tool_calls"))

    def test_stop_strings_across_rejected_tool_text(self):
        cases = [
            (ids("okpre") + MALFORMED + TOOL, "pre" + TC_START[:3], "ok"),
            (ids("ok") + MALFORMED + TOOL, "iva", "ok" + TC_START + "pr"),
            (ids("ok") + MALFORMED + ids("tail") + TOOL, TC_END[-3:] + "tai", "ok" + TC_START + "private" + TC_END[:-3]),
            (ids("okpre") + [501], "pre" + TC_START[:3], "ok"),
            (ids("ok") + MALFORMED, TC_END + "tail", "ok" + RAW_MALFORMED),
        ]
        for stream in (False, True):
            for tokens, stop, expected in cases:
                with self.subTest(stream=stream, stop=stop):
                    text, calls, finish, _ = run_chat(tokens, [DEMO], stream, [stop])
                    self.assertEqual(text, expected)
                    self.assertEqual(calls, [])
                    self.assertEqual(finish, "stop")


# ---------------------------------------------------------------- /v1/responses

def run_responses(tokens, tools, stream):
    events = [("tokens", tokens), ("done", {"completion_tokens": 9})]
    ctx = base_ctx(events)
    ctx.encode_chat.return_value = ([1], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None
    handler = Mock()
    handler._peer_closed.return_value = False
    body = {"input": "test", "max_output_tokens": 128}
    if tools is not None:
        body["tools"] = tools
    with redirect_stderr(io.StringIO()) as log:
        if stream:
            out = []
            handler._send_sse_event = lambda name, obj: out.append(obj) or True
            make_handler(ctx)._handle_openai_responses(handler, {**body, "stream": True})
            resp = [e for e in out if e.get("type") == "response.completed"][-1]["response"]
        else:
            sent = []
            handler._send_json = lambda code, obj: sent.append((code, obj))
            make_handler(ctx)._handle_openai_responses(handler, body)
            resp = sent[0][1]
    return (resp["output_text"], [it["type"] for it in resp["output"]], log.getvalue())


class ResponsesContractTests(unittest.TestCase):
    def check(self, tokens, tools, expected_text, expected_types, counter=None, warn=None, calls=0):
        for stream in (False, True):
            with self.subTest(stream=stream):
                text, types, log = run_responses(tokens, tools, stream)
                self.assertEqual(text, expected_text)
                self.assertEqual(types, expected_types)
                self.assertIn(f"tool_calls={calls} ", log)
                if counter:
                    self.assertIn(f"{counter}=1", log)
                if warn:
                    self.assertIn(f"[warn] {warn} req=", log)
                else:
                    self.assertNotIn("[warn]", log)

    def test_no_tools_tag_is_text(self):
        self.check(ids("hi ") + TOOL, None, "hi " + RAW_TOOL, ["message"],
                   "tc_text_no_tools", "tool_call_text_without_tools")

    def test_undeclared_function_is_text(self):
        self.check(ids("hi ") + TOOL, [OTHER], "hi " + RAW_TOOL, ["message"],
                   "tc_undeclared_fn", "tool_call_undeclared_fn")

    def test_declared_but_unparseable_is_text(self):
        self.check(ids("hi ") + MALFORMED, [DEMO], "hi " + RAW_MALFORMED, ["message"],
                   "tool_parse_failed", "tool_call_parse_failed")

    def test_declared_function_structures(self):
        self.check(ids("hi ") + TOOL, [DEMO], "hi ", ["message", "function_call"], calls=1)

    def test_rejected_blocks_preserve_text_and_prior_call(self):
        for block in (MALFORMED, [501, 502], [501, *ids("<function=demo><parameter=x>1"), 502]):
            with self.subTest(block=block):
                self.check(ids("a") + TOOL + ids("b") + block + ids("c"), [DEMO],
                           "ab" + fake_decode(block) + "c", ["message", "function_call", "message"],
                           "tool_parse_failed", "tool_call_parse_failed", calls=1)

    def test_unclosed_tool_is_literal_even_with_parseable_body(self):
        for fragment in ([501], TOOL[:-1], [501, *ids("<function=demo><parameter=x>partial")]):
            with self.subTest(fragment=fragment):
                self.check(TOOL + fragment, [DEMO], fake_decode(fragment), ["function_call", "message"],
                           "tool_parse_failed", "tool_call_parse_failed", calls=1)


# ---------------------------------------------------------------- /v1/messages (Anthropic)

def run_anthropic(tokens, tools, stream, stop_sequences=()):
    events = [("tokens", tokens), ("done", {"completion_tokens": 9})]
    ctx = base_ctx(events)
    ctx.encode_chat.return_value = ([1, 2, 3], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None
    handler = Mock()
    handler._peer_closed.return_value = False
    body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 128,
            "stop_sequences": list(stop_sequences)}
    if tools is not None:
        body["tools"] = tools
    with redirect_stderr(io.StringIO()) as log:
        if stream:
            handler._send_sse_event = Mock(side_effect=lambda name, obj: True)
            make_handler(ctx)._handle_anthropic_messages(handler, {**body, "stream": True})
            evts = [(c.args[0], c.args[1]) for c in handler._send_sse_event.call_args_list]
            text = "".join(e[1]["delta"].get("text", "") for e in evts
                           if e[0] == "content_block_delta")
            kinds = [e[1]["content_block"]["type"] for e in evts if e[0] == "content_block_start"]
            stop = [e[1]["delta"].get("stop_reason") for e in evts if e[0] == "message_delta"][0]
        else:
            sent = []
            handler._send_json = lambda code, obj: sent.append((code, obj))
            make_handler(ctx)._handle_anthropic_messages(handler, body)
            msg = sent[0][1]
            text = "".join(b.get("text", "") for b in msg["content"])
            kinds = [b["type"] for b in msg["content"]]
            stop = msg["stop_reason"]
    return text, kinds, stop, log.getvalue()


class AnthropicContractTests(unittest.TestCase):
    def check(self, tokens, tools, expected_text, expected_kinds, expected_stop, counter=None, warn=None, calls=0):
        for stream in (False, True):
            with self.subTest(stream=stream):
                text, kinds, stop, log = run_anthropic(tokens, tools, stream)
                self.assertEqual(text, expected_text)
                self.assertEqual(kinds, expected_kinds)
                self.assertEqual(stop, expected_stop)
                self.assertIn(f"tool_calls={calls} ", log)
                if counter:
                    self.assertIn(f"{counter}=1", log)
                if warn:
                    self.assertIn(f"[warn] {warn} req=", log)
                else:
                    self.assertNotIn("[warn]", log)

    def test_no_tools_tag_is_text(self):
        self.check(ids("hi ") + TOOL, None, "hi " + RAW_TOOL, ["text"], "end_turn",
                   "tc_text_no_tools", "tool_call_text_without_tools")

    def test_undeclared_function_is_text(self):
        self.check(ids("hi ") + TOOL, [ANTH_OTHER], "hi " + RAW_TOOL, ["text"], "end_turn",
                   "tc_undeclared_fn", "tool_call_undeclared_fn")

    def test_declared_but_unparseable_is_text(self):
        self.check(ids("hi ") + MALFORMED, [ANTH_DEMO], "hi " + RAW_MALFORMED, ["text"], "end_turn",
                   "tool_parse_failed", "tool_call_parse_failed")

    def test_declared_function_structures(self):
        self.check(ids("hi ") + TOOL, [ANTH_DEMO], "hi ", ["text", "tool_use"], "tool_use", calls=1)

    def test_rejected_tool_blocks_keep_text_order(self):
        for tokens, raw in [(MALFORMED, RAW_MALFORMED), ([501, 502], TC_START + TC_END),
                            ([501, *ids("<function=demo><parameter=x>1"), 502],
                             TC_START + "<function=demo><parameter=x>1" + TC_END)]:
            with self.subTest(raw=raw):
                self.check(ids("before") + tokens + ids("after"), [ANTH_DEMO], "before" + raw + "after",
                           ["text"], "end_turn", "tool_parse_failed", "tool_call_parse_failed")
        self.check(ids("before") + TOOL + ids("after"), [ANTH_OTHER], "before" + RAW_TOOL + "after",
                   ["text"], "end_turn", "tc_undeclared_fn", "tool_call_undeclared_fn")

    def test_unclosed_tool_blocks_keep_raw_text(self):
        for tokens, raw in [([501], TC_START), (TOOL[:-1], RAW_TOOL[:-len(TC_END)])]:
            with self.subTest(raw=raw):
                self.check(ids("before") + tokens, [ANTH_DEMO], "before" + raw,
                           ["text"], "end_turn", "tool_parse_failed", "tool_call_parse_failed")

    def test_rejected_tool_between_text_and_valid_call(self):
        self.check(ids("before") + TOOL + ids("mid") + MALFORMED + ids("after"), [ANTH_DEMO],
                   "beforemid" + RAW_MALFORMED + "after", ["text", "tool_use", "text"],
                   "tool_use", "tool_parse_failed", "tool_call_parse_failed", calls=1)

    def test_stop_sequences_across_rejected_tool_text(self):
        cases = [
            (ids("okpre") + MALFORMED + TOOL, "pre" + TC_START[:3], "ok", "stop_sequence"),
            (ids("ok") + MALFORMED + TOOL, "iva", "ok" + TC_START + "pr", "stop_sequence"),
            (ids("ok") + MALFORMED + ids("tail") + TOOL, TC_END[-3:] + "tai", "ok" + TC_START + "private" + TC_END[:-3], "stop_sequence"),
            (ids("okpre") + [501], "pre" + TC_START[:3], "ok", "stop_sequence"),
            (ids("ok") + MALFORMED, TC_END + "tail", "ok" + RAW_MALFORMED, "end_turn"),
        ]
        for stream in (False, True):
            for tokens, stop, expected, reason in cases:
                with self.subTest(stream=stream, stop=stop):
                    text, kinds, finish, _ = run_anthropic(tokens, [ANTH_DEMO], stream, [stop])
                    self.assertEqual(text, expected)
                    self.assertNotIn("tool_use", kinds)
                    self.assertEqual(finish, reason)


# ---------------------------------------------------------------- ToolCallGate unit

class ToolCallGateTests(unittest.TestCase):
    def test_no_tools_never_captures(self):
        gate = ToolCallGate(None)
        self.assertEqual(gate.names, set())
        self.assertFalse(gate.active)

    def test_undeclared_function_counted(self):
        gate = ToolCallGate([OTHER])
        parsed, raw = gate.parse("<function=demo></function>")
        self.assertIsNone(parsed)
        self.assertEqual(raw, RAW_TOOL)
        self.assertEqual(gate.counts["tc_undeclared_fn"], 1)

    def test_parse_failure_counted_unclosed_without_end_tag(self):
        gate = ToolCallGate([DEMO])
        parsed, raw = gate.parse("not a tool call", closed=False)
        self.assertIsNone(parsed)
        self.assertEqual(raw, TC_START + "not a tool call")
        self.assertEqual(gate.counts["tool_parse_failed"], 1)

    def test_declared_function_parses(self):
        gate = ToolCallGate([DEMO])
        parsed, raw = gate.parse("<function=demo><parameter=x>1</parameter></function>")
        self.assertEqual(parsed["function"]["name"], "demo")
        self.assertEqual(json.loads(parsed["function"]["arguments"]), {"x": 1})
        self.assertEqual(raw, "")

    def test_complete_tolerated_templates(self):
        cases = [
            ("<function=demo></function>", {}),
            ("<function=demo>", {}),
            ("<function=demo>\n<parameter=x>\n1\n</parameter>\n", {"x": 1}),
            ('{"name":"demo","arguments":{"x":1}}', {"x": 1}),
            (json.dumps({"name": "demo", "arguments": '{"x":1}'}), {"x": 1}),
        ]
        for body, args in cases:
            with self.subTest(body=body):
                gate = ToolCallGate([DEMO])
                parsed, raw = gate.parse(body)
                self.assertEqual(json.loads(parsed["function"]["arguments"]), args)
                self.assertEqual(raw, "")

    def test_only_complete_parameters_and_body_parse(self):
        for body in ("", "<function=demo><parameter=x>1</function>",
                     "<function=demo><parameter=x>1</parameter><parameter=y>",
                     "<function=demo><parameter=x>1</parameter>garbage</function>",
                     "prefix<function=demo></function>", "<function=demo></function>suffix",
                     json.dumps({"name": "demo", "arguments": '{"x":'}),
                     json.dumps({"name": "demo", "arguments": []})):
            with self.subTest(body=body):
                gate = ToolCallGate([DEMO])
                self.assertEqual(gate.parse(body), (None, TC_START + body + TC_END))
                self.assertEqual(gate.counts["tool_parse_failed"], 1)
        gate = ToolCallGate([DEMO])
        self.assertEqual(gate.parse("<function=demo></function>", closed=False),
                         (None, TC_START + "<function=demo></function>"))

    def test_warn_line_format(self):
        gate = ToolCallGate(None)
        gate.note("tc_text_no_tools", "abc")
        with redirect_stderr(io.StringIO()) as log:
            gate.warn("req-1", 3)
        self.assertEqual(log.getvalue(),
                         "[warn] tool_call_text_without_tools req=req-1 count=1 text_chars=3\n")


# ---------------------------------------------------------------- two-phase stats (anomaly B)

class ThinkingBudgetStatsTests(unittest.TestCase):
    def test_phase_without_stats_excluded_and_warned(self):
        # Phase 1 ends on the thinking loop guard: its "done" event never arrives
        # (ram.sh anomaly B). Its 100 tokens must stay out of the rate denominators.
        worker = Mock()

        def phase1():
            yield ("tokens", [11] * 100)

        def phase2():
            yield ("tokens", [22] * 10)
            yield ("done", {"completion_tokens": 10, "prefill_tps": 100.0,
                            "decode_tps": 10.0, "avg_accept": 1.5})

        worker.stream_tokens.side_effect = [phase1(), phase2()]
        ctx = ServerContext(worker=worker, tokenizer=Mock(), model_id="m",
                            default_reasoning_effort="medium", default_max_tokens=512,
                            backend_desc="t", thinking_loop_note="")
        with patch("tools.serve.detect_thinking_loop", return_value=1), \
                redirect_stderr(io.StringIO()) as log:
            events = list(ctx._stream_reply_budgeted(
                [1], 1000, (200, 0.0), None, 0.0, 1.0, 0, None, loop_guard=True))
        done = events[-1][1]
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(done["completion_tokens"], 111)
        # Only the timed phase counts: 10 tokens / 1.0 s (old bug: 110 tokens / 1.0 s).
        self.assertAlmostEqual(done["decode_tps"], 10.0)
        self.assertAlmostEqual(done["avg_accept"], 1.5)
        self.assertIn("[warn] phase_stats_missing phases=1/2 tokens=100", log.getvalue())
        self.assertIn("think_budget_hit=1", log.getvalue())
        self.assertIn("phase1_hit_max_new=0", log.getvalue())


if __name__ == "__main__":
    unittest.main()
