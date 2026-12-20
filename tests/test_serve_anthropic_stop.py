import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import StopSequenceFilter, make_handler


def ids(text):
    return list(map(ord, text))


def ids_utf8(text):
    # One token per UTF-8 byte, like a real BPE token for a multi-byte char.
    return list(text.encode("utf-8"))


TOOL = [501, *ids("<function=demo></function>"), 502]

# The contract (docs/tool-call-contract.md): a captured block is structured into
# tool_use only when the request declared that function. Tool-call tests
# therefore declare `demo` in Anthropic tool format.
ANTH_TOOLS = [{"name": "demo", "description": "d",
               "input_schema": {"type": "object", "properties": {}}}]


def make_ctx(stream_events):
    ctx = Mock(
        stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
        id_think_start=601, id_think_end=602, model_id="model",
    )
    def _decode(i, **kw):
        # Real tokenizer decodes byte-token ids to UTF-8 text with replacement for splits.
        return bytes(i).decode("utf-8", errors="replace")
    ctx.tokenizer = SimpleNamespace(decode=_decode)
    ctx.encode_chat.side_effect = lambda msgs, tools, body: ([1, 2, 3], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None

    closed = {"closed": False}

    def factory(*args, **kwargs):
        def gen():
            try:
                yield from stream_events
            finally:
                closed["closed"] = True
        return gen()
    ctx.stream_reply.side_effect = factory
    return ctx, closed


def run_sync(chunks_events, stop_sequences):
    ctx, closed = make_ctx(chunks_events)
    handler = Mock()
    handler._peer_closed.return_value = False
    sent = []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    make_handler(ctx)._handle_anthropic_messages(
        handler, {"messages": [{"role": "user", "content": "hi"}], "tools": ANTH_TOOLS,
                  "max_tokens": 128, "stop_sequences": stop_sequences})
    return sent[0][1], closed


def run_stream(bursts, stop_sequences):
    events = [("tokens", b) for b in bursts] + [("done", {"completion_tokens": 9})]
    ctx, closed = make_ctx(events)
    handler = Mock()
    handler._send_sse_event = Mock(side_effect=lambda name, obj: True)
    handler._peer_closed.return_value = False
    make_handler(ctx)._handle_anthropic_messages(
        handler, {"messages": [{"role": "user", "content": "hi"}], "tools": ANTH_TOOLS, "stream": True,
                  "max_tokens": 128, "stop_sequences": stop_sequences})
    sent = handler._send_sse_event.call_args_list
    evts = [(c.args[0], c.args[1]) for c in sent]
    return evts, closed


def text_of_stream(evts):
    return "".join(e[1]["delta"].get("text", "") for e in evts if e[0] == "content_block_delta")


def message_delta(evts):
    for name, obj in evts:
        if name == "message_delta":
            return obj
    return None


class StopSequenceFilterTests(unittest.TestCase):
    def test_split_across_pieces(self):
        f = StopSequenceFilter(["STOP"])
        self.assertEqual(f.feed("okST"), "ok")
        self.assertEqual(f.feed("OPtail"), "")
        self.assertEqual(f.matched, "STOP")

    def test_partial_prefix_flushed_at_end(self):
        f = StopSequenceFilter(["STOP"])
        self.assertEqual(f.feed("okST"), "ok")
        self.assertEqual(f.flush(), "ST")
        self.assertIsNone(f.matched)


class MalformedStopSequencesTests(unittest.TestCase):
    def _run(self, stop_sequences):
        ctx, closed = make_ctx([("tokens", ids("hi")), ("done", {})])
        handler = Mock()
        handler._peer_closed.return_value = False
        sent = []
        handler._send_json = lambda code, obj: sent.append((code, obj))
        body = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 128}
        if stop_sequences != "__missing__":
            body["stop_sequences"] = stop_sequences
        make_handler(ctx)._handle_anthropic_messages(handler, body)
        return sent, ctx, closed

    def test_non_list_rejected_before_generation(self):
        for bad in ("STOP", 123, {"a": 1}):
            sent, ctx, _ = self._run(bad)
            self.assertEqual(sent[0][0], 400, bad)
            ctx.stream_reply.assert_not_called()

    def test_non_string_or_empty_entries_rejected(self):
        for bad in ([123], [""], ["ok", ""], [None], ["ok", 7]):
            sent, ctx, _ = self._run(bad)
            self.assertEqual(sent[0][0], 400, bad)
            ctx.stream_reply.assert_not_called()

    def test_valid_list_and_missing_accepted(self):
        for good in ([], ["STOP"], "__missing__"):
            sent, ctx, _ = self._run(good)
            self.assertEqual(sent[0][0], 200, good)
            ctx.stream_reply.assert_called()


class AnthropicSyncStopTests(unittest.TestCase):
    def test_stop_truncates_and_reports(self):
        body, _ = run_sync([("tokens", ids("okSTOPmore")), ("done", {})], ["STOP"])
        self.assertEqual(body["content"], [{"type": "text", "text": "ok"}])
        self.assertEqual(body["stop_reason"], "stop_sequence")
        self.assertEqual(body["stop_sequence"], "STOP")

    def test_stop_suppresses_later_tool(self):
        body, _ = run_sync(
            [("tokens", ids("okSTOP") + TOOL), ("done", {})], ["STOP"])
        self.assertEqual(body["content"], [{"type": "text", "text": "ok"}])
        self.assertEqual(body["stop_reason"], "stop_sequence")

    def test_stop_in_tool_args_not_matched(self):
        tool = [501, *ids("<function=demo><parameter=x>STOP</parameter></function>"), 502]
        body, _ = run_sync([("tokens", tool), ("done", {})], ["STOP"])
        self.assertEqual(body["stop_reason"], "tool_use")
        self.assertEqual(body["content"][0]["input"], {"x": "STOP"})

    def test_immediate_stop_usage_and_close(self):
        # Stop fires mid-burst: usage counts only consumed tokens, generator closed.
        body, closed = run_sync(
            [("tokens", ids("okSTOPmore")), ("tokens", ids("later")), ("done", {"completion_tokens": 99})],
            ["STOP"])
        self.assertEqual(body["content"], [{"type": "text", "text": "ok"}])
        self.assertEqual(body["usage"]["output_tokens"], 6)
        self.assertTrue(closed["closed"])

    def test_stop_split_across_bursts_sync(self):
        body, closed = run_sync(
            [("tokens", ids("okST")), ("tokens", ids("OPtail")), ("done", {"completion_tokens": 99})],
            ["STOP"])
        self.assertEqual(body["content"], [{"type": "text", "text": "ok"}])
        self.assertEqual(body["usage"]["output_tokens"], 6)
        self.assertTrue(closed["closed"])

    def test_utf8_safe_stop_sync(self):
        # 'é' is 2 UTF-8 bytes; tokens are single bytes, decoder must reassemble.
        toks = ids_utf8("caf\xe9STOPx")
        body, _ = run_sync([("tokens", toks), ("done", {"completion_tokens": 99})], ["STOP"])
        self.assertEqual(body["content"], [{"type": "text", "text": "caf\xe9"}])
        self.assertEqual(body["stop_reason"], "stop_sequence")

    def test_tool_before_stop_preserved_after_dropped(self):
        tool = [501, *ids("<function=demo></function>"), 502]
        body, _ = run_sync(
            [("tokens", tool + ids("midSTOP") + TOOL), ("done", {})], ["STOP"])
        kinds = [b["type"] for b in body["content"]]
        self.assertEqual(kinds.count("tool_use"), 1)
        self.assertEqual(body["stop_reason"], "stop_sequence")

    def test_stop_in_thinking_not_matched(self):
        toks = [601, *ids("STOP"), 602, *ids("hi")]
        body, _ = run_sync([("tokens", toks), ("done", {})], ["STOP"])
        self.assertEqual(body["stop_reason"], "end_turn")
        self.assertEqual(body["content"][0]["thinking"], "STOP")
        self.assertEqual(body["content"][1]["text"], "hi")


class AnthropicLengthTests(unittest.TestCase):
    def test_effective_context_limit_and_eos(self):
        eos_id = 503
        for stream in (False, True):
            for eos in (False, True):
                with self.subTest(stream=stream, eos=eos):
                    tokens = ids("ab") + ([eos_id] if eos else ids("c"))
                    ctx, _ = make_ctx([("tokens", tokens), ("done", {"completion_tokens": 3})])
                    ctx.max_seq = 22  # three prompt tokens, 16 reserved, three generation tokens
                    ctx.stop_ids = [eos_id]
                    handler = Mock()
                    handler._peer_closed.return_value = False
                    sent = []
                    handler._send_json = lambda code, obj: sent.append(obj)
                    handler._send_sse_event = lambda name, obj: sent.append(obj) or True
                    make_handler(ctx)._handle_anthropic_messages(
                        handler, {"messages": [{"role": "user", "content": "hi"}],
                                  "max_tokens": 128, "stream": stream})
                    reason = (next(obj["delta"]["stop_reason"] for obj in sent if obj["type"] == "message_delta")
                              if stream else sent[0]["stop_reason"])
                    self.assertEqual(reason, "end_turn" if eos else "max_tokens")
                    self.assertEqual(ctx.stream_reply.call_args.args[1], 3)


class AnthropicStreamStopTests(unittest.TestCase):
    def test_stop_split_across_bursts(self):
        evts, _ = run_stream([ids("okST"), ids("OPtail")], ["STOP"])
        self.assertEqual(text_of_stream(evts), "ok")
        md = message_delta(evts)
        self.assertEqual(md["delta"], {"stop_reason": "stop_sequence", "stop_sequence": "STOP"})

    def test_no_stop_flushes_pending_prefix_and_closes_gen(self):
        # feed split across many bursts; generator must be closed even though stream broke early.
        evts, closed = run_stream([ids("a"), ids("S"), ids("T"), ids("O"), ids("P"), ids("rest")], ["STOP"])
        self.assertEqual(text_of_stream(evts), "a")
        self.assertTrue(closed["closed"])

    def test_generator_closed_on_peer_gone(self):
        events = [("tokens", ids("a")), ("tokens", ids("b")), ("done", {})]
        ctx, closed = make_ctx(events)
        handler = Mock()
        handler._send_sse_event = Mock(return_value=False)
        handler._peer_closed.return_value = True
        make_handler(ctx)._handle_anthropic_messages(
            handler, {"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 128})
        self.assertTrue(closed["closed"])

    def test_stop_in_thinking_stream_not_matched(self):
        evts, _ = run_stream([[601, *ids("STOP"), 602, *ids("hi")]], ["STOP"])
        thinking = "".join(e[1]["delta"].get("thinking", "") for e in evts if e[0] == "content_block_delta")
        self.assertEqual(thinking, "STOP")
        self.assertEqual(text_of_stream(evts), "hi")
        self.assertEqual(message_delta(evts)["delta"]["stop_reason"], "end_turn")

    def test_partial_stop_prefix_before_tool_stays_in_one_text_block(self):
        evts, _ = run_stream([ids("okST"), TOOL], ["STOP"])
        starts = [event[1]["content_block"]["type"] for event in evts if event[0] == "content_block_start"]
        self.assertEqual(starts, ["text", "tool_use"])
        self.assertEqual(text_of_stream(evts), "okST")
        body, _ = run_sync([("tokens", ids("okST") + TOOL), ("done", {})], ["STOP"])
        self.assertEqual(body["content"][0], {"type": "text", "text": "okST"})

    def test_stop_in_tool_args_stream_not_matched(self):
        tool = [501, *ids("<function=demo><parameter=x>STOP</parameter></function>"), 502]
        evts, _ = run_stream([ids("ok"), tool], ["STOP"])
        self.assertEqual(text_of_stream(evts), "ok")
        self.assertEqual(message_delta(evts)["delta"]["stop_reason"], "tool_use")


if __name__ == "__main__":
    unittest.main()
