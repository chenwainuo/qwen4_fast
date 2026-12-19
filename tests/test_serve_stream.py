import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import make_handler


def run_stream(token_ids):
    ctx = Mock(
        stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
        tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
    )
    ctx.encode_chat.return_value = ([1], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    stream_events = [("tokens", token_ids), ("done", {})]
    ctx.worker.stream_tokens.return_value = stream_events
    ctx.stream_reply.return_value = stream_events
    handler = Mock()
    handler._peer_closed.return_value = False
    events = []
    handler._send_sse_event = lambda key, obj: events.append(obj) or True
    make_handler(ctx)._handle_openai_responses(
        handler, dict(input="test", stream=True, max_output_tokens=128, tools=TOOLS))
    return events


def ids(text):
    return list(map(ord, text))


TOOL = [501, *ids("<function=demo></function>"), 502]

# The contract (docs/tool-call-contract.md): a captured block is structured into
# tool_calls only when the request declared that function. Tool-call tests
# therefore declare `demo`.
TOOLS = [{"type": "function", "function": {"name": "demo", "parameters": {"type": "object", "properties": {}}}}]


def run_chat_stream(chunks, stop_strings):
    ctx = Mock(
        stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
        id_think_start=-1, id_think_end=-2,
        tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
    )
    stream_events = [
        ("tokens", ids(c)) for c in chunks
    ] + [("done", {})]
    ctx.worker.stream_tokens.return_value = stream_events
    ctx.stream_reply.return_value = stream_events
    handler = Mock(wfile=io.BytesIO())
    handler._peer_closed.return_value = False
    events = []
    handler._send_sse = lambda obj: events.append(obj) or True
    make_handler(ctx)._handle_stream(
        handler, "id", 0, "model", [1], 1, 64, False, TOOLS, stop_strings, False)
    text = "".join(
        e["choices"][0]["delta"].get("content", "") for e in events
        if e.get("choices"))
    return text, events


class ChatStreamStopStringTests(unittest.TestCase):
    def test_stop_in_decoder_flush(self):
        text, _ = run_chat_stream(["okST", "OP\ufffd"], ["STOP"])
        self.assertEqual(text, "ok")

    def test_stop_split_across_batches(self):
        text, events = run_chat_stream(["okST", "OP", "after"], ["STOP"])
        self.assertEqual(text, "ok")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_stop_split_one_char_at_a_time(self):
        text, events = run_chat_stream(
            ["a", "S", "T", "O", "P", "rest"], ["STOP"])
        self.assertEqual(text, "a")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_multiple_stop_strings_split(self):
        text, events = run_chat_stream(
            ["abHE", "LLOx", "tail"], ["STOP", "HELLO"])
        self.assertEqual(text, "ab")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_unmatched_prefix_flushed_at_normal_end(self):
        text, events = run_chat_stream(["okST"], ["STOP"])
        self.assertEqual(text, "okST")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_pending_prefix_before_tool_call_not_lost_or_reordered(self):
        tool = [501, *ids("<function=demo></function>"), 502]
        ctx = Mock(
            stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
            id_think_start=-1, id_think_end=-2,
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
        )
        stream_events = [
            ("tokens", ids("okST")), ("tokens", tool), ("done", {})]
        ctx.worker.stream_tokens.return_value = stream_events
        ctx.stream_reply.return_value = stream_events
        handler = Mock(wfile=io.BytesIO())
        handler._peer_closed.return_value = False
        events = []
        handler._send_sse = lambda obj: events.append(obj) or True
        make_handler(ctx)._handle_stream(
            handler, "id", 0, "model", [1], 1, 64, False, TOOLS, ["STOP"], False)
        deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
        content = "".join(d.get("content", "") for d in deltas)
        self.assertEqual(content, "okST")
        self.assertTrue(any("tool_calls" in d for d in deltas))

    def test_pending_prefix_before_think_end_not_lost(self):
        ctx = Mock(
            stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
            id_think_start=601, id_think_end=602,
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
        )
        stream_events = [
            ("tokens", [601, *ids("reason"), 602, *ids("okST")]), ("done", {})]
        ctx.worker.stream_tokens.return_value = stream_events
        ctx.stream_reply.return_value = stream_events
        handler = Mock(wfile=io.BytesIO())
        handler._peer_closed.return_value = False
        events = []
        handler._send_sse = lambda obj: events.append(obj) or True
        make_handler(ctx)._handle_stream(
            handler, "id", 0, "model", [1], 1, 64, False, TOOLS, ["STOP"], False)
        deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "okST")
        self.assertEqual("".join(d.get("reasoning_content", "") for d in deltas), "reason")

    def test_stop_drains_and_suppresses_later_tool(self):
        tool = [501, *ids("<function=demo></function>"), 502]
        ctx = Mock(
            stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
            id_think_start=-1, id_think_end=-2,
            tokenizer=SimpleNamespace(decode=lambda ids, **kw: "".join(map(chr, ids))),
        )
        stream_events = [
            ("tokens", ids("okSTOP") + tool), ("tokens", ids("more")), ("done", {})]
        ctx.worker.stream_tokens.return_value = stream_events
        ctx.stream_reply.return_value = stream_events
        handler = Mock(wfile=io.BytesIO())
        handler._peer_closed.return_value = False
        events = []
        handler._send_sse = lambda obj: events.append(obj) or True
        make_handler(ctx)._handle_stream(
            handler, "id", 0, "model", [1], 1, 64, False, TOOLS, ["STOP"], False)
        deltas = [e["choices"][0]["delta"] for e in events if e.get("choices")]
        self.assertEqual("".join(d.get("content", "") for d in deltas), "ok")
        self.assertFalse(any("tool_calls" in d for d in deltas))
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")

    def test_no_stop_not_delayed(self):
        text, events = run_chat_stream(["hello ", "world"], [])
        self.assertEqual(text, "hello world")
        deltas = [
            e["choices"][0]["delta"].get("content", "")
            for e in events if e.get("choices")
        ]
        self.assertIn("hello ", deltas)


class ResponsesStreamOrderTests(unittest.TestCase):
    def check_order(self, token_ids, expected_types):
        events = run_stream(token_ids)
        added = [e for e in events if e["type"] == "response.output_item.added"]
        self.assertEqual([e["item"]["type"] for e in added], expected_types)
        self.assertEqual([e["output_index"] for e in added],
                         list(range(len(expected_types))))
        added_idx = {e["item"]["id"]: e["output_index"] for e in added}
        for e in events:
            if e["type"] == "response.output_item.done":
                self.assertEqual(e["output_index"], added_idx[e["item"]["id"]])
            elif "item_id" in e:
                self.assertEqual(e["output_index"], added_idx[e["item_id"]])
        for e in events:
            if e["type"] in ("response.output_text.delta", "response.output_text.done"):
                self.assertEqual(e["output_index"], expected_types.index("message"))
        final = events[-1]["response"]["output"]
        self.assertEqual([x["type"] for x in final], expected_types)
        self.assertEqual([x["id"] for x in final], [e["item"]["id"] for e in added])

    def test_text_before_tool(self):
        self.check_order(ids("ok") + TOOL, ["message", "function_call"])

    def test_tool_before_text(self):
        self.check_order(TOOL + ids("ok"), ["function_call", "message"])

    def test_multiple_tools_before_text(self):
        self.check_order(TOOL + TOOL + ids("ok"),
                         ["function_call", "function_call", "message"])

    def test_multiple_tools_after_text(self):
        self.check_order(ids("ok") + TOOL + TOOL,
                         ["message", "function_call", "function_call"])


if __name__ == "__main__":
    unittest.main()
