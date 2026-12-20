import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import make_handler


def ids(text):
    return list(map(ord, text))


TOOL = [501, *ids("<function=demo></function>"), 502]

# The contract (docs/tool-call-contract.md): a captured block is structured into
# tool_calls only when the request declared that function. Tool-call tests
# therefore declare `demo`.
TOOLS = [{"type": "function", "function": {"name": "demo", "parameters": {"type": "object", "properties": {}}}}]


def make_ctx(token_ids):
    ctx = Mock(stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
               id_think_start=601, id_think_end=602, model_id="model")
    ctx.tokenizer = SimpleNamespace(decode=lambda i, **kw: "".join(map(chr, i)))
    ctx.encode_chat.return_value = ([1], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None
    events = [("tokens", token_ids), ("done", {"completion_tokens": 1})]
    ctx.stream_reply.side_effect = lambda *a, **kw: iter(events)
    return ctx


def run_sync(token_ids):
    ctx = make_ctx(token_ids)
    handler = Mock()
    sent = []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    make_handler(ctx)._handle_openai_responses(
        handler, {"input": "test", "max_output_tokens": 128, "tools": TOOLS})
    return sent[0][1]


def run_stream(token_ids):
    ctx = make_ctx(token_ids)
    handler = Mock()
    handler._peer_closed.return_value = False
    events = []
    handler._send_sse_event = lambda name, obj: events.append(obj) or True
    make_handler(ctx)._handle_openai_responses(
        handler, {"input": "test", "stream": True, "max_output_tokens": 128, "tools": TOOLS})
    return events


class ResponsesSyncOrderTests(unittest.TestCase):
    def check(self, token_ids, expected_types, expected_text=None):
        sync = run_sync(token_ids)
        self.assertEqual([x["type"] for x in sync["output"]], expected_types)
        stream_events = run_stream(token_ids)
        final = stream_events[-1]["response"]["output"]
        self.assertEqual([x["type"] for x in final], expected_types)
        added = [e for e in stream_events if e["type"] == "response.output_item.added"]
        done = [e for e in stream_events if e["type"] == "response.output_item.done"]
        for events in (added, done):
            self.assertEqual([e["output_index"] for e in events], list(range(len(final))))
            self.assertEqual([e["item"]["id"] for e in events], [it["id"] for it in final])
        self.assertEqual([e["item"] for e in done], final)
        self.assertEqual([it["content"] for it in sync["output"] if it["type"] == "message"],
                         [it["content"] for it in final if it["type"] == "message"])
        if expected_text is not None:
            for items in (sync["output"], final):
                self.assertEqual("".join(it["content"][0]["text"] for it in items if it["type"] == "message"), expected_text)
            self.assertEqual(sync["output_text"], expected_text)
            self.assertEqual(stream_events[-1]["response"]["output_text"], expected_text)

    def test_text_tool_text_interleavings(self):
        self.check(ids("a") + TOOL + ids("b") + TOOL + ids("c"),
                   ["message", "function_call", "message", "function_call", "message"], "abc")

    def test_text_after_thinking_and_tool(self):
        self.check([601, *ids("reason"), 602, *ids("\nanswer")] + TOOL + ids("\ntail"),
                   ["message", "function_call", "message"], "answer\ntail")

    def test_tool_text_tool(self):
        self.check(TOOL + ids("mid") + TOOL,
                   ["function_call", "message", "function_call"], "mid")

    def test_tools_only(self):
        self.check(TOOL + TOOL, ["function_call", "function_call"], "")

    def test_text_only(self):
        self.check(ids("hello"), ["message"], "hello")


if __name__ == "__main__":
    unittest.main()
