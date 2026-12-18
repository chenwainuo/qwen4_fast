import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import make_handler


def ids(text):
    return list(map(ord, text))


TOOL = [501, *ids("<function=demo></function>"), 502]


def make_ctx(token_ids):
    ctx = Mock(stop_ids=[503], max_seq=4096, id_tc_start=501, id_tc_end=502,
               id_think_start=601, id_think_end=602, model_id="model")
    ctx.tokenizer = SimpleNamespace(decode=lambda i, **kw: "".join(map(chr, i)))
    ctx.encode_chat.return_value = ([1], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None
    events = [("tokens", token_ids), ("done", {"completion_tokens": len(token_ids)})]
    ctx.stream_reply.side_effect = lambda *a, **kw: iter(events)
    return ctx


def run_sync(token_ids):
    ctx = make_ctx(token_ids)
    handler = Mock()
    sent = []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    make_handler(ctx)._handle_openai_responses(
        handler, {"input": "test", "max_output_tokens": 128})
    return sent[0][1]


def run_stream(token_ids):
    ctx = make_ctx(token_ids)
    handler = Mock()
    handler._peer_closed.return_value = False
    events = []
    handler._send_sse_event = lambda name, obj: events.append(obj) or True
    make_handler(ctx)._handle_openai_responses(
        handler, {"input": "test", "stream": True, "max_output_tokens": 128})
    return events


class ResponsesSyncOrderTests(unittest.TestCase):
    def test_disconnect_is_not_a_completed_response(self):
        ctx = make_ctx(ids("pending"))
        handler = Mock()
        handler._peer_closed.return_value = True
        with redirect_stderr(io.StringIO()) as log:
            make_handler(ctx)._handle_openai_responses(
                handler, {"input": "test", "stream": True, "max_output_tokens": 128})
        self.assertEqual(ctx.end_request.call_args.args[-1], "cancelled")
        self.assertIn("stop=client_disconnect", log.getvalue())
        self.assertIn("engine_done=0", log.getvalue())
        self.assertEqual(handler._send_sse_event.call_count, 1)

    def test_failed_final_write_preserves_engine_stats(self):
        ctx = make_ctx([503])
        handler = Mock()
        handler._peer_closed.return_value = False
        handler._send_sse_event.side_effect = lambda name, obj: name != "response.completed"
        with redirect_stderr(io.StringIO()):
            make_handler(ctx)._handle_openai_responses(
                handler, {"input": "test", "stream": True, "max_output_tokens": 128})
        _, stats, finish = ctx.end_request.call_args.args
        self.assertEqual((finish, stats["stop_reason"], stats["completion_tokens"]),
                         ("cancelled", "client_disconnect", 1))

    def test_response_diagnostics(self):
        for run in (run_sync, run_stream):
            with redirect_stderr(io.StringIO()) as log:
                result = run([501, *ids("private"), 502, 503])
            response = result if run is run_sync else result[-1]["response"]
            self.assertIn(response["id"], log.getvalue())
            self.assertIn("stop=eos", log.getvalue())
            self.assertIn("tool_parse_failed=1", log.getvalue())
            self.assertNotIn("private", log.getvalue())
            with redirect_stderr(io.StringIO()) as log:
                run(ids("x" * 128))
            self.assertIn("stop=max_tokens", log.getvalue())
            with redirect_stderr(io.StringIO()) as log:
                run(TOOL[:-1])
            self.assertIn("tool_calls=1 tool_parse_failed=0 unclosed_tool=1", log.getvalue())

    def check(self, token_ids, expected_types, expected_text=None):
        sync = run_sync(token_ids)
        self.assertEqual([x["type"] for x in sync["output"]], expected_types)
        stream_events = run_stream(token_ids)
        final = stream_events[-1]["response"]["output"]
        self.assertEqual([x["type"] for x in final], expected_types)
        if expected_text is not None:
            self.assertEqual(sync["output_text"], expected_text)
            self.assertEqual(stream_events[-1]["response"]["output_text"], expected_text)

    def test_text_tool_text_interleavings(self):
        self.check(ids("a") + TOOL + ids("b") + TOOL + ids("c"),
                   ["message", "function_call", "function_call"], "abc")

    def test_tool_text_tool(self):
        self.check(TOOL + ids("mid") + TOOL,
                   ["function_call", "message", "function_call"], "mid")

    def test_tools_only(self):
        self.check(TOOL + TOOL, ["function_call", "function_call"], "")

    def test_text_only(self):
        self.check(ids("hello"), ["message"], "hello")


if __name__ == "__main__":
    unittest.main()
