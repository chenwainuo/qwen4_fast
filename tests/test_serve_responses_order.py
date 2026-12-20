import io
import json
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import ServerContext, make_handler, normalize_messages_for_qwen4

TAG_TC_START, TAG_TC_END = "<tool_call>", "</tool_call>"


def ids(text):
    return list(map(ord, text))


TOOL = [501, *ids("<function=demo></function>"), 502]


def make_ctx(token_ids):
    ctx = Mock(stop_ids=[503], max_seq=4096, id_tc_start=501, id_tc_end=502,
               id_think_start=601, id_think_end=602, model_id="model")
    special = {501: TAG_TC_START, 502: TAG_TC_END}
    ctx.tokenizer = SimpleNamespace(decode=lambda i, **kw: "".join(special.get(t, chr(t)) for t in i))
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
                result = run(TOOL[:-1])
            response = result if run is run_sync else result[-1]["response"]
            self.assertEqual(response["status"], "incomplete")
            self.assertEqual(response["output_text"], TAG_TC_START + "<function=demo></function>")
            self.assertIn("unclosed_tool=1", log.getvalue())
            self.assertIn("tool_calls=0", log.getvalue())
            self.assertIn("tool_parse_failed=1", log.getvalue())

    def check(self, token_ids, expected_types, expected_text=None):
        sync = run_sync(token_ids)
        self.assertEqual([x["type"] for x in sync["output"]], expected_types)
        stream_events = run_stream(token_ids)
        final = stream_events[-1]["response"]["output"]
        self.assertEqual([x["type"] for x in final], expected_types)
        if expected_text is not None:
            self.assertEqual(sync["output_text"], expected_text)
            self.assertEqual(stream_events[-1]["response"]["output_text"], expected_text)
        for output in (sync["output"], final):
            self.assertEqual("".join(it["content"][0]["text"] for it in output if it["type"] == "message"),
                             sync["output_text"])
        self.assertEqual([it["content"] for it in sync["output"] if it["type"] == "message"],
                         [it["content"] for it in final if it["type"] == "message"])

    def test_text_tool_text_interleavings(self):
        self.check(ids("a") + TOOL + ids("b") + TOOL + ids("c"),
                   ["message", "function_call", "message", "function_call", "message"], "abc")

    def test_reasoning_tool_message(self):
        self.check([601, *ids("reason"), 602] + TOOL + ids("answer"),
                   ["reasoning", "function_call", "message"], "answer")

    def test_repeated_reasoning_and_text(self):
        tokens = ids("first") + [601, *ids("reason"), 602] + TOOL + [601, *ids("more"), 602] + ids("last")
        self.check(tokens, ["message", "reasoning", "function_call", "reasoning", "message"], "firstlast")
        events = run_stream(tokens)
        added = [e for e in events if e["type"] == "response.output_item.added"]
        done = [e for e in events if e["type"] == "response.output_item.done"]
        self.assertEqual([e["output_index"] for e in added], list(range(5)))
        self.assertEqual([e["output_index"] for e in done], list(range(5)))
        self.assertEqual([e["item"]["id"] for e in added], [e["item"]["id"] for e in done])
        self.assertEqual([e["item"] for e in done], events[-1]["response"]["output"])
        self.assertEqual([e["item"]["summary"][0]["text"] for e in done if e["item"]["type"] == "reasoning"],
                         ["reason", "more"])

    def test_buffered_reasoning_is_flushed_before_tool(self):
        self.check([601, ord("\ufffd"), 602] + TOOL,
                   ["reasoning", "function_call"], "")

    def test_empty_closed_tool_block_is_text(self):
        self.check(ids("a") + [501, 502] + ids("b"), ["message"], "a" + TAG_TC_START + TAG_TC_END + "b")

    def test_interrupted_tool_preserves_prior_call_and_raw_text(self):
        for fragment in ([501], [501, *ids("private")], TOOL[:-1],
                         [501, *ids("<function=demo><parameter=x>partial")]):
            for run in (run_sync, run_stream):
                with self.subTest(fragment=fragment, stream=run is run_stream):
                    result = run(TOOL + fragment + [503])
                    resp = result if run is run_sync else result[-1]["response"]
                    self.assertEqual(resp["status"], "incomplete")
                    self.assertEqual(resp["incomplete_details"], {"reason": "max_output_tokens"})
                    self.assertEqual([x["type"] for x in resp["output"]], ["function_call", "message"])
                    self.assertEqual(resp["output"][0]["name"], "demo")
                    self.assertEqual(resp["output_text"], TAG_TC_START + "".join(map(chr, fragment[1:])))
                    if run is run_stream:
                        self.assertEqual(result[-1]["type"], "response.incomplete")

    def test_tool_text_tool(self):
        self.check(TOOL + ids("mid") + TOOL,
                   ["function_call", "message", "function_call"], "mid")

    def test_tools_only(self):
        self.check(TOOL + TOOL, ["function_call", "function_call"], "")

    def test_text_only(self):
        self.check(ids("hello"), ["message"], "hello")


class ResponsesHistoryTests(unittest.TestCase):
    def test_reasoning_calls_and_outputs_are_converted_in_order(self):
        ctx = make_ctx(ids("ok"))
        handler = Mock()
        body = {
            "instructions": "instructions", "max_output_tokens": 128,
            "input": [
                {"type": "message", "role": "developer", "content": "developer"},
                {"role": "user", "content": [{"type": "input_text", "text": "question"}]},
                {"type": "reasoning", "summary": [{"type": "summary_text", "text": "reason"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "demo", "arguments": '{"x":"文"}'},
                {"type": "function_call", "id": "fc_2", "call_id": "call_2", "name": "demo", "arguments": {"x": "two"}},
                {"type": "function_call_output", "call_id": "call_2", "output": [{"type": "input_text", "text": "two"}]},
                {"type": "function_call_output", "call_id": "call_1", "output": {"ok": True}},
                {"type": "reasoning", "summary": [], "encrypted_content": "opaque"},
                {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "next"}]},
                {"type": "function_call", "id": "fallback_id", "name": "demo", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "fallback_id", "output": "done"},
            ],
        }
        make_handler(ctx)._handle_openai_responses(handler, body)
        self.assertEqual(handler._send_json.call_args.args[0], 200)
        messages = normalize_messages_for_qwen4(ctx.encode_chat.call_args.args[0])
        self.assertEqual([msg["role"] for msg in messages],
                         ["system", "developer", "user", "assistant", "tool", "tool", "assistant", "tool"])
        assistant = messages[3]
        self.assertEqual(assistant["reasoning_content"], "reason")
        self.assertEqual(assistant["content"], "answer")
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], ["call_1", "call_2"])
        self.assertEqual([call["function"]["arguments"] for call in assistant["tool_calls"]],
                         [{"x": "文"}, {"x": "two"}])
        self.assertEqual([m["tool_call_id"] for m in messages[4:6]], ["call_2", "call_1"])
        self.assertEqual(messages[4]["content"], "two")
        self.assertEqual(json.loads(messages[5]["content"]), {"ok": True})
        self.assertEqual(messages[6]["reasoning_content"], "next")
        self.assertEqual(messages[6]["tool_calls"][0]["id"], "fallback_id")


class ResponsesWorkerErrorsTests(unittest.TestCase):
    def test_worker_errors_end_request(self):
        tokenizer = SimpleNamespace(convert_tokens_to_ids=lambda text: -1,
                                    apply_chat_template=lambda messages, **kw: [1],
                                    decode=lambda i, **kw: "".join(map(chr, i)))
        for error_type, code in ((ValueError, 400), (RuntimeError, 500)):
            def generate(*args, **kwargs):
                yield "tokens", ids("partial")
                raise error_type("worker failed")

            for stream in (False, True):
                for failure in (error_type("worker failed"), generate):
                    with self.subTest(error=error_type, stream=stream, during_generation=callable(failure)):
                        worker = Mock(sampling_enabled=False)
                        worker.stream_tokens.side_effect = failure
                        ctx = ServerContext(worker, tokenizer, "model", "off", 128, "test", thinking_loop_note="")
                        handler = Mock()
                        handler._peer_closed.return_value = False
                        make_handler(ctx)._handle_openai_responses(handler, {"input": "test", "stream": stream, "max_output_tokens": 128})
                        if stream:
                            self.assertEqual(handler._send_sse_event.call_args.args[0], "error")
                        else:
                            self.assertEqual(handler._send_json.call_args.args[0], code)
                        self.assertEqual(ctx.requests_total, 1)
                        self.assertEqual(ctx.active_requests, 0)
                        self.assertEqual((ctx.last_stop_reason, ctx.last_finish_reason), ("error", "error"))

    def test_close_failure_still_ends_request_once(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                ctx = make_ctx([])
                reply = Mock()
                reply.__iter__ = Mock(return_value=iter([("done", {"completion_tokens": 0})]))
                reply.close.side_effect = RuntimeError("close failed")
                ctx.stream_reply.side_effect = None
                ctx.stream_reply.return_value = reply
                handler = Mock()
                handler._peer_closed.return_value = False
                make_handler(ctx)._handle_openai_responses(handler, {"input": "test", "stream": stream, "max_output_tokens": 128})
                reply.close.assert_called_once()
                ctx.end_request.assert_called_once()
                self.assertEqual(ctx.end_request.call_args.args[-1], "error")
                if stream:
                    self.assertEqual(handler._send_sse_event.call_args.args[0], "error")
                else:
                    self.assertEqual(handler._send_json.call_args.args[0], 500)

    def test_disconnect_closes_generator(self):
        ctx = make_ctx([])
        closed = []

        def generate(*args, **kwargs):
            try:
                yield "tokens", ids("pending")
                self.fail("generator resumed after disconnect")
            finally:
                closed.append(True)

        # Retain a reference so CPython cannot close the generator on our behalf.
        ctx.stream_reply.side_effect = None
        ctx.stream_reply.return_value = generate()
        handler = Mock()
        handler._peer_closed.return_value = True
        make_handler(ctx)._handle_openai_responses(handler, {"input": "test", "stream": True, "max_output_tokens": 128})
        self.assertEqual(closed, [True])
        ctx.end_request.assert_called_once()


if __name__ == "__main__":
    unittest.main()
