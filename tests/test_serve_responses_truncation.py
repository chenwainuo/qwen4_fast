"""Responses API: truncation status and the reasoning item that carries thinking.

A reply truncated inside the think block used to come back as status=completed
with an empty output_text and nothing else, so a client could not tell a real
answer from a cut-off one. These tests pin the fixed shape.
"""
import io
import unittest
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import _max_tokens, make_handler

THINK_START, THINK_END, TC_START, TC_END, STOP_ID = 601, 602, 501, 502, 503


def ids(text):
    return list(map(ord, text))


def make_ctx(token_ids, completion_tokens):
    ctx = Mock(stop_ids=[STOP_ID], max_seq=8192, id_tc_start=TC_START,
               id_tc_end=TC_END, id_think_start=THINK_START,
               id_think_end=THINK_END, model_id="model")
    ctx.tokenizer = SimpleNamespace(decode=lambda i, **kw: "".join(map(chr, i)))
    ctx.encode_chat.return_value = ([1], False)
    ctx.extract_sampling.return_value = (0, 1, 1, 0)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None
    events = [("tokens", token_ids), ("done", {"completion_tokens": completion_tokens})]
    ctx.stream_reply.side_effect = lambda *a, **kw: iter(events)
    return ctx


def run_sync(token_ids, completion_tokens, max_output_tokens):
    return run_body(token_ids, completion_tokens,
                    {"input": "test", "max_output_tokens": max_output_tokens})


def run_body(token_ids, completion_tokens, body):
    ctx = make_ctx(token_ids, completion_tokens)
    handler = Mock()
    handler._peer_closed.return_value = False
    sent = []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    with redirect_stderr(io.StringIO()):
        make_handler(ctx)._handle_openai_responses(handler, body)
    return ctx, sent[0][1]


def run_stream(token_ids, completion_tokens, max_output_tokens):
    ctx = make_ctx(token_ids, completion_tokens)
    handler = Mock()
    handler._peer_closed.return_value = False
    events = []
    handler._send_sse_event = lambda name, obj: events.append(obj) or True
    with redirect_stderr(io.StringIO()):
        make_handler(ctx)._handle_openai_responses(
            handler, {"input": "test", "stream": True, "max_output_tokens": max_output_tokens})
    return ctx, events


THINKING_ONLY = [THINK_START, *ids("I should count first"), THINK_END]
THINKING_AND_ANSWER = [*THINKING_ONLY, *ids("1, 2, 3")]
ANSWER_ONLY = ids("1, 2, 3")


class ResponsesTruncationTests(unittest.TestCase):
    def test_truncated_inside_think_is_incomplete_with_reasoning(self):
        ctx, resp = run_sync(THINKING_ONLY, completion_tokens=4, max_output_tokens=4)
        self.assertEqual(resp["status"], "incomplete")
        self.assertEqual(resp["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual(resp["output_text"], "")
        self.assertEqual([it["type"] for it in resp["output"]], ["reasoning"])
        self.assertEqual(resp["output"][0]["summary"][0]["text"], "I should count first")
        # No empty assistant message pretending to be a real answer.
        self.assertFalse([it for it in resp["output"] if it["type"] == "message"])
        self.assertEqual(ctx.end_request.call_args.args[-1], "length")

    def test_truncated_with_visible_text_keeps_both_items(self):
        _, resp = run_sync(THINKING_AND_ANSWER, completion_tokens=8, max_output_tokens=8)
        self.assertEqual(resp["status"], "incomplete")
        self.assertEqual(resp["incomplete_details"], {"reason": "max_output_tokens"})
        self.assertEqual([it["type"] for it in resp["output"]], ["reasoning", "message"])
        self.assertEqual(resp["output_text"], "1, 2, 3")

    def test_finished_reply_stays_completed(self):
        _, resp = run_sync(THINKING_AND_ANSWER, completion_tokens=5, max_output_tokens=128)
        self.assertEqual(resp["status"], "completed")
        self.assertNotIn("incomplete_details", resp)
        self.assertEqual([it["type"] for it in resp["output"]], ["reasoning", "message"])
        self.assertEqual(resp["output_text"], "1, 2, 3")

    def test_reply_without_thinking_has_no_reasoning_item(self):
        _, resp = run_sync(ANSWER_ONLY, completion_tokens=3, max_output_tokens=128)
        self.assertEqual([it["type"] for it in resp["output"]], ["message"])
        self.assertEqual(resp["output_text"], "1, 2, 3")

    def test_stream_truncated_emits_response_incomplete_and_reasoning_deltas(self):
        _, events = run_stream(THINKING_ONLY, completion_tokens=4, max_output_tokens=4)
        kinds = [e["type"] for e in events]
        self.assertIn("response.reasoning_summary_text.delta", kinds)
        self.assertIn("response.reasoning_summary_text.done", kinds)
        self.assertNotIn("response.completed", kinds)
        self.assertIn("response.incomplete", kinds)
        final = events[-1]
        self.assertEqual(final["type"], "response.incomplete")
        self.assertEqual(final["response"]["status"], "incomplete")
        self.assertEqual(final["response"]["incomplete_details"],
                         {"reason": "max_output_tokens"})
        self.assertEqual([it["type"] for it in final["response"]["output"]], ["reasoning"])
        self.assertEqual(final["response"]["output_text"], "")

    def test_stream_finished_keeps_response_completed(self):
        _, events = run_stream(THINKING_AND_ANSWER, completion_tokens=8, max_output_tokens=128)
        kinds = [e["type"] for e in events]
        self.assertIn("response.completed", kinds)
        self.assertNotIn("response.incomplete", kinds)
        final = events[-1]["response"]
        self.assertEqual(final["status"], "completed")
        self.assertEqual([it["type"] for it in final["output"]], ["reasoning", "message"])
        self.assertEqual(final["output_text"], "1, 2, 3")


class ResponsesMaxTokensAliasTests(unittest.TestCase):
    """max_tokens is accepted as a compatibility alias for max_output_tokens on
    /v1/responses; the spec name wins when both are present."""

    def test_max_tokens_alias_sets_completion_cap(self):
        ctx, _ = run_body(ANSWER_ONLY, 3, {"input": "test", "max_tokens": 16})
        self.assertEqual(ctx.stream_reply.call_args.args[1], 16)

    def test_max_tokens_alias_spec_name_wins(self):
        ctx, _ = run_body(ANSWER_ONLY, 3,
                          {"input": "test", "max_output_tokens": 9, "max_tokens": 64})
        self.assertEqual(ctx.stream_reply.call_args.args[1], 9)

    def test_max_tokens_alias_validated_like_spec_field(self):
        # 0/negative/non-integer is rejected (400 in the shared _validate_body
        # gate) instead of silently falling back to the default cap.
        for bad in (0, -1, "x", 1.5, True):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    run_body(ANSWER_ONLY, 3, {"input": "test", "max_tokens": bad})

    def test_max_tokens_alias_chat_order_unaffected(self):
        self.assertEqual(
            _max_tokens({"max_completion_tokens": 5, "max_tokens": 7}, "chat", 64), 5)


if __name__ == "__main__":
    unittest.main()
