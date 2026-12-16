import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import make_handler


def ids(text):
    return list(map(ord, text))


def ids_utf8(text):
    return list(text.encode("utf-8"))


TOOL = [501, *ids("<function=demo></function>"), 502]
TOOL_STOP_ARG = [501, *ids("<function=demo><parameter=x>STOP</parameter></function>"), 502]


def make_ctx(stream_events):
    ctx = Mock(
        stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
        id_think_start=601, id_think_end=602, model_id="model",
    )

    def _decode(i, **kw):
        return bytes(i).decode("utf-8", errors="replace")

    ctx.tokenizer = SimpleNamespace(decode=_decode)
    tracker = {"closed": False, "yielded": 0}

    def factory(*args, **kwargs):
        def gen():
            try:
                for ev in stream_events:
                    tracker["yielded"] += 1
                    yield ev
            finally:
                tracker["closed"] = True
        return gen()
    ctx.stream_reply.side_effect = factory
    return ctx, tracker


def run_sync(events, stop_strings):
    ctx, tracker = make_ctx(events)
    handler = Mock()
    handler._peer_closed.return_value = False
    sent = []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    make_handler(ctx)._handle_non_stream(
        handler, "chatcmpl-test", 0, "model", [1], 1, 128, False, None, stop_strings)
    assert sent and sent[0][0] == 200, sent
    return sent[0][1], tracker


def run_stream(events, stop_strings):
    ctx, tracker = make_ctx(events)
    handler = Mock(wfile=io.BytesIO())
    handler._peer_closed.return_value = False
    out = []
    handler._send_sse = lambda obj: out.append(obj) or True
    make_handler(ctx)._handle_stream(
        handler, "chatcmpl-test", 0, "model", [1], 1, 128, False, None, stop_strings, True)
    deltas = [e["choices"][0]["delta"] for e in out if e.get("choices")]
    msg = {key: "".join(d.get(key, "") for d in deltas) for key in ("content", "reasoning_content")}
    msg["tool_calls"] = [tc for d in deltas for tc in d.get("tool_calls", [])]
    out[-1]["choices"][0]["message"] = msg
    return out[-1], tracker


class ChatStopTests(unittest.TestCase):
    def check_reply(self, chunks, expected, used=None, calls=0, reasoning="", stops=("STOP",)):
        events = [("tokens", tokens) for tokens in chunks] + [("done", {"completion_tokens": 99})]
        for run in (run_stream, run_sync):
            with self.subTest(handler=run.__name__):
                body, tracker = run(events, list(stops))
                choice = body["choices"][0]
                msg = choice["message"]
                self.assertEqual(msg["content"], expected)
                self.assertEqual(msg.get("reasoning_content", ""), reasoning)
                self.assertEqual([c["function"]["name"] for c in msg.get("tool_calls", [])], ["demo"] * calls)
                self.assertEqual(choice["finish_reason"], "tool_calls" if calls else "stop")
                self.assertEqual(body["usage"]["completion_tokens"], 99 if used is None else used)
                self.assertTrue(tracker["closed"])
                self.assertEqual(tracker["yielded"], len(events) if used is None else len(chunks) - 1)

    def test_stop_closes_before_later_tools(self):
        self.check_reply([ids("okSTOP") + TOOL, ids("later")], "ok", 6)
        self.check_reply([ids("okST"), ids("OPtail"), TOOL], "ok", 6)
        self.check_reply([TOOL + ids("midSTOP") + TOOL, TOOL], "mid", len(TOOL) + 7, calls=1)

    def test_utf8_stop_split_inside_character(self):
        tokens = ids_utf8("café停止tail")
        self.check_reply([tokens[:4], tokens[4:7], tokens[7:], TOOL], "café", 11, stops=["停止"])

    def test_control_boundaries(self):
        self.check_reply([ids("okST"), TOOL], "okST", calls=1)
        self.check_reply([[601, *ids("STOP"), 602, *ids("hi")]], "hi", reasoning="STOP")
        self.check_reply([[601, *ids("a"), 602, *ids("\n\nanswer")]], "answer", reasoning="a", stops=["\n"])
        self.check_reply([ids("ok"), TOOL_STOP_ARG], "ok", calls=1)
        self.check_reply([ids("okSTOP") + TOOL], "okSTOP", calls=1, stops=[])
