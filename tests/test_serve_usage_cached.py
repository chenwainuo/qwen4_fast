"""Per-request cache/timing truth in usage and timings (cache_n, cached_tokens, prompt_ms).

The engine reports reused / prefilled / prefill_ms / decode_ms as trailing
key=value tokens on its DONE line. These checks drive the server's four reply
exits with a fake stream_reply and assert:
  * llama.cpp-style timings (cache_n, prompt_n, prompt_ms, predicted_ms)
  * each API's own spec name for cached prompt tokens
    (chat: usage.prompt_tokens_details.cached_tokens,
     responses: usage.input_tokens_details.cached_tokens,
     anthropic: usage.cache_read_input_tokens)
  * an engine that does not report the keys gets the fields OMITTED, never a
    fabricated 0; an honest 0 (cache miss / --no-prefix-cache) is reported.
  * a reply served by two generations (thinking budget / think-resume) reports the
    request-prompt counts (cache_n/prompt_n/prompt_ms) from phase 1, sums only
    decode time, and surfaces the extra prefill as reprefill_ms + phases.
"""
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools.serve import ServerContext, _cache_details, _cached_tokens, make_handler

FULL = {"completion_tokens": 3, "prefill_tps": 1000.0, "decode_tps": 50.0, "avg_accept": 1.0,
        "reused": 4096, "prefilled": 512, "prefill_ms": 512.0, "decode_ms": 40.0}
MISS = {**FULL, "reused": 0, "prefilled": 4608}          # cache miss / --no-prefix-cache
LEGACY = {"completion_tokens": 3, "prefill_tps": 1000.0, "decode_tps": 50.0, "avg_accept": 1.0}


def ids(text):
    return list(map(ord, text))


def make_ctx(phases):
    """phases: list of stats dicts, one per generation; tokens 'ok' + done each."""
    ctx = Mock(stop_ids=[], max_seq=4096, id_tc_start=501, id_tc_end=502,
               id_think_start=601, id_think_end=602, model_id="model",
               default_max_tokens=512, default_temp=0.0)
    ctx._temp_explicit = True
    ctx.tokenizer = SimpleNamespace(decode=lambda i, **kw: bytes(i).decode("utf-8", errors="replace"))
    ctx.encode_chat.return_value = ([1, 2, 3], False)
    ctx.extract_sampling.return_value = (0.0, 1.0, 0, None)
    ctx.extract_thinking_budget.return_value = None
    ctx.extract_mode.return_value = None
    events = []
    for st in phases:
        events += [("tokens", ids("ok")), ("done", st)]
    ctx.stream_reply.side_effect = lambda *a, **k: (ev for ev in list(events))
    return ctx


def chat_sync(ctx, include_usage=True):
    handler = Mock()
    handler._peer_closed.return_value = False
    sent = []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    make_handler(ctx)._handle_non_stream(
        handler, "chatcmpl-t", 0, "model", [1], 4608, 128, False, None, [])
    assert sent and sent[0][0] == 200, sent
    return sent[0][1]


def chat_stream(ctx, include_usage=True):
    handler = Mock(wfile=io.BytesIO())
    handler._peer_closed.return_value = False
    out = []
    handler._send_sse = lambda obj: out.append(obj) or True
    make_handler(ctx)._handle_stream(
        handler, "chatcmpl-t", 0, "model", [1], 4608, 128, False, None, [], include_usage)
    return out[-1]


def anthropic_sync(ctx, stream=False):
    handler = Mock(wfile=io.BytesIO())
    handler._peer_closed.return_value = False
    sent, events = [], []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    handler._send_sse_event = lambda name, obj: events.append((name, obj)) or True
    make_handler(ctx)._handle_anthropic_messages(
        handler, {"model": "model", "max_tokens": 128, "stream": stream,
                  "messages": [{"role": "user", "content": "hi"}]})
    ok = [obj for code, obj in sent if code == 200]
    return (ok[-1] if ok else None), events


def responses_call(ctx, stream=False):
    handler = Mock(wfile=io.BytesIO())
    handler._peer_closed.return_value = False
    sent, events = [], []
    handler._send_json = lambda code, obj: sent.append((code, obj))
    handler._send_sse_event = lambda name, obj: events.append((name, obj)) or True
    make_handler(ctx)._handle_openai_responses(
        handler, {"model": "model", "stream": stream, "input": "hi"})
    ok = [obj for code, obj in sent if code == 200]
    return (ok[-1] if ok else None), events


class DoneLineParsing(unittest.TestCase):
    def test_keys_scanned_after_positional_fields(self):
        w = ServerContext.__new__(ServerContext)  # only to reach EngineWorker via module
        from tools.serve import EngineWorker
        line = "DONE 3 1000.0 50.0 1.000 reused=4096 prefilled=512 prefill_ms=512.0 decode_ms=40.0\n"
        proc = Mock(stdout=io.StringIO(line), stdin=io.StringIO())
        proc.poll.return_value = None
        worker = EngineWorker.__new__(EngineWorker)
        worker.proc = proc
        worker.lock = __import__("threading").Lock()
        worker.default_mode = "hybrid"
        worker.sampling_enabled = False
        worker.pending_img_lines = []
        worker.cancel_supported = False
        worker.delta_prompt_supported = False
        worker.sample_penalties_supported = False
        worker.think_resume_supported = False
        worker._think_checkpoint = None
        worker._last_prompt_arr = None
        got = [ev for ev in worker.stream_tokens([1], 1, [])]
        self.assertEqual(got[-1][0], "done")
        st = got[-1][1]
        self.assertEqual((st["reused"], st["prefilled"]), (4096, 512))
        self.assertEqual((st["prefill_ms"], st["decode_ms"]), (512.0, 40.0))
        self.assertEqual(st["completion_tokens"], 3)

    def test_legacy_done_has_no_cache_keys(self):
        from tools.serve import EngineWorker
        proc = Mock(stdout=io.StringIO("DONE 3 1000.0 50.0 1.000\n"), stdin=io.StringIO())
        proc.poll.return_value = None
        worker = EngineWorker.__new__(EngineWorker)
        worker.proc = proc
        worker.lock = __import__("threading").Lock()
        worker.default_mode = "hybrid"
        worker.sampling_enabled = False
        worker.pending_img_lines = []
        worker.cancel_supported = False
        worker.delta_prompt_supported = False
        worker.sample_penalties_supported = False
        worker.think_resume_supported = False
        worker._think_checkpoint = None
        worker._last_prompt_arr = None
        st = [ev for ev in worker.stream_tokens([1], 1, [])][-1][1]
        for k in ("reused", "prefilled", "prefill_ms", "decode_ms"):
            self.assertNotIn(k, st)


class ChatUsage(unittest.TestCase):
    def test_sync_reports_cache_truth(self):
        resp = chat_sync(make_ctx([FULL]))
        self.assertEqual(resp["timings"]["cache_n"], 4096)
        self.assertEqual(resp["timings"]["prompt_n"], 512)
        self.assertEqual(resp["timings"]["prompt_ms"], 512.0)
        self.assertEqual(resp["timings"]["predicted_ms"], 40.0)
        self.assertEqual(resp["usage"]["prompt_tokens_details"], {"cached_tokens": 4096})
        # cached tokens are a subset of prompt_tokens, never added on top
        self.assertEqual(resp["usage"]["total_tokens"], resp["usage"]["prompt_tokens"] + resp["usage"]["completion_tokens"])

    def test_honest_zero_is_reported(self):
        resp = chat_sync(make_ctx([MISS]))
        self.assertEqual(resp["timings"]["cache_n"], 0)
        self.assertEqual(resp["timings"]["prompt_n"], 4608)
        self.assertEqual(resp["usage"]["prompt_tokens_details"], {"cached_tokens": 0})

    def test_legacy_engine_omits_fields(self):
        resp = chat_sync(make_ctx([LEGACY]))
        self.assertEqual(resp["usage"]["prompt_tokens"], 4608)
        self.assertNotIn("prompt_tokens_details", resp["usage"])
        for k in ("cache_n", "prompt_n", "prompt_ms", "predicted_ms"):
            self.assertNotIn(k, resp["timings"])
        self.assertIn("prefill_tokens_per_second", resp["timings"])  # existing fields untouched

    def test_stream_final_chunk_with_usage(self):
        chunk = chat_stream(make_ctx([FULL]), include_usage=True)
        self.assertEqual(chunk["timings"]["cache_n"], 4096)
        self.assertEqual(chunk["usage"]["prompt_tokens_details"], {"cached_tokens": 4096})

    def test_stream_without_usage_keeps_timings_only(self):
        chunk = chat_stream(make_ctx([FULL]), include_usage=False)
        self.assertEqual(chunk["timings"]["cache_n"], 4096)
        self.assertNotIn("usage", chunk)

    def test_two_generations_report_phase1_counts(self):
        ctx = ServerContext.__new__(ServerContext)
        ctx.max_seq, ctx.stop_ids = 4096, []
        ctx.id_think_start, ctx.id_think_end, ctx.id_tc_start = 601, 602, 501
        ctx.think_close_note_ids, ctx.thinking_loop_note_ids = [8], [9]
        ctx.thinking_loop_guard, ctx.thinking_answer_reserve = False, 0
        ctx._temp_explicit = True
        # phase 1 ends inside <think> (budget hit), phase 2 resumes and answers
        phase1 = [("tokens", [601] + ids("think")), ("done", FULL)]
        phase2 = [("tokens", ids("ans") + [602]), ("done",
                   {**FULL, "reused": 4608, "prefilled": 0, "prefill_ms": 10.0, "decode_ms": 5.0})]
        ctx.worker = Mock()
        # side_effect as a list yields the next item per call: give it generators,
        # which -- unlike list iterators -- support .close() as the server expects.
        ctx.worker.stream_tokens.side_effect = [(ev for ev in phase1), (ev for ev in phase2)]
        events = list(ctx._stream_reply_budgeted(
            [1, 2, 3], 64, (5, 0.0), "hybrid", 0.0, 1.0, 0, None))
        done = [payload for kind, payload in events if kind == "done"][-1]
        # phase 2 re-prefills the same prompt plus phase-1 output, so its counts
        # must not be added on top of phase 1's.
        self.assertEqual(done["reused"], 4096)
        self.assertEqual(done["prefilled"], 512)
        self.assertEqual(done["prefill_ms"], 512.0)
        self.assertEqual(done["reprefill_ms"], 10.0)
        self.assertEqual(done["phases"], 2)
        self.assertEqual(done["decode_ms"], 45.0)
        self.assertEqual(_cache_details(done)["cache_n"], 4096)
        self.assertEqual(_cache_details(done)["prompt_n"], 512)
        self.assertEqual(_cache_details(done)["phases"], 2)

    def test_multi_phase_cache_stays_within_prompt_tokens(self):
        """Real-machine shape: 28925-token prompt, both phases reuse 28672."""
        ctx = ServerContext.__new__(ServerContext)
        ctx.max_seq, ctx.stop_ids = 4096, []
        ctx.id_think_start, ctx.id_think_end, ctx.id_tc_start = 601, 602, 501
        ctx.think_close_note_ids, ctx.thinking_loop_note_ids = [8], [9]
        ctx.thinking_loop_guard, ctx.thinking_answer_reserve = False, 0
        ctx._temp_explicit = True
        prompt_tokens = 28925
        phase1 = [("tokens", [601] + ids("think")), ("done", {**FULL, "reused": 28672, "prefilled": 253})]
        phase2 = [("tokens", ids("ans") + [602]), ("done",
                   {**FULL, "reused": 28672, "prefilled": 457, "prefill_ms": 300.0})]
        ctx.worker = Mock()
        ctx.worker.stream_tokens.side_effect = [(ev for ev in phase1), (ev for ev in phase2)]
        events = list(ctx._stream_reply_budgeted(
            [1, 2, 3], 384, (5, 0.0), "hybrid", 0.0, 1.0, 0, None))
        done = [payload for kind, payload in events if kind == "done"][-1]
        timings = _cache_details(done)
        self.assertEqual(timings["cache_n"], 28672)
        self.assertEqual(timings["prompt_n"], 253)
        self.assertEqual(timings["cache_n"] + timings["prompt_n"], prompt_tokens)
        self.assertLessEqual(timings["cache_n"], prompt_tokens)
        self.assertEqual(_cached_tokens(done), 28672)
        self.assertEqual(timings["reprefill_ms"], 300.0)

    def test_two_phase_usage_cached_tokens_is_a_subset_of_prompt(self):
        # chat_sync sends a 4608-token prompt; 4096 reused + 512 prefilled == 4608.
        merged = {**FULL, "reprefill_ms": 300.0, "phases": 2}
        ctx = make_ctx([merged])
        resp = chat_sync(ctx)
        cached = resp["usage"]["prompt_tokens_details"]["cached_tokens"]
        self.assertEqual(cached, 4096)
        self.assertLessEqual(cached, resp["usage"]["prompt_tokens"])
        self.assertEqual(resp["timings"]["cache_n"], cached)
        self.assertEqual(resp["timings"]["cache_n"] + resp["timings"]["prompt_n"],
                         resp["usage"]["prompt_tokens"])
        self.assertEqual(resp["timings"]["phases"], 2)


class OtherApis(unittest.TestCase):
    def test_responses_uses_input_tokens_details(self):
        resp, _ = responses_call(make_ctx([FULL]), stream=False)
        self.assertEqual(resp["usage"]["input_tokens_details"], {"cached_tokens": 4096})
        self.assertNotIn("prompt_tokens_details", resp["usage"])
        self.assertEqual(resp["timings"]["cache_n"], 4096)
        resp2, _ = responses_call(make_ctx([LEGACY]), stream=False)
        self.assertNotIn("input_tokens_details", resp2["usage"])
        self.assertEqual(resp2["timings"], {})

    def test_anthropic_uses_cache_read_input_tokens(self):
        resp, _ = anthropic_sync(make_ctx([FULL]), stream=False)
        self.assertEqual(resp["usage"]["cache_read_input_tokens"], 4096)
        self.assertEqual(resp["usage"]["input_tokens"], 3)   # len(encode_chat) = 3
        resp2, _ = anthropic_sync(make_ctx([LEGACY]), stream=False)
        self.assertNotIn("cache_read_input_tokens", resp2["usage"])
        self.assertEqual(resp2["usage"], {"input_tokens": 3, "output_tokens": 3})


if __name__ == "__main__":
    unittest.main()
