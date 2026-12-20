"""CPU-only phase accounting with the real budgeted generator and HTTP handlers."""
import io
import threading
import unittest
from contextlib import redirect_stderr
from unittest.mock import Mock, patch

from tools import serve
from tests.test_serve_validation import base_body, make_server_ctx, post


def phase(tokens, **stats):
    yield "tokens", tokens
    yield "done", dict(completion_tokens=len(tokens), **stats)


class PhaseAccounting(unittest.TestCase):
    def test_decode_excludes_first_token_of_each_phase(self):
        for with_ms in (False, True):
            for length in (1, 5):
                with self.subTest(with_ms=with_ms, length=length):
                    ctx = make_server_ctx()
                    ctx.think_close_note_ids = [7, 8]
                    first = dict(decode_ms=10, decode_tps=0) if with_ms else dict(decode_tps=100)
                    last = dict(decode_ms=20, decode_tps=1) if with_ms else dict(decode_tps=200)
                    ctx.worker.stream_tokens = Mock(side_effect=[
                        phase([10, 10], **first), phase([11] * length, **last)])
                    events = list(ctx.stream_reply([1], 64, think_budget=(2, 0.0)))
                    stats = events[-1][1]
                    self.assertAlmostEqual(stats["decode_tps"], 5 / 0.03 if length == 5 else 100.0)
                    self.assertTrue(stats["timing_complete"])
                    self.assertEqual(stats["timed_tokens"], 2 + length)
                    self.assertEqual(stats["untimed_tokens"], 0)
                    self.assertEqual(stats["injected_tokens"], 3)
                    self.assertEqual(stats["completion_tokens"], 5 + length)
                    self.assertEqual([p["end"] for p in stats["phase_details"]], ["limit", "engine_stop"])
                    self.assertNotIn("avg_accept", stats)
                    self.assertEqual(stats.get("decode_ms"), 30 if with_ms else None)

    def test_missing_second_clock_preserves_first_prompt_and_measured_rates(self):
        ctx = make_server_ctx()
        ctx.worker.stream_tokens = Mock(side_effect=[
            phase([10, ctx.id_think_end], decode_ms=10, prefill_ms=5, reused=0, prefilled=1, avg_accept=2),
            phase([11, 11, serve.STOP_TOKEN_IM_END], avg_accept=9)])
        stats = list(ctx.stream_reply([1], 64, think_budget=(2, 0.0)))[-1][1]
        self.assertFalse(stats["timing_complete"])
        self.assertEqual(stats["untimed_tokens"], 3)
        self.assertEqual(stats["injected_tokens"], 0)
        self.assertEqual(stats["decode_tps"], 100)
        self.assertEqual(stats["avg_accept"], 2)
        timing = serve._cache_details(stats)
        self.assertEqual(timing["phase_details"][1], {"tokens": 3, "timed": False, "end": "eos"})
        self.assertEqual((timing["cache_n"], timing["prompt_n"], timing["prompt_ms"]), (0, 1, 5))
        self.assertNotIn("predicted_ms", timing)
        self.assertNotIn("reprefill_ms", timing)

    @staticmethod
    def looping_ctx():
        ctx = make_server_ctx()
        ctx.thinking_loop_guard = True
        ctx.think_loop_note_ids = []
        ctx.worker.stream_tokens = Mock(side_effect=[
            phase([ord('x')] * 96, decode_tps=999),
            phase([ord('a')] * 5, decode_ms=80, prefill_ms=12, prefill_tps=100, avg_accept=2)])
        return ctx

    def test_interrupted_first_phase_http(self):
        for path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
            with self.subTest(path=path), redirect_stderr(io.StringIO()) as log:
                ctx = self.looping_ctx()
                body = base_body(path)
                body["max_output_tokens" if path.endswith("responses") else "max_tokens"] = 102
                code, obj, _ = post(ctx, path, body)
                self.assertEqual(code, 200)
                self.assertEqual(ctx.last_completion_tokens, 102)
                self.assertFalse(ctx.last_timing_complete)
                self.assertIn("phase_stats_missing phases=1/2 tokens=96", log.getvalue())
                self.assertIn("prefill=n/a tok/s decode=50.0 tok/s accept=2.00x", log.getvalue())
                self.assertIn("timed_tokens=5 untimed_tokens=96 injected_tokens=1", log.getvalue())
                if path.endswith("messages"):
                    self.assertEqual(obj["usage"]["output_tokens"], 102)
                    self.assertNotIn("timings", obj)
                    continue
                t = obj["timings"]
                self.assertEqual(t["phase_details"][0], {"tokens": 96, "end": "loop_guard", "timed": False})
                self.assertFalse(t["timing_complete"])
                self.assertEqual(t["timed_tokens"] + t["untimed_tokens"] + t["injected_tokens"], 102)
                self.assertEqual(t["reprefill_ms"], 12)
                self.assertNotIn("predicted_ms", t)
                self.assertNotIn("prompt_ms", t)
                self.assertNotIn("prefill_tokens_per_second", t)
                if path.endswith("completions"):
                    self.assertEqual(t["decode_tokens_per_second"], 50)
                    self.assertEqual(obj["usage"]["completion_tokens"], 102)
                else:
                    self.assertEqual(obj["usage"]["output_tokens"], 102)

    def test_no_room_for_continuation_omits_unmeasured_rates_in_chat(self):
        path = "/v1/chat/completions"
        for stream in (False, True):
            with self.subTest(stream=stream), redirect_stderr(io.StringIO()) as log:
                ctx = self.looping_ctx()
                body = dict(base_body(path), max_tokens=97, stream=stream, stream_options={"include_usage": True})
                events = []
                handler = serve.make_handler(ctx)
                with (patch.object(serve, "make_handler", return_value=handler),
                      patch.object(handler, "_peer_closed", return_value=False),
                      patch.object(handler, "_send_sse", lambda self, obj: events.append(obj) or True)):
                    code, obj, _ = post(ctx, path, body)
                self.assertEqual(code, 200)
                final = events[-1] if stream else obj
                self.assertEqual(final["usage"]["completion_tokens"], 96)
                t = final["timings"]
                self.assertEqual((t["phases"], t["untimed_tokens"], t["injected_tokens"]), (1, 96, 0))
                self.assertFalse(t["timing_complete"])
                for key in ("prefill_tokens_per_second", "decode_tokens_per_second", "spec_avg_accept"):
                    self.assertNotIn(key, t)
                self.assertIn("prefill=n/a tok/s decode=n/a tok/s accept=n/a", log.getvalue())

    def test_short_done_distinguishes_missing_rates_from_zero(self):
        worker = serve.EngineWorker.__new__(serve.EngineWorker)
        worker.proc = Mock(stdin=io.StringIO(), stdout=io.StringIO("DONE 1 0\n"))
        worker.proc.poll.return_value = None
        worker.lock = threading.Lock()
        worker.default_mode = "hybrid"
        worker.sampling_enabled = worker.delta_prompt_supported = False
        stats = list(worker.stream_tokens([1], 1, []))[-1][1]
        self.assertEqual(stats, {"completion_tokens": 1, "prefill_tps": 0.0})
        self.assertEqual(serve._log_rates(stats), "prefill=0 tok/s decode=n/a tok/s accept=n/a")


if __name__ == "__main__":
    unittest.main()
