import json
import sys
import tempfile
import unittest
from pathlib import Path

from tools.serve import (
    STOP_TOKEN_IM_END,
    TOK_THINK_END,
    TOK_THINK_START,
    EngineWorker,
    ServerContext,
    _sampling_values,
    _validate_body,
    detect_thinking_loop,
)


MOCK_PENALTY_WORKER = r"""
import array
import json
import sys
import zlib

has_pen = ("--penalties" in sys.argv)
mismatch_once = ("--mismatch-once" in sys.argv)
log_path = sys.argv[sys.argv.index("--log") + 1]

caps = ["cancel_sigusr1", "delta_prompt"]
if has_pen:
    caps.append("sample_penalties")
print("CAPS " + " ".join(caps), flush=True)
print("READY", flush=True)

last_prompt = []
mismatched = False

def crc32_i64(ids):
    arr = array.array("q", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    return zlib.crc32(arr.tobytes()) & 0xFFFFFFFF

with open(log_path, "a", encoding="utf-8") as logf:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        parts = line.split()
        cmd = parts[0]
        pen = None
        if cmd == "GEN_S":
            ids = [int(x) for x in parts[8].split(",") if x]
        elif cmd == "GEN_SP":
            pen = [float(parts[7]), float(parts[8]), float(parts[9]), float(parts[10])]
            ids = [int(x) for x in parts[12].split(",") if x]
        elif cmd == "GEN_DS":
            plen = int(parts[8])
            crc = int(parts[9], 16)
            suf_s = parts[10]
            if plen > len(last_prompt) or crc32_i64(last_prompt[:plen]) != crc:
                print("ERR prefix_mismatch", flush=True)
                continue
            suf = [] if suf_s == "-" else [int(x) for x in suf_s.split(",") if x]
            ids = last_prompt[:plen] + suf
        elif cmd == "GEN_DSP":
            pen = [float(parts[7]), float(parts[8]), float(parts[9]), float(parts[10])]
            plen = int(parts[12])
            crc = int(parts[13], 16)
            suf_s = parts[14]
            if mismatch_once and not mismatched:
                mismatched = True
                logf.write(json.dumps({"cmd": cmd, "status": "mismatch", "pen": pen}) + "\n")
                logf.flush()
                print("ERR prefix_mismatch", flush=True)
                continue
            if plen > len(last_prompt) or crc32_i64(last_prompt[:plen]) != crc:
                print("ERR prefix_mismatch", flush=True)
                continue
            suf = [] if suf_s == "-" else [int(x) for x in suf_s.split(",") if x]
            ids = last_prompt[:plen] + suf
        else:
            print("ERR bad_request", flush=True)
            continue

        last_prompt = ids
        logf.write(json.dumps({"cmd": cmd, "len": len(ids), "pen": pen}) + "\n")
        logf.flush()
        print("T 42", flush=True)
        print("DONE 1 1000.0 100.0 1.000", flush=True)
"""


class _SimpleTok:
    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return -1

    def encode(self, text: str, add_special_tokens: bool = False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(chr(i) for i in ids if 0 <= i < 128)


class _LoopingWorker:
    """Phase 1 loops forever inside <think>; once prompt ends with </think>, emits clean answer."""

    def __init__(self, loop: bool = True):
        self.loop = loop
        self.sampling_enabled = True
        self.default_mode = "hybrid"
        self.calls = []

    def stream_tokens(self, prompt_ids, max_new, stop_ids, **kw):
        self.calls.append({"prompt_len": len(prompt_ids), "max_new": max_new, "kw": dict(kw)})
        if prompt_ids and prompt_ids[-1] == TOK_THINK_END:
            ans = [ord(c) for c in "Final answer: 42."] + [STOP_TOKEN_IM_END]
            yield ("tokens", ans)
            yield ("done", {"completion_tokens": len(ans), "prefill_tps": 1000.0, "decode_tps": 200.0, "avg_accept": 3.0})
            return

        if not self.loop:
            out = [ord(c) for c in "Quick thought."] + [TOK_THINK_END] + [ord(c) for c in "Done."] + [STOP_TOKEN_IM_END]
            yield ("tokens", out)
            yield ("done", {"completion_tokens": len(out), "prefill_tps": 1000.0, "decode_tps": 200.0, "avg_accept": 3.0})
            return

        # Emit a normal preamble, then repeat a 12-token clause indefinitely until generator is closed.
        preamble = [ord(c) for c in "Let me check... "]
        yield ("tokens", preamble)
        clause = [ord(c) for c in "Wait, retry."]
        emitted = len(preamble)
        while emitted < max_new:
            yield ("tokens", list(clause))
            emitted += len(clause)
        yield ("done", {"completion_tokens": emitted, "prefill_tps": 1000.0, "decode_tps": 200.0, "avg_accept": 3.0})


class TestServeQuality(unittest.TestCase):
    def test_sampling_penalty_validation(self):
        ok = _sampling_values({
            "presence_penalty": 1.5,
            "frequency_penalty": -0.5,
            "repetition_penalty": 1.15,
            "min_p": 0.05,
        })
        self.assertEqual(ok["presence_penalty"], 1.5)
        self.assertEqual(ok["frequency_penalty"], -0.5)
        self.assertEqual(ok["repetition_penalty"], 1.15)
        self.assertEqual(ok["min_p"], 0.05)

        for bad_body in (
            {"messages": [{"role": "user", "content": "hi"}], "presence_penalty": 2.5},
            {"messages": [{"role": "user", "content": "hi"}], "presence_penalty": -2.5},
            {"messages": [{"role": "user", "content": "hi"}], "frequency_penalty": float("nan")},
            {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 0.0},
            {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": -1.0},
            {"messages": [{"role": "user", "content": "hi"}], "repetition_penalty": 11.0},
            {"messages": [{"role": "user", "content": "hi"}], "min_p": -0.1},
            {"messages": [{"role": "user", "content": "hi"}], "min_p": 1.5},
            {"messages": [{"role": "user", "content": "hi"}], "min_p": True},
        ):
            self.assertIsNotNone(_validate_body(bad_body, "chat"), f"Expected error for {bad_body}")

    def test_worker_emits_gen_sp_and_gen_dsp_with_mismatch_retry(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "mock_pen.py"
            log_path = Path(td) / "pen.jsonl"
            script.write_text(MOCK_PENALTY_WORKER, encoding="utf-8")

            worker = EngineWorker(
                [sys.executable, str(script), "--penalties", "--mismatch-once", "--log", str(log_path)],
                default_mode="dflash2",
                sampling_enabled=True,
            )
            try:
                self.assertTrue(worker.sample_penalties_supported)
                p1 = list(range(100, 180))
                p2 = p1 + [901, 902]
                p3 = p2 + [903]

                # Turn 1: default penalties -> plain GEN_S
                list(worker.stream_tokens(p1, 4, []))
                # Turn 2: penalties active + shared prefix -> GEN_DSP -> mismatch -> auto-retry GEN_SP
                list(worker.stream_tokens(p2, 4, [], temperature=1.0, presence_penalty=1.5, min_p=0.05))
                # Turn 3: penalties active + shared prefix -> GEN_DSP succeeds directly
                list(worker.stream_tokens(p3, 4, [], temperature=1.0, presence_penalty=1.5, frequency_penalty=0.2, repetition_penalty=1.1, min_p=0.05))
            finally:
                worker.stop()

            recs = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["cmd"] for r in recs], ["GEN_S", "GEN_DSP", "GEN_SP", "GEN_DSP"])
            self.assertEqual(recs[1]["status"], "mismatch")
            self.assertEqual(recs[2]["pen"], [1.5, 0.0, 1.0, 0.05])
            self.assertEqual(recs[3]["pen"], [1.5, 0.2, 1.1, 0.05])

    def test_worker_legacy_binary_without_penalties_cap(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "mock_legacy.py"
            log_path = Path(td) / "legacy.jsonl"
            script.write_text(MOCK_PENALTY_WORKER, encoding="utf-8")

            worker = EngineWorker(
                [sys.executable, str(script), "--log", str(log_path)],
                default_mode="dflash2",
                sampling_enabled=True,
            )
            try:
                self.assertFalse(worker.sample_penalties_supported)
                p1 = list(range(100, 180))
                p2 = p1 + [901]
                list(worker.stream_tokens(p1, 4, [], temperature=1.0, presence_penalty=1.5))
                list(worker.stream_tokens(p2, 4, [], temperature=1.0, presence_penalty=1.5))
            finally:
                worker.stop()

            recs = [json.loads(l) for l in log_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual([r["cmd"] for r in recs], ["GEN_S", "GEN_DS"])

    def test_detect_thinking_loop_precision_and_recall(self):
        # Non-repeating text never triggers
        self.assertEqual(detect_thinking_loop(list(range(500))), 0)
        # Only 3 repeats of a 20-token block (60 tokens < 96) does not trigger
        self.assertEqual(detect_thinking_loop(list(range(20)) * 3), 0)
        # 8 repeats of a 12-token block (96 tokens) with arbitrary preamble triggers with period 12
        self.assertEqual(detect_thinking_loop(list(range(1000, 1050)) + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] * 8), 12)
        # 4 repeats of a 40-token paragraph (160 tokens) triggers with period 40
        para = list(range(200, 240))
        self.assertEqual(detect_thinking_loop([99, 98, 97] + para * 4), 40)

    def test_thinking_budget_replays_media_for_answer(self):
        worker = _LoopingWorker()
        ctx = ServerContext(worker, _SimpleTok(), "qwen4", "high", 256, "test")
        media = ["IMG first\n", "IMG2 second\n"]
        prompt = [248056, 248056, TOK_THINK_START]
        list(ctx.stream_reply(prompt, 256, (16, 0.0), img_lines=media, starts_in_think=True))
        self.assertEqual([call["kw"]["img_lines"] for call in worker.calls], [media, media])

    def test_thinking_loop_guard_breaks_loop_and_answers(self):
        worker = _LoopingWorker(loop=True)
        ctx = ServerContext(
            worker=worker,
            tokenizer=_SimpleTok(),
            model_id="qwen4",
            default_reasoning_effort="high",
            default_max_tokens=2048,
            backend_desc="test",
            thinking_loop_guard=True,
        )
        prompt = [ord("H"), ord("i"), TOK_THINK_START]
        out = []
        for ev_type, payload in ctx.stream_reply(prompt, 2048, None, temperature=1.0, starts_in_think=True):
            if ev_type == "tokens":
                out.extend(payload)

        # Two phases: phase 1 broken cleanly around ~112 tokens (instead of 2048!), phase 2 answers
        self.assertEqual(len(worker.calls), 2)
        self.assertIn(TOK_THINK_END, out)
        after_close = out[out.index(TOK_THINK_END) + 1:]
        self.assertIn("Final answer: 42.", _SimpleTok().decode(after_close))
        self.assertLess(len(out), 300)

        # Non-looping worker finishes in a single generation with zero interference
        clean_worker = _LoopingWorker(loop=False)
        ctx_clean = ServerContext(
            worker=clean_worker,
            tokenizer=_SimpleTok(),
            model_id="qwen4",
            default_reasoning_effort="high",
            default_max_tokens=2048,
            backend_desc="test",
            thinking_loop_guard=True,
        )
        out2 = []
        for ev_type, payload in ctx_clean.stream_reply(prompt, 2048, None, temperature=1.0, starts_in_think=True):
            if ev_type == "tokens":
                out2.extend(payload)
        self.assertEqual(len(clean_worker.calls), 1)
        self.assertIn("Done.", _SimpleTok().decode(out2))

    def test_thinking_answer_reserve_prevents_empty_answers(self):
        class _LongThinkWorker:
            def __init__(self):
                self.sampling_enabled = True
                self.default_mode = "hybrid"
                self.calls = []

            def stream_tokens(self, prompt_ids, max_new, stop_ids, **kw):
                self.calls.append(max_new)
                if prompt_ids and prompt_ids[-1] == TOK_THINK_END:
                    ans = [ord(c) for c in "Reserved answer OK."] + [STOP_TOKEN_IM_END]
                    yield ("tokens", ans)
                    yield ("done", {"completion_tokens": len(ans), "prefill_tps": 1000.0, "decode_tps": 200.0, "avg_accept": 3.0})
                    return
                # Non-repeating thinking tokens filling phase-1 budget cleanly
                out = [65 + (i % 26) + (32 if (i // 26) % 2 else 0) for i in range(max_new)]
                yield ("tokens", out)
                yield ("done", {"completion_tokens": len(out), "prefill_tps": 1000.0, "decode_tps": 200.0, "avg_accept": 3.0})

        worker = _LongThinkWorker()
        ctx = ServerContext(
            worker=worker,
            tokenizer=_SimpleTok(),
            model_id="qwen4",
            default_reasoning_effort="high",
            default_max_tokens=1536,
            backend_desc="test",
            thinking_answer_reserve=512,
        )
        prompt = [ord("Q"), TOK_THINK_START]
        out = []
        for ev_type, payload in ctx.stream_reply(prompt, 1536, None, temperature=0.0, starts_in_think=True):
            if ev_type == "tokens":
                out.extend(payload)

        # Phase 1 gets 1536 - 512 = 1024 thinking tokens; closes </think> and reserves 512 for visible answer
        self.assertEqual(worker.calls[0], 1024)
        self.assertEqual(len(worker.calls), 2)
        self.assertIn(TOK_THINK_END, out)
        after = _SimpleTok().decode(out[out.index(TOK_THINK_END) + 1:])
        self.assertIn("Reserved answer OK.", after)


if __name__ == "__main__":
    unittest.main()
