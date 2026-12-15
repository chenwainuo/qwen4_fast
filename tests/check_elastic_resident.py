"""Paired greedy checks for ElasticKV with and without --kv-resident on the same weights."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from serve import EngineWorker


def code_scenarios(tokenizer_dir, lengths, repeats):
    """Use a local code excerpt with a complete chat prompt for decode timing."""
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(Path(tokenizer_dir) / "tokenizer.json"))
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False).ids

    intro = encode("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                   "<|im_start|>user\nRead this excerpt from a Python inference server.\n\n")
    excerpt = encode((ROOT / "tools/serve.py").read_text(encoding="utf-8"))
    question = encode("\n\nExplain the engine worker protocol and write a Python unit test for it."
                      "<|im_end|>\n<|im_start|>assistant\n<think></think>\n")
    for n in lengths:
        cut = n - len(intro) - len(question)
        source = excerpt
        if cut > len(source):
            engine = (ROOT / "csrc/engine_iq.cu").read_text(encoding="utf-8")
            source = source + encode("\n\nNative engine source follows.\n" + engine)
        if not 0 < cut <= len(source):
            raise ValueError("Choose a length that fits the server and engine source")
        ids = intro + source[:cut] + question
        for rep in range(repeats):
            for mode in ("nospec", "dflash2", "hybrid"):
                yield f"{n}-{rep}", mode, ids


def run(args):
    cmd = [str(args.engine.resolve()), "--model", os.environ["QWEN4_TEST_MODEL"],
           "--ple-gguf", os.environ["QWEN4_TEST_PLE"],
           "--dflash", os.environ["QWEN4_TEST_DFLASH"], "--expert-profile", str(ROOT / "profiles/expert_profile_q4ep.bin"),
           "--dynamic-ctx", "--kv", "int8", "--kv-vram-mb", str(args.vram), "--kv-ram-mb", str(args.ram),
           "--vram-reserve-mb", str(args.reserve), "--prefix-cache-slots", str(args.slots),
           "--ple-io", args.ple, "--serve-stdin"]
    if args.resident:
        cmd.extend(["--kv-resident", str(args.resident)])
    if args.ssd:
        cmd.extend(["--kv-ssd-dir", str(args.ssd), "--kv-ssd-mb", "512"])
    reference = {}
    if args.reference:
        for row in map(json.loads, args.reference.read_text().splitlines()):
            reference[(row["case"], row["mode"])] = row
    cases = code_scenarios(os.environ["QWEN4_TEST_TOKENIZER"], args.lengths, args.repeats)
    seen = {}
    mismatches = 0
    worker = EngineWorker(cmd)
    try:
        with args.output.open("x", encoding="utf-8") as log:
            for case, mode, ids in cases:
                start = time.perf_counter()
                tokens, stats, first = [], None, None
                for kind, data in worker.stream_tokens(ids, args.tokens, [248046, 248044], mode=mode):
                    if kind == "tokens":
                        if first is None:
                            first = round((time.perf_counter() - start) * 1000, 1)
                        tokens.extend(data)
                    elif kind == "done":
                        stats = data
                if not tokens or not stats or stats["completion_tokens"] != len(tokens):
                    raise RuntimeError(f"Incomplete reply for {case}, {mode}")
                prefix = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                same = seen.setdefault(prefix, tokens) == tokens
                if args.reference:
                    ref = reference.pop((case, mode))
                    same = same and ref["input_hash"] == prefix and ref["tokens"] == tokens
                mismatches += int(not same)
                kv = worker.query_kv_stats()
                row = dict(case=case, mode=mode, tokens=tokens, input_hash=prefix, ttft_ms=first,
                           tps=stats["decode_tps"], kv=kv, match=same)
                print(json.dumps(row), file=log, flush=True)
                print(case, mode, len(tokens), first, row["tps"], kv["ram_pages"], kv["ssd_pages"],
                      "OK" if same else "DIFF", flush=True)
    finally:
        worker.stop()
    print(f"{mismatches} mismatches, {len(reference)} unchecked reference rows")
    return int(bool(mismatches or reference))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", type=Path, required=True)
    ap.add_argument("--vram", type=int, default=128)
    ap.add_argument("--ram", type=int, default=4096)
    ap.add_argument("--ssd", type=Path)
    ap.add_argument("--reserve", type=int, default=2304)
    ap.add_argument("--resident", type=int, default=0)
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--ple", choices=["ram", "direct"], default="direct")
    ap.add_argument("--lengths", nargs="+", type=int, default=[8193, 16385, 32769, 65537])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    args = ap.parse_args()
    if min(args.lengths) <= 0 or args.repeats <= 0 or args.tokens <= 0:
        ap.error("lengths, repeats and tokens must be positive")
    sys.exit(run(args))
