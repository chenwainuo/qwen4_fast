#!/usr/bin/env python3
"""
End-to-end exactness & speed verification harness for qwen4_fast (zero-Python C++/CUDA).
Checks nospec against dflash2 and, with --all, hybrid on every selected prompt.
"""
import os
import re
import subprocess
import sys


MODE_ARMS = {
    "nospec": ("nospec",), "dflash2": ("dflash2",), "hybrid": ("hybrid",),
    "both": ("nospec", "dflash2"), "hybrid-both": ("nospec", "hybrid"),
    "all": ("nospec", "dflash2", "hybrid"),
}


def verify_engine_output(stdout, mode, count):
    """Require one complete result per request and exact IDs in comparison modes."""
    if count < 1:
        raise SystemExit("FAIL: no prompts requested")
    arms = MODE_ARMS[mode]
    outputs, lines = {}, {}
    # Blackwell omits the prompt header for a single request.
    idx = 0 if count == 1 else None
    tag = None
    for line in stdout.splitlines():
        if line.startswith("=== PROMPT_IDX "):
            header = re.match(r"^=== PROMPT_IDX (\d+)(?:\s|$)", line)
            if not header:
                raise SystemExit(f"FAIL: invalid prompt index in {line!r}")
            idx = int(header[1])
            if not 0 <= idx < count or idx in outputs:
                raise SystemExit(f"FAIL: unexpected or duplicate prompt {idx}")
            outputs[idx] = {}
            tag = None
            continue
        stat = re.match(r"^\[(NOSPEC|DFLASH2|HYBRID|PARITY)\]", line)
        tokens = re.match(r"^ALL_(NOSPEC|DFLASH2|HYBRID)_IDS:(.*)", line)
        if not stat and not tokens:
            continue
        if idx is None:
            raise SystemExit("FAIL: missing prompt index in batch output")
        result = outputs.setdefault(idx, {})
        info = lines.setdefault(idx, {})
        if stat:
            tag = stat[1].lower()
            if tag in info:
                raise SystemExit(f"FAIL: duplicate {tag} statistics for prompt {idx}")
            info[tag] = line
            continue
        arm = tokens[1].lower()
        # IQ and Metal label the [HYBRID] stream ALL_DFLASH2_IDS.
        if arm == "dflash2" and tag == "hybrid":
            arm = "hybrid"
        if arm in result or arm not in arms or not re.fullmatch(r"\d+(?:,\d+)*", tokens[2].strip()):
            raise SystemExit(f"FAIL: invalid, empty or duplicate {arm} output for prompt {idx}")
        result[arm] = [int(x) for x in tokens[2].split(",")]
        tag = None

    for idx in range(count):
        result = outputs.get(idx, {})
        info = lines.get(idx, {})
        for arm in arms:
            if not result.get(arm):
                raise SystemExit(f"FAIL: missing {arm} output for prompt {idx}")
            ids = result[arm]
            # Integrity: a bare ALL_*_IDS line is not evidence of a complete run.
            # Require the arm's statistics line and a declared token count that
            # matches the emitted IDs, so two identical truncated streams cannot
            # pass parity by themselves.
            stat_line = info.get(arm)
            if not stat_line:
                raise SystemExit(f"FAIL: missing {arm} statistics for prompt {idx}")
            declared = re.search(r"\]\s+(\d+)\s+tokens\b", stat_line)
            if not declared:
                raise SystemExit(f"FAIL: {arm} statistics lack a token count for prompt {idx}")
            if int(declared[1]) != len(ids):
                raise SystemExit(f"FAIL: incomplete {arm} output for prompt {idx} ({len(ids)}/{declared[1]})")
            ref = result[arms[0]]
            if ids != ref:
                diff = next((i for i, (a, b) in enumerate(zip(ref, ids)) if a != b), min(len(ref), len(ids)))
                raise SystemExit(f"PARITY FAIL: prompt {idx} nospec vs {arm} at index {diff} "
                                 f"(lengths {len(ref)} vs {len(ids)})")
        parity = info.get("parity")
        if parity and not re.search(r"\bPASS\b", parity):
            raise SystemExit(f"PARITY FAIL: prompt {idx} {parity}")
    return outputs, lines


def load_tokenizer(path="/root/models/qwen4_nvfp4"):
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    except Exception:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(f"{path}/tokenizer.json")
        class _Wrap:
            def encode(self, s): return t.encode(s).ids
            def decode(self, ids): return t.decode(ids)
        return _Wrap()

PROMPTS = [
    ("code", "Write a fast, complete Python implementation of a Fenwick tree (Binary Indexed Tree) with range sum queries, point updates, and binary lifting search. Include docstrings and examples:\n\n```python\n"),
    ("math", "Solve step by step: A train leaves Station A at 9:00 AM traveling at 72 km/h. Another train leaves Station B (396 km away) at 9:30 AM traveling toward Station A at 90 km/h. At what exact time do they meet, and how far from Station A? Show every step clearly."),
    ("reason", "Explain in detail how NVIDIA Blackwell NVFP4 micro-scaling (E2M1 with block-16 FP8 E4M3 scales) differs from MXFP8 (block-32 UE8M0 scales) and why MoE speculative decoding becomes memory-bandwidth bound due to expert-union blowup."),
    ("edit", "Refactor the following Python class to add full type annotations and a `range_sum(left, right)` method while keeping every existing method, docstring, and comment intact:\n\n```python\nclass FenwickTree:\n    \"\"\"Fenwick tree (Binary Indexed Tree) for prefix sums.\"\"\"\n\n    def __init__(self, n):\n        self.n = n\n        self.tree = [0] * (n + 1)\n\n    def add(self, index, delta):\n        \"\"\"Add delta to element at 1-based index.\"\"\"\n        i = index\n        while i <= self.n:\n            self.tree[i] += delta\n            i += i & -i\n\n    def prefix_sum(self, index):\n        \"\"\"Return sum of elements [1..index].\"\"\"\n        s = 0\n        i = index\n        while i > 0:\n            s += self.tree[i]\n            i -= i & -i\n        return s\n```\n\nRefactored code:\n```python\n"),
    ("json", "Extract a strict JSON product listing and trust-and-safety review matching this exact schema:\n{\"title\": string, \"brand\": string, \"category\": string, \"condition\": string, \"price_usd\": number, \"currency\": \"USD\", \"attributes\": {\"color\": string, \"storage_gb\": number, \"battery_health_pct\": number, \"includes_box\": boolean, \"includes_charger\": boolean}, \"safeguard\": {\"status\": \"approved\"|\"review\"|\"rejected\", \"risk_score\": number, \"policy_flags\": [string], \"summary\": string}}\n\nSeller input:\nTitle: Apple iPhone 15 Pro 256GB Natural Titanium Unlocked Mint w/ Box & USB-C Cable\nPrice: $749\nNotes: Bought Nov 2024, battery health 96%, zero scratches on screen or frame, original box and braided USB-C cable included, no wall adapter, IMEI clean, carrier unlocked.\n\nStrict JSON output:\n```json\n"),
]

def main():
    max_new = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 256
    extra = sys.argv[2:] if (len(sys.argv) > 1 and sys.argv[1].isdigit()) else sys.argv[1:]

    tok_path = "/root/models/qwen4_nvfp4"
    bin_path = "./qwen4_fast" if os.path.exists("./qwen4_fast") else "/root/qwen4_engine/qwen4_fast"
    passthrough_kv = []
    i = 0
    while i < len(extra):
        if extra[i] == "--tokenizer" and i + 1 < len(extra):
            tok_path = extra[i + 1]; i += 2; continue
        if extra[i] == "--bin" and i + 1 < len(extra):
            bin_path = extra[i + 1]; i += 2; continue
        if extra[i] in ("--model", "--dflash", "--ple-dir") and i + 1 < len(extra):
            passthrough_kv.extend([extra[i], extra[i + 1]]); i += 2; continue
        i += 1

    sel = PROMPTS[:1] if "--quick" in extra else PROMPTS
    if not sel or max_new < 1:
        raise SystemExit("FAIL: parity requires prompts and a positive generation length")
    tok = load_tokenizer(tok_path)
    encoded = [(name, tok.encode(prompt)) for name, prompt in sel]
    ids_list_arg = ";".join(",".join(str(x) for x in ids) for _, ids in encoded)

    mode = "all" if "--all" in extra else "both"
    cmd = [bin_path, "--mode", mode, "--ids-list", ids_list_arg, "--max-new", str(max_new)] + passthrough_kv
    i = 0
    while i < len(extra):
        f = extra[i]
        if f in ("--df-bf16", "--df-fp8-lm", "--no-df-nvfp4-mlp", "--df-nvfp4-attn",
                 "--fp8-lmhead", "--nvfp4-lmhead", "--jmeans-lmhead", "--jmeans-fp8",
                 "--fp6", "--fp4", "--dense-bf16", "--hc-bf16",
                 "--shared-bf16", "--shared-fp8", "--shared-mxfp8",
                 "--attn-mxfp8", "--attn-mxfp6", "--attn-nvfp4",
                 "--moe-w4a4", "--no-moe-w4a4", "--no-hc-16split", "--no-hc-up-nosplit",
                 "--no-pdl", "--no-l2pin", "--l2pin", "--quiet", "--no-chunked-prefill",
                 "--no-qsa-sparse", "--qsa-sparse"):
            cmd.append(f)
        elif f in ("--df-vocab", "--stop-ids", "--max-seq", "--kv") and i + 1 < len(extra):
            cmd.extend([f, extra[i + 1]])
            i += 1
        i += 1
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print("STDOUT:", p.stdout)
        print("STDERR:", p.stderr)
        sys.exit(p.returncode)

    for line in p.stdout.splitlines():
        if not line.startswith("ALL_"):
            print(" ", line)
    results, _ = verify_engine_output(p.stdout, mode, len(encoded))
    for idx, (name, _) in enumerate(encoded):
        ids = results[idx]["nospec"]
        for arm in MODE_ARMS[mode][1:]:
            print(f"[{name}] PARITY (nospec vs {arm}): {len(ids)}/{len(ids)} identical  [100.000% BIT-EXACT!]")
        print(f"  [{name}] Output preview: {tok.decode(ids[:70])[:240]!r}")

if __name__ == "__main__":
    main()
