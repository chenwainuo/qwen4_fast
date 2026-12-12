#!/usr/bin/env python3
"""Deterministic PLE GPU-validation prompt files (fixed LCG, no tokenizer needed —
parity runs feed identical token ids to every binary)."""
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else "docs/ple/gpu"
os.makedirs(OUT, exist_ok=True)

chat = "151644,872,198,9707,151645,198,151644,77091,198"


def lcg_stream(seed):
    x = seed
    while True:
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        yield 1000 + (x >> 33) % 246000


def make(n, seed, eos_every=0):
    g = lcg_stream(seed)
    toks = [next(g) for _ in range(n)]
    if eos_every:
        for i in range(eos_every, n, eos_every):
            toks[i] = 248044  # PLE EOS boundary reset
    return ",".join(str(t) for t in toks)


short = [chat, make(24, 1)]
full = [chat, make(24, 1), make(512, 2, eos_every=97), make(1536, 3, eos_every=211),
        make(3072, 4, eos_every=401), make(8192, 5, eos_every=733)]

with open(os.path.join(OUT, "prompts_short.txt"), "w") as f:
    f.write("\n".join(short) + "\n")
with open(os.path.join(OUT, "prompts_full.txt"), "w") as f:
    f.write("\n".join(full) + "\n")
print("wrote", OUT, [len(p.split(",")) for p in full])
