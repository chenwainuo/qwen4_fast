"""GPU regression for the IQ engine. Requires two 12 GB CUDA devices."""

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from bench_iq_3090_4070 import PROMPTS_BOARD, _load_tok, build_prompt_ids


def reject(binary, extra, expected, **env):
    proc = subprocess.run(
        [binary, "--split-layers", *extra],
        env={**os.environ, **env},
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    if proc.returncode != 1 or expected not in proc.stderr:
        raise RuntimeError(f"Unexpected result for {extra}: {proc.stderr}")


def generate(cmd, requests, expected_reuse=None):
    result = subprocess.run(
        [*cmd, "--serve-stdin"],
        text=True,
        capture_output=True,
        check=False,
        input="\n".join([*requests, "QUIT", ""]),
        timeout=600,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    batches, tokens = [], []
    for line in result.stdout.splitlines():
        if line.startswith("T "):
            tokens.extend(map(int, line[2:].split(",")))
        elif line.startswith("DONE "):
            if not tokens or len(tokens) != int(line.split()[1]):
                raise RuntimeError(f"Incomplete response: {line}")
            batches.append(tokens)
            tokens = []
        elif line.startswith("ERR "):
            raise RuntimeError(line)
    if tokens or len(batches) != len(requests):
        raise RuntimeError("Missing response")
    if expected_reuse is not None:
        reused = [int(n) for n in re.findall(r"\[prefix-cache\] reused=(\d+)", result.stderr)]
        if reused != expected_reuse:
            raise AssertionError(f"Expected reuse {expected_reuse}, got {reused}")
    return batches


def main():
    parser = argparse.ArgumentParser()
    for key in ("bin", "model", "dflash", "ple-gguf", "tokenizer"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    direct = ["--ple-io", "direct", "--dflash", args.dflash]
    for invalid in (
        [],
        ["--ple-io", "direct"],
        ["--dflash", args.dflash],
        [*direct, "--force-vram-mb", "8192"],
    ):
        reject(args.bin, invalid, "requires --ple-io direct")
    reject(args.bin, direct, "requires two visible GPUs", CUDA_VISIBLE_DEVICES="0")

    tok = _load_tok(args.tokenizer)
    cases = list(PROMPTS_BOARD)
    for n in (950, 3850):
        text = " abc" * n + " Project Atlas reference: 7492813." + " xyz" * n
        cases.append((f"context-{n}", text + " What is the Project Atlas reference?"))
    prompts = [",".join(map(str, build_prompt_ids(tok, text))) for _, text in cases]
    # Reuse bridge slot zero with a one-token exact-path tail after two full chunks.
    tail = build_prompt_ids(tok, " abc" * 8200 + " What comes next?")
    if len(tail) < 8193:
        raise AssertionError("Need at least 8193 tokens for the split tail regression")
    cases.insert(-1, ("two-chunks-plus-one", ""))
    prompts.insert(-1, ",".join(map(str, tail[-8193:])))
    engine = [
        args.bin,
        "--model",
        args.model,
        "--ple-gguf",
        args.ple_gguf,
        *direct,
        "--kv",
        "int8",
        "--max-seq",
        "12288",
        "--pf-chunk",
        "4096",
        "--tree-stop-p",
        "0.22",
    ]
    modes = ("nospec", "dflash2", "hybrid")
    requests = [
        f"GEN {mode} 96 248046,248044 {ids}" for ids in prompts for mode in modes
    ]
    uncached = [*engine, "--no-prefix-cache"]
    reference = generate(uncached, requests[:: len(modes)])
    actual = generate([*uncached, "--split-layers"], requests)
    for i, tokens in enumerate(actual):
        case, mode = divmod(i, len(modes))
        if tokens != reference[case]:
            raise AssertionError(
                f"Token mismatch for {cases[case][0]} in {modes[mode]}"
            )
    long_requests = requests[-len(modes):]
    cached = generate(
        [*engine, "--split-layers", "--prefix-cache-slots", "2"],
        [long_requests[0], *long_requests, requests[0]],
        expected_reuse=[0, 4096, 4096, 4096, 0],
    )
    for mode, tokens in zip(("cold", *modes), cached):
        if tokens != reference[-1]:
            raise AssertionError(f"Split prefix cache mismatch in {mode}")
    if cached[-1] != reference[0]:
        raise AssertionError("Split prefix cache mismatch after a miss")
    print("Passed cold and warm split prefix cache checks")
    print(f"Passed {len(actual)} split requests against single-device greedy output")


if __name__ == "__main__":
    main()
