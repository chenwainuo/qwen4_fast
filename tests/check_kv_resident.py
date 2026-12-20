#!/usr/bin/env python3
r"""Compare native greedy INT8 KV with --kv-resident 0 and 16384.

  python tests/check_kv_resident.py --self-check
  python tests/check_kv_resident.py --log-dir /path/to/new-log-dir \
      ./qwen4_fast_iq --model MODEL --ple-gguf PLE --dflash DRAFT --max-seq 65536

Put runner options before the binary and common native argv after it. The
runner sets serve-stdin, INT8 KV, residency, 4096-token chunks, one prefix
slot, temperature zero and an empty stop list in both launches. Set
--max-seq to at least the largest prompt length + --max-new + 16. The
native startup and request logs, exact argv and replayable stdin are saved
in --log-dir (a fresh temporary directory by default).
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

from check_prefix_cache import make_prompt

CHUNK = 4096
RESIDENT = 16384
RESIDENT_RE = re.compile(r"--kv-resident ON: \d+ slots/layer \((\d+) tokens/layer,")
MODES = ("nospec", "dflash2", "hybrid")


class Case(NamedTuple):
    name: str
    ids: list[int]
    reused: int


def make_cases(lengths):
    cases = []
    for n in lengths:
        base = make_prompt(n, tail_seed=n)
        checkpoint = (n - 1) // CHUNK * CHUNK
        # Establish a 4K checkpoint before extending into the offloaded KV.
        shallow = CHUNK if checkpoint > CHUNK else 0
        if shallow:
            cases.append(Case(f"{n}/prime-4k", base[:CHUNK + 64], 0))
        cases.append(Case(f"{n}/base", base, shallow))
        if checkpoint:
            cases.append(Case(f"{n}/repeat", base, checkpoint))
            tail_edit = base.copy()
            tail_edit[-1] ^= 1
            cases.append(Case(f"{n}/tail-edit", tail_edit, checkpoint))
        early_edit = base.copy()
        early_edit[0] ^= 1
        cases.append(Case(f"{n}/early-edit", early_edit, 0))
    return cases


def parse_tokens(stdout, labels, max_new):
    startup, ready, responses = ("\n" + stdout).partition("\nREADY\n")
    if not ready:
        raise ValueError("missing READY in engine stdout")
    streams, tokens = [], []
    for line in responses.splitlines():
        label = labels[len(streams)] if len(streams) < len(labels) else "after final request"
        if re.fullmatch(r"T [0-9]+(?:,[0-9]+)*", line):
            tokens.extend(map(int, line[2:].split(",")))
        elif re.fullmatch(r"DONE [0-9]+ \S+ \S+ \S+(?: [A-Za-z_][A-Za-z0-9_]*=\S+)*", line):
            if int(line.split()[1]) != max_new or len(tokens) != max_new:
                raise ValueError(f"{label}: expected {max_new} tokens, got {len(tokens)} and {line}")
            streams.append(tokens)
            tokens = []
        else:
            raise ValueError(f"{label}: unexpected native output {line!r}")
    if tokens or len(streams) != len(labels):
        raise ValueError(f"expected {len(labels)} completed requests, got {len(streams)}")
    return startup, streams


def check_resident(stdout, resident):
    found = RESIDENT_RE.findall(stdout)
    if resident:
        if found != [str(RESIDENT)]:
            raise ValueError(f"--kv-resident {RESIDENT}: expected exactly one ON marker "
                             f"for {RESIDENT} tokens/layer, got {found or 'none'}")
    elif found:
        raise ValueError(f"--kv-resident 0: unexpected ON marker ({found[0]} tokens/layer)")


def check_counts(stderr, requests):
    got = re.findall(r"^\[prefix-cache\] reused=(\d+) prefilled=(\d+)\b", stderr, re.M)
    if len(got) != len(requests):
        raise ValueError(f"expected {len(requests)} prefix-cache count lines, got {len(got)}")
    for (mode, case), pair in zip(requests, got):
        expected = (case.reused, len(case.ids) - case.reused)
        actual = tuple(map(int, pair))
        if actual != expected:
            raise ValueError(f"{mode}/{case.name}: reused/prefilled {actual}, expected {expected}")


def check_equal(reference, candidate, label):
    if len(reference) != len(candidate):
        raise ValueError(f"{label}: token counts differ ({len(reference)} vs {len(candidate)})")
    for index, (left, right) in enumerate(zip(reference, candidate), 1):
        if left != right:
            raise ValueError(f"{label}: token {index} differs ({left} vs {right})")


def run(args, engine, log_dir):
    cases = make_cases(args.prompt_lengths)
    requests = [(mode, case) for mode in args.modes for case in cases]
    labels = [f"{mode}/{case.name}" for mode, case in requests]
    wire = log_dir / "requests.stdin"
    with wire.open("w", encoding="ascii") as f:
        for mode, case in requests:
            ids = ",".join(map(str, case.ids))
            f.write(f"GEN {mode} {args.max_new} - {ids}\n")
        f.write("QUIT\n")

    common = [engine, *args.engine_args, "--kv", "int8", "--pf-chunk", str(CHUNK),
              "--prefix-cache-slots", "1", "--temp", "0", "--stop-ids", "", "--serve-stdin"]
    commands = {n: [*common, "--kv-resident", str(n)] for n in (0, RESIDENT)}
    (log_dir / "run.json").write_text(json.dumps({
        "cwd": str(Path.cwd()), "argv": commands, "requests": labels,
        "max_new": args.max_new, "timeout_seconds": args.timeout,
    }, indent=2) + "\n", encoding="utf-8")

    results = {}
    for resident, argv in commands.items():
        stdout = log_dir / f"resident-{resident}.stdout.log"
        stderr = log_dir / f"resident-{resident}.stderr.log"
        print(f"Running --kv-resident {resident} ({len(requests)} requests)", flush=True)
        try:
            # Files preserve partial logs on failure and cannot block on full pipes.
            with wire.open("rb") as stdin, stdout.open("wb") as out, stderr.open("wb") as err:
                subprocess.run(argv, stdin=stdin, stdout=out, stderr=err,
                               check=True, timeout=args.timeout)
            out_text = stdout.read_text(errors="replace")
            check_resident(out_text, resident)
            startup, tokens = parse_tokens(out_text, labels, args.max_new)
            if any(mode != "nospec" for mode in args.modes) and "Loaded DFlash2 drafter" not in startup:
                raise ValueError("DFlash2 did not load. Pass --dflash DRAFT or select --modes nospec.")
            check_counts(stderr.read_text(errors="replace"), requests)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise ValueError(f"--kv-resident {resident}: {exc} (see {stdout} and {stderr})") from exc
        results[resident] = dict(zip(labels, tokens))

    for label in labels:
        check_equal(results[0][label], results[RESIDENT][label], f"residency parity for {label}")
    for resident, streams in results.items():
        for mode in args.modes:
            for case in cases:
                if case.name.endswith("/repeat"):
                    base = case.name.removesuffix("/repeat") + "/base"
                    check_equal(streams[f"{mode}/{base}"], streams[f"{mode}/{case.name}"],
                                f"--kv-resident {resident} {mode}/{case.name} vs base")
                if mode != "nospec" and "nospec" in args.modes:
                    check_equal(streams[f"nospec/{case.name}"], streams[f"{mode}/{case.name}"],
                                f"--kv-resident {resident} {mode}/{case.name} vs nospec")
    print(f"PASS: exact INT8 KV parity for {len(requests)} requests and exact prefix-cache counts")


def self_check():
    dense, dense_edit, prime, base, repeat, tail_edit, early_edit = make_cases([1024, 32832])
    assert len(dense.ids) == 1024 and dense.ids != dense_edit.ids
    assert len(base.ids) == 32832 and base.ids == repeat.ids
    assert prime.ids == base.ids[:4160] and base.reused == 4096
    assert repeat.reused == tail_edit.reused == 32768
    assert tail_edit.ids[:32768] == base.ids[:32768] and tail_edit.ids != base.ids
    assert early_edit.reused == 0 and early_edit.ids[0] != base.ids[0]
    text = "startup\nREADY\nT 42\nT 43,44\nDONE 3 0.0 0.0 1.0\n"
    on = "--kv-resident ON: 64 slots/layer (16384 tokens/layer, 1.0 MB/layer VRAM), host KV pools 1.0 GiB pinned\n"
    check_resident(on + text, RESIDENT)
    check_resident(text, 0)
    assert parse_tokens(text, ["nospec/base"], 3)[1] == [[42, 43, 44]]
    extended = text.replace("1.0\n", "1.0 reused=0 prefilled=1024 prefill_ms=391.4 decode_ms=112.9\n")
    assert parse_tokens(extended, ["nospec/base"], 3)[1] == [[42, 43, 44]]
    work = [("nospec", repeat)]
    counts = "[prefix-cache] reused=32768 prefilled=64 reason=hit\n"
    check_counts(counts, work)
    for check, values in [
        (parse_tokens, (text.replace("T 43,44\n", ""), ["nospec/base"], 3)),
        (parse_tokens, (text + "ERR prompt_too_long\n", ["nospec/base"], 3)),
        (parse_tokens, (extended.replace("reused=0", "malformed"), ["nospec/base"], 3)),
        (check_counts, (counts.replace("32768", "4096"), work)),
        (check_equal, ([42, 43, 44], [42, 43, 99], "self-check")),
        (check_resident, (text, RESIDENT)),
        (check_resident, (on + text, 0)),
        (check_resident, (on.replace("16384", "8192") + text, RESIDENT)),
        (check_resident, (on + on + text, RESIDENT)),
    ]:
        try:
            check(*values)
        except ValueError:
            continue
        raise AssertionError(f"{check.__name__} accepted invalid input")
    print("PASS: CPU self-check")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-check", action="store_true", help="check fixtures and parsers on CPU")
    parser.add_argument("--prompt-lengths", default="1024,32832", metavar="N[,N...]",
                        help="comma-separated prompt lengths (default: %(default)s)")
    parser.add_argument("--max-new", type=int, default=16,
                        help="tokens per request (default: %(default)s)")
    parser.add_argument("--modes", default=",".join(MODES), metavar="MODE[,MODE...]",
                        help="comma-separated modes (default: %(default)s)")
    parser.add_argument("--timeout", type=int, default=1800,
                        help="seconds per launch (default: %(default)s)")
    parser.add_argument("--log-dir", type=Path, help="new directory for logs and replay input")
    parser.add_argument("engine", nargs="?", help="candidate IQ binary")
    parser.add_argument("engine_args", nargs=argparse.REMAINDER, help="common native argv")
    args = parser.parse_args()
    if args.self_check:
        if args.engine is not None:
            parser.error("--self-check takes no engine")
        self_check()
        return 0
    if not args.engine:
        parser.error("supply the candidate IQ binary or use --self-check")
    try:
        args.prompt_lengths = [int(n) for n in args.prompt_lengths.split(",")]
    except ValueError:
        parser.error("--prompt-lengths expects comma-separated positive integers")
    if min(args.prompt_lengths) < 1 or len(set(args.prompt_lengths)) != len(args.prompt_lengths):
        parser.error("--prompt-lengths expects distinct positive integers")
    if args.max_new < 1 or args.timeout < 1:
        parser.error("--max-new and --timeout must be positive")
    args.modes = args.modes.split(",")
    if set(args.modes) - set(MODES) or len(set(args.modes)) != len(args.modes):
        parser.error("--modes expects a subset of nospec,dflash2,hybrid without duplicates")

    engine = shutil.which(args.engine)
    if not engine:
        parser.error(f"candidate is not executable: {args.engine}")
    try:
        log_dir = args.log_dir
        if log_dir is None:
            log_dir = Path(tempfile.mkdtemp(prefix="check-kv-resident-"))
        else:
            log_dir.mkdir(parents=True, exist_ok=False)
        print(f"Logs: {log_dir.resolve()}", flush=True)
        run(args, engine, log_dir)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
