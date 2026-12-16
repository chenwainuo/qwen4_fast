"""GPU regression for the opt-in hybrid prefix cache.

Usage: python3 tests/check_prefix_cache.py <candidate-binary> [engine args...]
Engine args (model/PLE/drafter/profile/kv) are reused verbatim; only the
prefix-cache and pf-chunk flags under test are appended. Prompts are
synthesized in-process (no tokenizer): a 9000-token base (checkpoint at
8192 with --pf-chunk 8192), its 64-token append, an 8192-shared branch,
and a copy mutated at token 100. Greedy hybrid, 16 new tokens each
(fewer only on a stop token).

Covers, in one server process per configuration (same binary, same input):
  cache OFF        : parity reference, no [prefix-cache] counts.
  cache ON         : token-identical streams and exact counts
                     (reused, prefilled) = (0,9000), (8192,808),
                     (8192,872), (8192,808), (0,9000) for base, repeat,
                     append, branch, mutation-miss.
  exact multiple   : with --pf-chunk 4096 and 2 slots, an N that is an exact
                     multiple of the chunk also saves an end checkpoint at N.
"""
import re
import subprocess
import sys

CHUNK = 8192
BASE_N = 9000
MAX_NEW = 16
STOPS = "248046,248044"
STOP_SET = {248046, 248044}


def make_prompt(n, tail_seed=0):
    # Deterministic varied ids in a plausible range (no special tokens).
    ids = []
    x = 12345 + tail_seed * 99991
    for _ in range(n):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        ids.append(200 + (x % 60000))
    return ids


def run_gen(engine_args, flags, requests):
    # Feed every GEN plus QUIT at once and capture both streams: reading
    # stdout interactively deadlocks when stderr fills its pipe, and loops
    # forever on EOF if the server dies mid-request.
    lines = [f"GEN hybrid {MAX_NEW} {STOPS} {','.join(map(str, ids))}"
             for ids in requests] + ["QUIT"]
    r = subprocess.run(engine_args + flags + ["--serve-stdin"],
                       input="\n".join(lines) + "\n", capture_output=True,
                       text=True, timeout=300, check=True)
    out = r.stdout.splitlines()
    assert out.count("READY") == 1, out[:5]
    streams, toks = [], []
    for line in out[out.index("READY") + 1:]:
        if line.startswith("T "):
            toks.extend(map(int, line[2:].split(",")))
        elif line.startswith("DONE "):
            n = int(line.split()[1])
            assert len(toks) == n and 1 <= n <= MAX_NEW, (line, toks)
            # A short stream is only normal EOS: it ends on a stop token.
            assert n == MAX_NEW or toks[-1] in STOP_SET, (line, toks)
            streams.append(toks)
            toks = []
        else:
            raise AssertionError(f"unexpected server stdout line: {line!r}")
    assert toks == [], toks
    assert len(streams) == len(requests), (len(streams), len(requests))
    return streams, r.stderr


def counts(err):
    return [(int(a), int(b)) for a, b in
            re.findall(r"\[prefix-cache\] reused=(\d+) prefilled=(\d+)", err)]


def check(engine_args):
    base = make_prompt(BASE_N)
    appended = base + make_prompt(64, tail_seed=7)
    branch = base[:CHUNK] + make_prompt(BASE_N - CHUNK, tail_seed=13)
    mutated = base.copy()
    mutated[100] += 1  # early divergence: no checkpoint can match
    pf = ["--pf-chunk", str(CHUNK)]

    off, err_off = run_gen(engine_args, pf + ["--no-prefix-cache"],
                           [base, appended, branch, mutated])
    assert counts(err_off) == [], counts(err_off)
    print("PASS cache-off parity reference (4 streams)", flush=True)

    on, err_on = run_gen(engine_args, pf + ["--prefix-cache-slots", "4"],
                         [base, base, appended, branch, mutated])
    expected_counts = [(0, BASE_N), (CHUNK, BASE_N - CHUNK),
                       (CHUNK, len(appended) - CHUNK), (CHUNK, BASE_N - CHUNK),
                       (0, BASE_N)]
    assert counts(err_on) == expected_counts, counts(err_on)
    assert on == [off[0], off[0], off[1], off[2], off[3]], on
    print(f"PASS cache-on parity + exact counts {expected_counts}", flush=True)


def check_exact_multiples(engine_args):
    chunk = 4096
    base = make_prompt(2 * chunk)
    extended = base + make_prompt(140, tail_seed=7)
    edited = base.copy()
    edited[chunk + 100] += 1
    single = make_prompt(chunk, tail_seed=23)
    single_extended = single + make_prompt(140, tail_seed=7)
    requests = [base, base, extended, edited, single, single, single_extended]
    pf = ["--pf-chunk", str(chunk)]

    off, err_off = run_gen(engine_args, pf + ["--no-prefix-cache"], requests)
    assert counts(err_off) == [], counts(err_off)
    on, err_on = run_gen(engine_args, pf + ["--prefix-cache-slots", "2"], requests)
    expected = [(0, 2 * chunk), (chunk, chunk), (2 * chunk, 140),
                (chunk, chunk), (0, chunk), (0, chunk), (chunk, 140)]
    assert counts(err_on) == expected, counts(err_on)
    assert on == off, (on, off)
    print(f"PASS exact-multiple parity + counts {expected}", flush=True)


if __name__ == "__main__":
    check(sys.argv[1:])
    check_exact_multiples(sys.argv[1:])
