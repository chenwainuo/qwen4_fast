"""Weight-free regression tests for --df-vocab validation (IQ + Metal shape).

--df-vocab must be rejected (exit 1, clear ERROR) when <= 0 or > VOCAB_SIZE,
and values inside the special-token interval (248032, 248096) must be
normalized up to 248096 (the df lm-head kernels otherwise scan those rows
twice: once in [0, df_vocab) and once in the appended special tail).
Normal values pass through unchanged. Validation runs before engine init,
so no weights / GPU are needed. A valid value proceeds to init and fails
there without weights -- it must never print the df-vocab ERROR.

Usage:
  python tests/test_df_vocab_validation.py [path/to/qwen4_fast_iq] ...
"""
import subprocess
import sys

VOCAB_SIZE = 248320
SPECIAL_LO = 248032
SPECIAL_HI = 248096


def run(binary, args, timeout=60):
    return subprocess.run([binary] + args, capture_output=True, text=True,
                          timeout=timeout)


def check_rejected(binary, value):
    r = run(binary, ["--df-vocab", str(value)])
    assert r.returncode == 1, (value, r.returncode, r.stdout[-300:], r.stderr[-300:])
    assert "--df-vocab" in r.stderr and "ERROR" in r.stderr, (value, r.stderr[-500:])


def check_normalized(binary, value):
    r = run(binary, ["--df-vocab", str(value)])
    assert "normalized to 248096" in r.stderr, (value, r.returncode, r.stderr[-500:])


def check_unchanged(binary, value):
    r = run(binary, ["--df-vocab", str(value)])
    # validation passed: init fails differently (no weights here) or runs
    assert "ERROR: --df-vocab" not in r.stderr, (value, r.stderr[-500:])
    assert "normalized" not in r.stderr, (value, r.stderr[-500:])


def check(binary):
    for v in (0, -1, -248032, VOCAB_SIZE + 1, 10 * VOCAB_SIZE):
        check_rejected(binary, v)
    for v in (SPECIAL_LO + 1, 248050, SPECIAL_HI - 1):
        check_normalized(binary, v)
    for v in (1, 16, 98304, SPECIAL_LO, SPECIAL_HI, VOCAB_SIZE - 1, VOCAB_SIZE):
        check_unchanged(binary, v)
    print(f"PASS df-vocab validation: {binary}")


if __name__ == "__main__":
    binaries = sys.argv[1:] or ["./qwen4_fast_iq"]
    for b in binaries:
        check(b)
