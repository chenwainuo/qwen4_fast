"""Weight-free regression tests for direct-CLI prompt validation.

Direct CLI prompts (--ids / --ids-list / --ids-file / --prompts-file and the
IQ --dump-logits path) must be rejected with a clear ERROR before engine
init/prefill when they are empty, too long for --max-seq, or contain a
token id outside [0, VOCAB_SIZE). Validation runs pre-init, so these cases
need no model weights and no GPU. A valid tiny prompt must NOT be rejected
by validation (it proceeds to init, where it fails differently / runs).

Usage:
  python tests/test_cli_prompt_validation.py [path/to/qwen4_fast_iq] ...
"""
import os
import subprocess
import sys
import tempfile

VOCAB_SIZE = 248320  # csrc/model_format_iq.hpp


def run(binary, args, timeout=60):
    return subprocess.run([binary] + args, capture_output=True, text=True,
                          timeout=timeout)


def check_rejected(binary, args, needle, timeout=60):
    r = run(binary, args, timeout=timeout)
    assert r.returncode == 1, (args, r.returncode, r.stdout[-500:], r.stderr[-500:])
    assert needle in r.stderr, (args, needle, r.stderr[-500:])


def check_not_validated_out(binary, args, timeout=60):
    """A valid prompt must pass validation: either it dies later in init
    with a different, non-ERROR: message, or (with real weights) runs.
    Any 'ERROR:' on stderr is a validation rejection, whatever its
    wording -- never enumerate substrings here."""
    r = run(binary, args, timeout=timeout)
    assert "ERROR:" not in r.stderr, r.stderr[-500:]


def check(binary):
    with tempfile.TemporaryDirectory() as td:
        empty_file = os.path.join(td, "empty.txt")
        open(empty_file, "w").close()
        commas_file = os.path.join(td, "commas.txt")
        open(commas_file, "w").write("1,2\n,,\n")
        blank_lines_file = os.path.join(td, "blank_lines.txt")
        open(blank_lines_file, "w").write("\n1,2\n\n4,5\n\n")
        valid_file = os.path.join(td, "valid.txt")
        open(valid_file, "w").write("1,2,3\n4,5\n")
        bad_id_file = os.path.join(td, "bad_id.txt")
        open(bad_id_file, "w").write(f"1,{VOCAB_SIZE}\n")
        malformed_file = os.path.join(td, "malformed.txt")
        open(malformed_file, "w").write("1,2\n3,x\n")
        # Comma-space lists and CRLF files must still be accepted by the
        # strict parser (shared csrc/cli_prompts.hpp trims per item).
        crlf_file = os.path.join(td, "crlf.txt")
        open(crlf_file, "wb").write(b"1, 2\r\n3 , 4\r\n")
        missing_file = os.path.join(td, "missing.txt")

        # --ids: empty, no tokens, out-of-range (both ends), too long
        check_rejected(binary, ["--ids", ""], "ERROR: --ids")
        check_rejected(binary, ["--ids", ",,,"], "ERROR: --ids")
        check_rejected(binary, ["--ids", f"1,{VOCAB_SIZE}"], "outside [0,")
        check_rejected(binary, ["--ids", "-1,2"], "outside [0,")
        check_rejected(binary, ["--ids", "1,2,3", "--max-seq", "2", "--max-new", "1"],
                       "too long")

        # Nonpositive --max-new / --max-seq are invalid everywhere,
        # independent of --dump-logits / --serve-stdin.
        check_rejected(binary, ["--ids", "1,2,3", "--max-new", "0"],
                       "ERROR: --max-new must be positive")
        check_rejected(binary, ["--ids", "1,2,3", "--max-new", "-5"],
                       "ERROR: --max-new must be positive")
        check_rejected(binary, ["--ids", "1,2,3", "--max-seq", "0"],
                       "ERROR: --max-seq must be positive")
        check_rejected(binary, ["--ids", "1,2,3", "--max-seq", "-1"],
                       "ERROR: --max-seq must be positive")
        check_rejected(binary, ["--ids", "1,2,3", "--max-new", "0",
                                "--serve-stdin"],
                       "ERROR: --max-new must be positive")
        check_rejected(binary, ["--ids", "1,2,3", "--max-seq", "0",
                                "--serve-stdin"],
                       "ERROR: --max-seq must be positive")

        # Malformed direct-CLI token lists are rejected cleanly:
        # stoll would throw (abort) on non-numeric / overflow items and
        # silently accept garbage suffixes ("12x" -> 12).
        check_rejected(binary, ["--ids", "1,x,3"], "malformed token id 'x'")
        check_rejected(binary, ["--ids", "12x,3"], "malformed token id '12x'")
        check_rejected(binary, ["--ids", "99999999999999999999"],
                       "malformed token id '99999999999999999999'")
        check_rejected(binary, ["--ids-list", "1,2;3,bad"], "malformed token id 'bad'")
        check_rejected(binary, ["--ids-list", "1,2;3,4x"], "malformed token id '4x'")

        # --ids-list: empty member / bad member / too-long member
        check_rejected(binary, ["--ids-list", "1,2;;3"], "ERROR: --ids-list")
        check_rejected(binary, ["--ids-list", ";1,2"], "ERROR: --ids-list")
        check_rejected(binary, ["--ids-list", ""], "ERROR: --ids-list")
        check_rejected(binary, ["--ids-list", f"1;{VOCAB_SIZE}"], "outside [0,")
        check_rejected(binary, ["--ids-list", "1,2,3;4,5,6,7,8",
                                "--max-seq", "4", "--max-new", "4"], "too long")

        # --ids-file / --prompts-file: missing, empty, empty-line prompt,
        # bad id, dangling member
        check_rejected(binary, ["--ids-file", missing_file], "Cannot open ids-file")
        check_rejected(binary, ["--ids-file", empty_file], "ERROR: --ids-file")
        check_rejected(binary, ["--ids-file", commas_file], "ERROR: --ids-file")
        check_rejected(binary, ["--ids-file", bad_id_file], "outside [0,")
        check_rejected(binary, ["--ids-file", malformed_file], "malformed token id 'x'")
        check_rejected(binary, ["--prompts-file", empty_file], "ERROR: --ids-file")

        # IQ --dump-logits: same prompt validation (prefill only), and
        # --max-new positivity still applies despite no generation.
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids", ""], "ERROR: --ids")
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids-file", empty_file], "ERROR: --ids-file")
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids", "1,2,3", "--max-seq", "2"], "too long")
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids", f"{VOCAB_SIZE}"], "outside [0,")
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids", "1,2,3", "--max-new", "0"],
                       "ERROR: --max-new must be positive")
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids", "1,2,3", "--max-seq", "0"],
                       "ERROR: --max-seq must be positive")
        check_rejected(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                "--ids", "1,x"], "malformed token id 'x'")

        # Valid shapes must pass validation (then fail in init without
        # weights, or run to completion with weights -- either way no
        # ERROR: line).
        check_not_validated_out(binary, ["--ids", "1,2,3"])
        check_not_validated_out(binary, ["--ids", "1, 2, 3"])  # comma-space
        # Space-separated CSV inside an --ids-file line: the leading and
        # trailing trim still accepts " 1 , 2 , 3 " style lines, but an
        # interior space is not a separator (parse_i64_csv_strict would
        # reject "1 2"). The accepted form used here is comma-space with
        # spaces around the commas -- exactly what a hand-edited file has.
        space_csv_file = os.path.join(td, "space_csv.txt")
        open(space_csv_file, "w").write("1 , 2 , 3\n4 , 5\n")
        check_not_validated_out(binary, ["--ids-file", space_csv_file])
        check_not_validated_out(binary, ["--ids-list", "1,2;3,4"])
        check_not_validated_out(binary, ["--ids-list", "1, 2; 3, 4"])  # comma-space
        check_not_validated_out(binary, ["--ids-file", valid_file])
        check_not_validated_out(binary, ["--ids-file", crlf_file])  # CRLF + comma-space
        check_not_validated_out(binary, ["--ids-file", blank_lines_file])
        # Prompt exactly at --max-seq, with --max-new larger than the
        # remaining budget: validation only requires the prompt itself to
        # fit; oversized --max-new truncates later, never rejects here.
        check_not_validated_out(binary, ["--ids", "1,2,3",
                                         "--max-seq", "3", "--max-new", "100"])
        check_not_validated_out(binary, ["--dump-logits", os.path.join(td, "out.bin"),
                                         "--ids", "1,2,3", "--max-seq", "3"])
        print(f"PASS cli prompt validation: {binary}")


def check_harness():
    """CPU-only harness for the shared csrc/cli_prompts.hpp parser; needs
    no binary/GPU/weights. Skips (not fails) if no C++ compiler."""
    import shutil
    cxx = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not cxx:
        print("SKIP cli_prompts harness: no C++ compiler")
        return
    with tempfile.TemporaryDirectory() as td:
        exe = os.path.join(td, "cli_prompts_harness")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        r = subprocess.run([cxx, "-std=c++17", "-I" + os.path.join(root, "csrc"),
                            os.path.join(root, "tests", "test_cli_prompts_harness.cpp"),
                            "-o", exe], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        r = subprocess.run([exe, os.path.join(td, "cli_prompts_harness_ids.txt")],
                           capture_output=True, text=True)
        print(r.stdout)
        assert r.returncode == 0, r.stderr[-2000:]


if __name__ == "__main__":
    check_harness()
    binaries = sys.argv[1:] or ["./qwen4_fast_iq"]
    for b in binaries:
        if os.path.exists(b):
            check(b)
        else:
            print(f"SKIP binary checks: {b} not found (harness only)")
