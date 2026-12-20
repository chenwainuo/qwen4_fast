"""Pass a Metal binary for CLI checks. Add --model, --ple-gguf and --dflash for GPU checks."""
import subprocess
import sys


def expect_error(cmd, message, timeout=30):
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if result.returncode != 1 or message not in result.stderr:
        raise AssertionError((cmd, result.returncode, result.stderr[-500:]))


def check_sampling(binary):
    for args in (["--allow-sampling"], ["--temp", "0.7"], ["--temperature=0.7"],
                 ["--temp=0x"], ["--temp"], ["--temp=1e-9999"], ["--top-p", "0.9"],
                 ["--top-k=20"], ["--min-p", "0.1"], ["--seed", "42"],
                 ["--presence-penalty", "1"], ["--frequency-penalty", "1"],
                 ["--repetition-penalty", "1.2"]):
        flag = args[0].split("=")[0]
        expect_error([binary, "--model", "/dev/null", *args],
                     f"{flag} is unsupported on Metal (greedy decoding only")
    # A later unsupported flag lets us check zero temperature without initializing Metal.
    for args in (["--temp", "0"], ["--temperature=0.0"]):
        expect_error([binary, "--model", "/dev/null", *args, "--seed", "42"],
                     "--seed is unsupported on Metal")
    print("PASS greedy-only CLI")


def check_generation(cmd):
    cmd = [*cmd, "--max-seq", "256", "--temp", "0"]
    expect_error([*cmd, "--force-vram-mb", "1", "--mode", "nospec", "--max-new", "1"],
                 "Insufficient memory for cold experts", timeout=900)
    print("PASS insufficient cold-expert budget")

    spaces = (0, 1, 2, 7, 8, 9, 15, 16, 24)
    prompts = ";".join(",".join(str(200 + i) for i in range(256 - n)) for n in spaces)
    for mode in ("both", "hybrid-both"):
        result = subprocess.run([*cmd, "--mode", mode, "--ids-list", prompts, "--max-new", "16",
                                 "--stop-ids", ""], stdout=subprocess.PIPE, text=True, check=True, timeout=900)
        check_output(mode, result.stdout, spaces)
        print(f"PASS {mode}: {len(spaces)} context boundaries")


def check_output(mode, text, spaces):
    def rows(prefix):
        return [list(map(int, line[len(prefix):].split(",")))
                for line in text.splitlines() if line.startswith(prefix)]

    ref, spec = rows("ALL_NOSPEC_IDS:"), rows("ALL_DFLASH2_IDS:")
    # Prefill emits once even for an exactly full prompt.
    if [len(ids) for ids in ref] != [max(1, min(n, 16)) for n in spaces] or ref != spec:
        raise AssertionError(f"{mode}: nospec={ref}, speculative={spec}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    check_sampling(sys.argv[1])
    if len(sys.argv) > 2:
        check_generation(sys.argv[1:])
