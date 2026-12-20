"""GPU regression for IQ. Pass the binary, model, PLE, --dflash and optional sampling flags."""
import subprocess
import sys


MAX_SEQ = 256
MAX_NEW = 16
SPACE = (0, 1, 2, 7, 8, 9, 15, 16, 17, 24)


def prompt(space):
    return ",".join(str(200 + i) for i in range(MAX_SEQ - space))


def check_output(mode, text):
    def rows(prefix):
        return [list(map(int, line[len(prefix):].split(",")))
                for line in text.splitlines() if line.startswith(prefix)]

    # Both IQ comparison modes print the speculative arm under the same label.
    ref, spec = rows("ALL_NOSPEC_IDS:"), rows("ALL_DFLASH2_IDS:")
    if len(ref) != len(SPACE) or len(spec) != len(SPACE):
        raise AssertionError(f"{mode}: missing generation results (check --dflash)\n{text[-1000:]}")
    for space, expected, got in zip(SPACE, ref, spec):
        # Prefill emits once even when the prompt fills the context exactly.
        count = max(1, min(space, MAX_NEW))
        if len(expected) != count or got != expected:
            raise AssertionError(f"{mode}: {space} slots, expected {count} tokens, "
                                 f"nospec={expected}, speculative={got}")


def main(engine_args):
    cmd = [*engine_args, "--max-seq", str(MAX_SEQ), "--max-new", str(MAX_NEW),
           "--stop-ids", "", "--ids-list", ";".join(map(prompt, SPACE))]
    for mode in ("both", "hybrid-both"):
        result = subprocess.run([*cmd, "--mode", mode], stdout=subprocess.PIPE,
                                text=True, check=True, timeout=900)
        check_output(mode, result.stdout)
        print(f"PASS {mode}: {len(SPACE)} context boundaries")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
