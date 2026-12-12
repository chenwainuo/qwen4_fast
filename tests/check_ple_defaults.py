"""GPU regression. Pass the IQ binary and its normal model, PLE and drafter arguments."""
import re
import subprocess
import sys


def check(engine_args):
    # The longer input exercises prefetch at both 4096 and 8192 chunk sizes.
    requests = [
        f"GEN {mode} 16 -1 {','.join(['13', '198'] * pairs)}"
        for pairs in (20, 4200)
        for mode in ("nospec", "dflash2", "hybrid")
    ]
    reference = None
    cases = [
        ([], None),
        (["--ple-io", "ram", "--no-ple-prefetch", "--ple-direct-cache", "0"], None),
        (["--ple-io", "direct"], (262144, "on")),
        (["--ple-prefetch", "--ple-direct-cache", "262144", "--ple-io", "direct"], (262144, "on")),
        (["--no-ple-prefetch", "--ple-io", "direct"], (262144, "off")),
        (["--ple-io", "direct", "--ple-direct-cache", "0"], (0, "on")),
        (["--ple-io", "direct", "--ple-direct-cache", "0", "--no-ple-prefetch"], (0, "off")),
    ]
    for flags, expected in cases:
        output = subprocess.run(engine_args + flags + ["--serve-stdin"], check=True,
                                input="\n".join(requests + ["QUIT", ""]), text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600).stdout
        match = re.search(r"^PLE direct: row cache (\d+) rows .* prefetch (on|off)$", output, re.M)
        actual = (int(match[1]), match[2]) if match else None
        assert actual == expected, (flags, actual, expected)
        if expected is None:
            assert "into zero-copy UVA RAM" in output
        streams = []
        tokens = []
        for line in output.splitlines():
            if line.startswith("T "):
                tokens.extend(map(int, line[2:].split(",")))
            elif line.startswith("DONE "):
                assert len(tokens) == int(line.split()[1]) == 16
                streams.append(tokens)
                tokens = []
        assert len(streams) == len(requests)
        assert streams[0] == streams[1] == streams[2] and streams[3] == streams[4] == streams[5]
        if reference is None:
            reference = streams
        assert streams == reference, flags
        print(f"PASS {flags or ['implicit RAM']}: {actual}, six matching streams", flush=True)
    for flags in (["--ple-prefetch"], ["--ple-io", "ram", "--ple-direct-cache", "1"],
                  ["--ple-direct-cache", "-1"], ["--ple-direct-cache", "262145"]):
        r = subprocess.run(engine_args[:1] + flags, capture_output=True, text=True, timeout=15)
        assert r.returncode == 1 and "ERROR: " in r.stderr, flags
    print("PASS invalid options")


if __name__ == "__main__":
    check(sys.argv[1:])
