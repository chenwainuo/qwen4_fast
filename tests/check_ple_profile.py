#!/usr/bin/env python3
"""Compare row IDs used by the shared PLE lookup graphs in two --profile-step logs."""
import argparse
import re
from pathlib import Path


def read_profile(path):
    records = re.findall(r"^\s*\[PROFILE PLE\] T=(\d+) first=([0-9a-f]{16}) timed=([0-9a-f]{16}) after=([0-9a-f]{16})$",
                         path.read_text(), re.MULTILINE)
    hashes = {int(width): (first, timed, after) for width, first, timed, after in records}
    if len(hashes) != len(records) or not {1, 8}.issubset(hashes):
        raise ValueError(f"missing or duplicate PLE profiler measurements in {path}")
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ram", type=Path)
    parser.add_argument("direct", type=Path)
    args = parser.parse_args()
    ram, direct = read_profile(args.ram), read_profile(args.direct)
    if ram.keys() != direct.keys():
        raise SystemExit("RAM and direct profiled different graph widths")
    matched = True
    for width, ram_hashes in ram.items():
        direct_hashes = direct[width]
        same = len(set(ram_hashes + direct_hashes)) == 1
        matched &= same
        print(f"{'PASS' if same else 'FAIL'} T={width} "
              f"RAM {'/'.join(ram_hashes)} direct {'/'.join(direct_hashes)}")
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
