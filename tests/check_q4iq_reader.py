"""Run the IQ reader against small synthetic packs. Requires a CUDA device, no weights."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check(binary):
    header = struct.Struct('<QIIQQ')
    entry = struct.Struct('<128sQQII4q')
    start = 512
    magic = 0x31514934514E434E

    def pack(*entries, version=1, count=None):
        h = header.pack(magic, version, len(entries) if count is None else count, start, start + 4)
        return (h + b''.join(entries)).ljust(start, b'\0') + b'\0' * 4

    def tensor(name=b'fixture', offset=start, size=4, rank=1):
        return entry.pack(name, offset, size, 0, rank, 1, 0, 0, 0)

    row = tensor()
    cases = [
        (pack(row, version=2), 'Invalid .q4iq header'),
        (pack(row)[:-1], 'Invalid .q4iq table size'),
        (pack(row, count=3), 'Invalid .q4iq table size'),
        (pack(), 'Invalid .q4iq table size'),
        (pack(row, row), 'Invalid .q4iq tensor 1'),
        (pack(tensor(name=b'')), 'Invalid .q4iq tensor 0'),
        (pack(tensor(name=b'x' * 128)), 'Invalid .q4iq tensor 0'),
        (pack(tensor(rank=5)), 'Invalid .q4iq tensor 0'),
        (pack(tensor(offset=start - 1)), 'Invalid .q4iq tensor 0'),
        (pack(tensor(size=5)), 'Invalid .q4iq tensor 0'),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'fixture.q4iq'
        for data, expected in cases:
            path.write_bytes(data)
            run = subprocess.run([binary, '--model', str(path), '--ids', '1'],
                                 text=True, capture_output=True, timeout=30)
            if run.returncode != 1 or expected not in run.stderr:
                raise AssertionError((expected, run.returncode, run.stderr[-600:]))
    print(f'PASS: {len(cases)} invalid Q4IQ files rejected by the expected checks')


if __name__ == '__main__':
    check(sys.argv[1])
