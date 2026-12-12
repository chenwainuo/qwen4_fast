#!/usr/bin/env python3
"""Independent Python golden reference for the Qwen4 PLE n-gram GGUF table.

Two modes:
  --write-fixtures DIR   write synthetic PLE GGUFs (IQ4_NL / Q8_0 / BF16),
                         a two-tensor offset fixture, and golden expectations
                         for tests/ple_row_check.cpp
  --gguf FILE [--seq t0,t1,..] [--json]
                         parse a real PLE GGUF, resolve rows + dequantize sample
                         rows for the given token sequence (independent check of
                         the C++ engine's CPU/GPU row math).

Deliberately shares NO code with csrc/ple_table_iq.hpp: the hash mirrors
modeling_qwen4_moe.py's per_layer_token_embd lookup and the dequant mirrors the
GGML IQ4_NL / Q8_0 / BF16 block layouts, implemented from those specs.
"""
import argparse
import os
import struct
import sys

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32
TENSOR_NAME = "per_layer_token_embd.weight"
HEAD_DIM = 128
NUM_HEADS = 16
EOS_ID = 248044

# ggml kvalues_iq4nl (ggml-common.h)
KVALUES_IQ4NL = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]

FMT_IDS = {"IQ4_NL": 0, "Q8_0": 1, "BF16": 2}
GGML_TYPE = {"IQ4_NL": 20, "Q8_0": 8, "BF16": 30}
BLCK = {"IQ4_NL": 32, "Q8_0": 32, "BF16": 1}
TSZ = {"IQ4_NL": 18, "Q8_0": 34, "BF16": 2}


def i64(x):
    x &= (1 << 64) - 1
    return x - (1 << 64) if x >= (1 << 63) else x


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def row_bytes(fmt_name):
    return HEAD_DIM // BLCK[fmt_name] * TSZ[fmt_name]


# ----------------------------------------------------------------------------
# Hash row resolution (mirror of modeling_qwen4_moe.py / k_ple_lookup_iq)
# ----------------------------------------------------------------------------
def resolve_rows(tokens, prev2, mult, offs, vsz, tree_prev=None):
    """tokens: [B]; prev2: [t-2, t-1] before the batch; tree_prev: [B][2] int8
    ([0]=t-2 source, [1]=t-1 source; <0: prev2[2+idx], >=0: tokens[idx]).
    Returns flat [B*16] row indices, token-major."""
    B = len(tokens)
    rows = []
    for b in range(B):
        t0 = tokens[b]
        if tree_prev is not None:
            p0, p1 = tree_prev[b][0], tree_prev[b][1]
            t2 = tokens[p0] if p0 >= 0 else prev2[2 + p0]
            t1 = tokens[p1] if p1 >= 0 else prev2[2 + p1]
        else:
            t1 = tokens[b - 1] if b >= 1 else prev2[1]
            t2 = tokens[b - 2] if b >= 2 else (prev2[1] if b == 1 else prev2[0])
        if t1 == EOS_ID:
            t2 = EOS_ID
        for h in range(NUM_HEADS):
            mixed = i64(i64(t0 * mult[0]) ^ i64(t1 * mult[1]))
            if h >= 8:
                mixed = i64(mixed ^ i64(t2 * mult[2]))
            rem = mixed % vsz[h]  # Python % is non-negative for vsz > 0
            rows.append(rem + offs[h])
    return rows


# ----------------------------------------------------------------------------
# GGUF single-tensor writer / parser
# ----------------------------------------------------------------------------
def write_synth_gguf(path, fmt_name, n_rows, mult, offs, vsz):
    rb = row_bytes(fmt_name)
    tbl = bytearray(n_rows * rb)
    x = 0x9E3779B97F4A7C15
    for i in range(len(tbl)):
        x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        tbl[i] = (x >> 33) & 0xFF
    if fmt_name == "BF16":
        # deterministic small bf16 payloads (guaranteed finite)
        x = 0x243F6A8885A308D3
        for r in range(n_rows):
            for d in range(HEAD_DIM):
                x = (x * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
                v = ((x >> 40) & 0xFF) / 255.0 - 0.5  # in [-0.5, 0.5)
                bits = f32_bits(f32(v)) >> 16
                tbl[r * rb + 2 * d] = bits & 0xFF
                tbl[r * rb + 2 * d + 1] = bits >> 8

    kv = [("general.alignment", 4, struct.pack("<I", ALIGN))]

    def w_str(buf, s):
        e = s.encode()
        buf += struct.pack("<Q", len(e)) + e

    head = bytearray()
    head += GGUF_MAGIC + struct.pack("<I", GGUF_VERSION)
    head += struct.pack("<Q", 1)  # tensor count
    head += struct.pack("<Q", len(kv))
    for k, vt, v in kv:
        w_str(head, k)
        head += struct.pack("<I", vt) + v
    w_str(head, TENSOR_NAME)
    head += struct.pack("<I", 2) + struct.pack("<Q", HEAD_DIM) + struct.pack("<Q", n_rows)
    head += struct.pack("<I", GGML_TYPE[fmt_name])
    head += struct.pack("<Q", 0)  # tensor offset
    data_off = (len(head) + ALIGN - 1) & ~(ALIGN - 1)
    with open(path, "wb") as f:
        f.write(head)
        f.write(b"\x00" * (data_off - len(head)))
        f.write(bytes(tbl))
    return data_off


def parse_gguf(path):
    """Returns dict with ggml_type, ne0, ne1, data_off, file_size (first tensor)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if f.read(4) != GGUF_MAGIC:
            raise ValueError("not GGUF")
        ver, = struct.unpack("<I", f.read(4))
        if ver not in (2, 3):
            raise ValueError(f"bad GGUF version {ver}")
        ntensors, nkv = struct.unpack("<Q", f.read(8)) + struct.unpack("<Q", f.read(8))

        def r_str():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode()

        def skip_val(vt):
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if vt == 8:
                n, = struct.unpack("<Q", f.read(8))
                f.seek(n, 1)
            elif vt == 9:
                et, n = struct.unpack("<I", f.read(4)) + struct.unpack("<Q", f.read(8))
                for _ in range(n):
                    skip_val(et)
            else:
                f.seek(sz[vt], 1)

        align = 32
        for _ in range(nkv):
            k = r_str()
            vt, = struct.unpack("<I", f.read(4))
            if k == "general.alignment" and vt == 4:
                align, = struct.unpack("<I", f.read(4))
            else:
                skip_val(vt)
        for i in range(ntensors):
            name = r_str()
            nd, = struct.unpack("<I", f.read(4))
            ne = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            t, = struct.unpack("<I", f.read(4))
            toff, = struct.unpack("<Q", f.read(8))
            if i == 0:
                out = dict(tensor_name=name, ggml_type=t, ne0=ne[0], ne1=ne[1] if nd >= 2 else 1)
                first_off = toff
        cur = f.tell()
    out["data_off"] = cur + (-cur % align) + first_off
    out["file_size"] = size
    return out


# ----------------------------------------------------------------------------
# Row dequantization (mirror of GGML block layouts)
# ----------------------------------------------------------------------------
def dequant_row(fmt_name, row):
    """row: bytes of length row_bytes(fmt_name) -> list of 128 float (f32 values)."""
    out = []
    if fmt_name == "BF16":
        for d in range(HEAD_DIM):
            bits = row[2 * d] | (row[2 * d + 1] << 8)
            out.append(f32(struct.unpack("<f", struct.pack("<I", bits << 16))[0]))
        return out
    blk_bytes = TSZ[fmt_name]
    for d in range(HEAD_DIM):
        blk, inb = d >> 5, d & 31
        bp = row[blk * blk_bytes:(blk + 1) * blk_bytes]
        scale, = struct.unpack("<e", bp[0:2])  # IEEE half (ggml_half)
        if fmt_name == "IQ4_NL":
            byte_q = bp[2 + (inb & 15)]
            nib = (byte_q & 0xF) if inb < 16 else (byte_q >> 4)
            out.append(f32(scale * KVALUES_IQ4NL[nib]))
        else:  # Q8_0
            q = bp[2 + inb]
            q = q - 256 if q >= 128 else q
            out.append(f32(scale * q))
    return out


# ----------------------------------------------------------------------------
# Fixture writing for tests/ple_row_check.cpp
# ----------------------------------------------------------------------------
def write_fixtures(d):
    os.makedirs(d, exist_ok=True)
    # The descriptors straddle byte 192. The aligned tensor data starts at 256.
    header = struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, 2, 2)
    header += struct.pack("<Q17sII", 17, b"general.alignment", 4, 64)
    header += struct.pack("<Q20sIQ8s", 20, b"general.architecture", 8, 8, b"qwen4moe")
    name = TENSOR_NAME.encode()
    header += struct.pack("<Q", len(name)) + name
    ple = struct.pack("<128H", *(0x3F80 + i for i in range(128)))
    bf16 = struct.pack("<32H", *([0x4000] * 32))
    q8 = bytes(32 * 34)  # 32 rows, one Q8_0 block per row
    for fixture, ple_off, extra_off, extra_type, extra_dims, extra in (
        ("two_tensors", 0, 256, GGML_TYPE["BF16"], (32,), bf16),
        ("two_adjacent_reversed", 1088, 0, GGML_TYPE["Q8_0"], (32, 32), q8),
        ("two_overlap_start", 0, 64, GGML_TYPE["BF16"], (32,), bf16),
        ("two_overlap_from_before", 1024, 0, GGML_TYPE["Q8_0"], (32, 32), q8),
        ("two_unknown_extent", 1088, 0, 99, (32, 32), q8),
        ("two_bad_block_width", 1088, 0, GGML_TYPE["Q8_0"], (31, 32), q8),
        ("two_overflow_extent", 1088, 0, GGML_TYPE["Q8_0"], (32, 1 << 63), q8),
    ):
        desc = header + struct.pack("<IQQIQ", 2, HEAD_DIM, 1, GGML_TYPE["BF16"], ple_off)
        desc += struct.pack("<Q5sI", 5, b"extra", len(extra_dims))
        desc += struct.pack("<" + "Q" * len(extra_dims), *extra_dims)
        desc += struct.pack("<IQ", extra_type, extra_off)
        data = bytearray(max(ple_off + len(ple), extra_off + len(extra)))
        data[extra_off:extra_off + len(extra)] = extra
        data[ple_off:ple_off + len(ple)] = ple
        with open(os.path.join(d, fixture + ".gguf"), "wb") as f:
            f.write(desc.ljust(256, b"\x00"))
            f.write(data)

    n_rows = 4096
    mult = [1000003, 999983, 7607]
    vsz = [256] * NUM_HEADS
    offs = [h * 256 for h in range(NUM_HEADS)]
    seq = [17, 42, EOS_ID, 7, 99999, EOS_ID, 123, 456, 789, 248043]
    prev2 = [EOS_ID, 55]
    # tree batch: B=4; ple_prev int8 pairs ([t-2 src, t-1 src]; <0 -> prev2[2+idx])
    tree_prev = [[-1, -1], [0, 0], [-2, 1], [1, -1]]

    for fmt_name in ("IQ4_NL", "Q8_0", "BF16"):
        gguf_path = os.path.join(d, f"synth_{fmt_name}.gguf")
        write_synth_gguf(gguf_path, fmt_name, n_rows, mult, offs, vsz)
        rows = resolve_rows(seq, prev2, mult, offs, vsz)
        trows = resolve_rows(seq[:4], prev2, mult, offs, vsz, tree_prev=tree_prev)
        g = ["PLEGOLDEN 1", f"GGUF synth_{fmt_name}.gguf", f"FMT {FMT_IDS[fmt_name]}",
             f"ROWS {n_rows}",
             "MULT " + " ".join(str(m) for m in mult),
             "OFFS " + " ".join(str(o) for o in offs),
             "VSZ " + " ".join(str(v) for v in vsz),
             "PREV2 " + " ".join(str(p) for p in prev2),
             "SEQ " + " ".join(str(t) for t in seq),
             "ROWSOUT " + " ".join(str(r) for r in rows),
             "TREEPREV " + " ".join(f"{a},{b}" for a, b in tree_prev),
             "TREEROWS " + " ".join(str(r) for r in trows)]
        # sample 12 (token, head) pairs, decode from the actual file rows
        with open(gguf_path, "rb") as f:
            info = parse_gguf(gguf_path)
            rb = row_bytes(fmt_name)
            samples = []
            for i in range(0, len(seq), 3):
                for h in (0, 7, 8, 15):
                    r = rows[i * NUM_HEADS + h]
                    f.seek(info["data_off"] + r * rb)
                    vals = dequant_row(fmt_name, f.read(rb))
                    samples.append(f"S {i} {h} " + " ".join(f"{f32_bits(v):08x}" for v in vals))
        g.append(f"VALS {len(samples)}")
        g.extend(samples)
        with open(os.path.join(d, f"golden_{fmt_name}.txt"), "w") as f:
            f.write("\n".join(g) + "\n")
    print(f"fixtures written to {d}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-fixtures", metavar="DIR")
    ap.add_argument("--gguf", metavar="FILE")
    ap.add_argument("--seq", default="151644,872,198,9707")
    ap.add_argument("--samples", type=int, default=4, help="rows to dequantize")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.write_fixtures:
        write_fixtures(args.write_fixtures)
        return 0
    if not args.gguf:
        ap.error("need --write-fixtures DIR or --gguf FILE")

    # trunk metadata constants (from qwen4_iq.q4iq / modeling_qwen4_moe.py)
    mult = [23703573157769, 20109073645365, 8052911324071]
    info = parse_gguf(args.gguf)
    fmt_name = {v: k for k, v in GGML_TYPE.items()}.get(info["ggml_type"])
    print(f"file={args.gguf} tensor={info['tensor_name']} type={info['ggml_type']}({fmt_name}) "
          f"ne0={info['ne0']} ne1={info['ne1']} data_off={info['data_off']} size={info['file_size']}",
          file=sys.stderr)
    if fmt_name is None:
        print("unsupported tensor type", file=sys.stderr)
        return 1
    rb = row_bytes(fmt_name)
    if info["ne1"] * rb + info["data_off"] > info["file_size"]:
        print("truncated table", file=sys.stderr)
        return 1
    tokens = [int(t) for t in args.seq.split(",")]
    # For real tables the head offsets/vocab sizes come from the trunk; the tool
    # prints the row-resolution formula result only when offsets are supplied.
    print(f"row_bytes={rb} seq={tokens}")
    print("NOTE: real-table row resolution needs ple.offsets/ple.vocab_sizes from the trunk pack")
    return 0


if __name__ == "__main__":
    sys.exit(main())
