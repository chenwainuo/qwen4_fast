"""Synthetic GGUF input and atomic Q4IQ output checks, without model weights or a GPU."""
from contextlib import closing
from importlib.util import find_spec, module_from_spec
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, Mock, patch

HAS_NUMPY = find_spec("numpy") is not None
if HAS_NUMPY:
    from tools import pack_gguf_iq as pack
else:
    # Only the lookup table and annotations need NumPy to load the I/O code.
    spec = find_spec("tools.pack_gguf_iq")
    pack = module_from_spec(spec)
    with patch.dict(sys.modules, numpy=Mock(spec=["array", "float32", "ndarray"])):
        spec.loader.exec_module(pack)


def string(value):
    return struct.pack("<Q", len(value)) + value


def tensor(name=b"x", dims=(4,), kind=0, offset=0):
    return string(name) + struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, offset)


def gguf(*tensors, metadata=(), payload=b"", alignment=32):
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(metadata))
    header += b"".join(metadata) + b"".join(tensors)
    return header + bytes(-len(header) % alignment) + payload


class PackValidationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.src = self.root / "input.gguf"
        self.out = self.root / "output.q4iq"

    def test_out_of_order_aligned_tensors_and_exact_eof(self):
        align = string(b"general.alignment") + struct.pack("<II", 4, 64)
        data = bytes(range(100))
        self.src.write_bytes(gguf(tensor(b"y", (32, 2), pack.GGML_Q4_0, 64), tensor(),
                                  metadata=[align], payload=data, alignment=64))
        with closing(pack.GGUFReaderFast(self.src)) as reader:
            self.assertEqual(reader.get_bytes("x"), data[:16])
            with reader.get_view("y") as view:
                self.assertEqual(view, data[64:])

    def test_invalid_gguf_metadata_and_ranges(self):
        key = string(b"general.alignment")
        base = gguf(tensor(), payload=bytes(16))
        cases = {
            "magic": b"junk" + base[4:],
            "version": b"GGUF" + struct.pack("<I", 99) + base[8:],
            "short header": base[:20],
            "truncated tensor header": base[:42],
            "truncated string": gguf(metadata=[struct.pack("<Q", 2**64 - 1)]),
            "skipped array": gguf(metadata=[string(b"tokenizer.x") + struct.pack("<IIQ", 9, 4, 999)]),
            "invalid array type": gguf(metadata=[string(b"a") + struct.pack("<IIQ", 9, 99, 0)]),
            "zero alignment": gguf(metadata=[key + struct.pack("<II", 4, 0)]),
            "non-power-of-two alignment": gguf(metadata=[key + struct.pack("<II", 4, 24)]),
            "wrong alignment type": gguf(metadata=[key + struct.pack("<If", 6, 32)]),
            "zero rank": gguf(tensor(dims=()), payload=bytes(4)),
            "excess rank": gguf(tensor(dims=(1,) * 5), payload=bytes(4)),
            "empty dimension": gguf(tensor(dims=(0,))),
            "unknown type": gguf(tensor(kind=255)),
            "partial row": gguf(tensor(dims=(16, 2), kind=pack.GGML_Q4_0), payload=bytes(18)),
            "duplicate name": gguf(tensor(), tensor(offset=32), payload=bytes(48)),
            "overlap": gguf(tensor(), tensor(b"y"), payload=bytes(32)),
            "misaligned": gguf(tensor(offset=1), payload=bytes(17)),
            "offset past end": gguf(tensor(offset=2**64 - 32), payload=bytes(16)),
            "truncated payload": base[:-8],
        }
        for case, data in cases.items():
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.src.write_bytes(data)
                pack.GGUFReaderFast(self.src).close()

    def test_atomic_success_preserves_layout(self):
        self.out.write_bytes(b"old")
        with pack.Q4IQWriter(self.out) as writer:
            writer.add_raw("x", b"abcd", pack.GGML_F32, [1])
            writer.add_raw("L0.moe.blobs", [bytes(64), bytes(64)], pack.GGML_Q4_0, [2, 64])
            self.assertEqual(self.out.read_bytes(), b"old")
        data = self.out.read_bytes()
        start = 512 * 1024
        self.assertEqual(struct.unpack_from("<QIIQQ", data), (pack.Q4IQ_MAGIC, 1, 2, start, len(data)))
        self.assertEqual(struct.unpack_from("<QQII4q", data, 32 + 128), (start, 4, 0, 1, 1, 0, 0, 0))
        self.assertEqual(struct.unpack_from("<QQ", data, 32 + 184 + 128), (start + 64, 128))
        self.assertEqual(data[start:], b"abcd" + bytes(60 + 128))
        self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_bad_header_does_not_replace_output(self):
        self.out.write_bytes(b"old")
        for name, shape, reserve in [("x" * 128, [1], 256), ("x", [1], 128),
                                     ("x", [2], 256), ("x", [1] * 5, 256)]:
            with self.subTest(name=name, shape=shape, reserve=reserve), \
                    patch.object(pack.Q4IQWriter, "HEADER_RESERVE", reserve):
                writer = pack.Q4IQWriter(self.out)
                writer.add_raw(name, b"abcd", pack.GGML_F32, shape)
                with self.assertRaises(ValueError):
                    writer.finalize()
                self.assertEqual(self.out.read_bytes(), b"old")
                self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_interrupted_write_cleans_temp_and_releases_view(self):
        view = memoryview(b"abcd")
        with self.assertRaises(KeyboardInterrupt), pack.Q4IQWriter(self.out) as writer:
            with patch.object(writer.f_out, "write", side_effect=KeyboardInterrupt):
                writer.add_raw("x", view, pack.GGML_F32, [1])
        with self.assertRaises(ValueError):
            view.tobytes()
        self.assertEqual(list(self.root.iterdir()), [])

    def test_short_header_write_keeps_previous_output(self):
        self.out.write_bytes(b"old")
        writer = pack.Q4IQWriter(self.out)
        writer.add_raw("x", b"abcd", pack.GGML_F32, [1])
        with patch.object(writer.f_out, "write", return_value=0):
            with self.assertRaisesRegex(OSError, "header write"):
                writer.finalize()
        self.assertEqual(self.out.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_replace_failure_cleans_new_file(self):
        with patch.object(pack.os, "replace", side_effect=OSError("replace failed")):
            with self.assertRaisesRegex(OSError, "replace failed"), pack.Q4IQWriter(self.out) as writer:
                writer.add_raw("x", b"abcd", pack.GGML_F32, [1])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_incomplete_target_preserves_previous_output(self):
        self.src.write_bytes(gguf(tensor(b"token_embd.weight", (2,), pack.GGML_BF16), payload=b"abcd"))
        self.out.write_bytes(b"old")
        with self.assertRaisesRegex(KeyError, "output.weight"):
            pack.pack_target_gguf(self.src, self.out)
        self.assertEqual(self.out.read_bytes(), b"old")
        self.assertCountEqual(self.root.iterdir(), [self.src, self.out])

    def test_dflash_failure_and_quantizer_guards(self):
        safetensors = MagicMock()
        reader = safetensors.safe_open.return_value.__enter__.return_value
        reader.get_tensor.side_effect = ValueError("missing tensor")
        with patch.dict(sys.modules, {"torch": Mock(), "safetensors": safetensors}):
            with self.assertRaisesRegex(ValueError, "missing tensor"):
                pack.pack_dflash2_iq(self.root, self.out)
        self.assertEqual(list(self.root.iterdir()), [])
        for quantize in (pack.quantize_q4_0_np, pack.quantize_q8_0_np):
            with self.assertRaisesRegex(ValueError, "multiple of 32"):
                quantize(Mock(shape=(1, 33)))

    def test_cvec_rejects_scalar_and_cleans_up_after_write_failure(self):
        self.src.write_bytes(gguf(tensor(b"direction.1", (1,)), payload=struct.pack("<f", 1)))
        with patch.object(pack, "np", Mock(spec=["zeros", "float32"])):
            with self.assertRaisesRegex(ValueError, "direction.1"):
                pack.pack_cvec_gguf(self.src, self.out)
            self.src.write_bytes(gguf(tensor(), payload=bytes(16)))
            self.out.write_bytes(b"old")
            with patch.object(pack.Q4IQWriter, "add_numpy", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    pack.pack_cvec_gguf(self.src, self.out)
        self.assertEqual(self.out.read_bytes(), b"old")
        self.assertCountEqual(self.root.iterdir(), [self.src, self.out])

    @unittest.skipUnless(HAS_NUMPY, "CVEC normalization requires NumPy")
    def test_cvec_normalized_data(self):
        values = struct.pack("<ff", 3, 4) + bytes(2046 * 4)
        self.src.write_bytes(gguf(tensor(b"direction.1", (2048,)), payload=values))
        pack.pack_cvec_gguf(self.src, self.out)
        data = self.out.read_bytes()
        first = struct.unpack_from("<Q", data, 32 + 128)[0]
        second = struct.unpack_from("<Q", data, 32 + 184 + 128)[0]
        self.assertAlmostEqual(struct.unpack_from("<f", data, first + 2048 * 4)[0], 0.6)
        self.assertEqual(struct.unpack_from("<f", data, second + 4)[0], 5.0)
