import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import serve


class IqModelValidateTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.dir = Path(self._td.name)

    def make_file(self, name):
        p = self.dir / name
        p.write_bytes(b"x")
        return p

    def test_accepts_gguf_and_q4iq(self):
        for name in ("trunk.gguf", "pack.q4iq", "TRUNK.GGUF"):
            p = self.make_file(name)
            self.assertTrue(serve.validate_iq_model(p, "auto").is_file())

    def test_rejects_bad_suffix(self):
        p = self.make_file("model.q4b")
        with self.assertRaises(ValueError) as cm:
            serve.validate_iq_model(p, "auto")
        self.assertIn(".gguf or .q4iq", str(cm.exception))

    def test_rejects_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            serve.validate_iq_model(self.dir / "nope.gguf", "auto")

    def test_rejects_directory(self):
        with self.assertRaises(FileNotFoundError):
            serve.validate_iq_model(self.dir, "auto")

    def test_rejects_nvfp4_and_metal_tracks(self):
        p = self.make_file("trunk.gguf")
        for track in ("nvfp4", "metal"):
            with self.assertRaises(ValueError):
                serve.validate_iq_model(p, track)

    def test_rejects_metal_on_darwin(self):
        p = self.make_file("trunk.gguf")
        with patch.object(serve.sys, "platform", "darwin"):
            with self.assertRaises(ValueError):
                serve.validate_iq_model(p, "auto")


class BuildCmdIqModelTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        root = Path(self._td.name)
        self.repo = root / "repo"
        self.models = root / "models"
        self.iq_bin = serve._exe(self.repo / "qwen4_fast_iq")
        self.iq_bin.parent.mkdir(parents=True)
        self.iq_bin.write_bytes(b"bin")
        (self.repo / serve._exe(Path("qwen4_fast")).name).write_bytes(b"bin")
        self.trunk = root / "trunk.gguf"
        self.trunk.write_bytes(b"gguf")

    def build(self, track="auto", iq_model=None, gpu=("RTX 5090", 32000, 12), **kw):
        with patch.object(serve, "detect_nvidia_gpu", return_value=gpu):
            return serve.build_default_engine_cmd(
                repo_root=self.repo, models_dir=self.models, track=track,
                prec_flag="--fp6", max_seq=kw.get("max_seq"), kv_mode=kw.get("kv_mode"),
                expert_profile=None, iq_model=iq_model, pf_chunk=kw.get("pf_chunk"))

    def test_gguf_override_selects_iq_even_on_blackwell(self):
        # GPU claims Blackwell NVFP4-capable; override must still pick the IQ binary.
        cmd, desc = self.build(iq_model=self.trunk)
        self.assertEqual(cmd[0], str(self.iq_bin))
        idx = cmd.index("--model")
        self.assertEqual(cmd[idx + 1], str(self.trunk))
        self.assertIn("--serve-stdin", cmd)
        self.assertIn("trunk.gguf", desc)

    def test_q4iq_override_accepted(self):
        pack = self.trunk.with_name("pack.q4iq")
        pack.write_bytes(b"q4iq")
        cmd, _ = self.build(iq_model=pack, track="ud_iq4_xs")
        self.assertEqual(cmd[cmd.index("--model") + 1], str(pack))
        self.assertEqual(cmd[0], str(self.iq_bin))

    def test_explicit_iq_tracks_preserved(self):
        for track in ("ud_iq4_xs", "iq3_xxs"):
            cmd, _ = self.build(track=track, iq_model=self.trunk)
            self.assertEqual(cmd[0], str(self.iq_bin))

    def test_explicit_ud_iq4_track_preserved_on_24gb_kv_and_profile(self):
        # Regression (review of 6a9b6ad): --iq-model must not overwrite an
        # explicit --track ud_iq4_xs with iq3_xxs. On a mocked 24 GB GPU the
        # preserved ud track selects int8 KV (iq3_xxs would select bf16 at
        # >=22 GB) and the ud profile rule (auto-profile only <22 GB), so an
        # on-disk profile must NOT be auto-added at 24 GB.
        prof = self.repo / "profiles" / "expert_profile_q4ep.bin"
        prof.parent.mkdir(parents=True)
        prof.write_bytes(b"prof")
        gpu = ("RTX 3090", 24576, 8)
        cmd, _ = self.build(track="ud_iq4_xs", iq_model=self.trunk, gpu=gpu)
        self.assertEqual(cmd[cmd.index("--model") + 1], str(self.trunk))
        self.assertEqual(cmd[cmd.index("--kv") + 1], "int8")
        self.assertNotIn("--expert-profile", cmd)
        # Contrast: explicit iq3_xxs on the same GPU keeps bf16 KV.
        cmd, _ = self.build(track="iq3_xxs", iq_model=self.trunk, gpu=gpu)
        self.assertEqual(cmd[cmd.index("--kv") + 1], "bf16")

    def test_missing_file_rejected(self):
        with self.assertRaises(FileNotFoundError):
            self.build(iq_model=self.trunk.parent / "gone.gguf")

    def test_nvfp4_track_rejected(self):
        with self.assertRaises(ValueError):
            self.build(track="nvfp4", iq_model=self.trunk)

    def test_bad_suffix_rejected(self):
        bad = self.trunk.with_name("model.q4b")
        bad.write_bytes(b"x")
        with self.assertRaises(ValueError):
            self.build(iq_model=bad)

    def test_default_ple_dflash_unchanged(self):
        cmd, _ = self.build(iq_model=self.trunk)
        self.assertEqual(cmd[cmd.index("--ple-gguf") + 1],
                         str(self.models / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"))
        self.assertEqual(cmd[cmd.index("--dflash") + 1],
                         str(self.models / "iq3_xxs" / "dflash2_q4.q4iq"))

    def test_missing_iq_binary_reported(self):
        self.iq_bin.unlink()
        with self.assertRaises(FileNotFoundError) as cm:
            self.build(iq_model=self.trunk)
        self.assertIn("qwen4_fast_iq", str(cm.exception))

    def test_no_override_picks_nvfp4_on_blackwell(self):
        # Guard: without --iq-model, existing auto behaviour is untouched.
        nv = self.models / "nvfp4"
        nv.mkdir(parents=True)
        (nv / "qwen4_gpu.q4b").write_bytes(b"w")
        cmd, desc = self.build()
        self.assertTrue(cmd[0].endswith("qwen4_fast"))
        self.assertIn("nvfp4", desc)

    def test_pf_chunk_tokens_defaults_and_spaces(self):
        spaced = self.trunk.with_name("my trunk.gguf")
        spaced.write_bytes(b"gguf")
        for chunk in (8192, 4096):
            with self.subTest(chunk=chunk):
                cmd, _ = self.build(iq_model=spaced, pf_chunk=chunk)
                self.assertEqual(cmd[cmd.index("--pf-chunk") + 1], str(chunk))
                self.assertEqual(cmd[cmd.index("--model") + 1], str(spaced))
        cmd, _ = self.build(iq_model=spaced)
        self.assertNotIn("--pf-chunk", cmd)

    def test_pf_chunk_rejected_off_cuda_iq_or_bad_size(self):
        nv = self.models / "nvfp4"
        nv.mkdir(parents=True)
        (nv / "qwen4_gpu.q4b").write_bytes(b"w")
        cases = [("nvfp4", dict(track="nvfp4")), ("auto-blackwell", dict(track="auto")),
                 ("metal", dict(track="metal"))]
        for label, kw in cases:
            kw["pf_chunk"] = 8192
            with self.subTest(label):
                with self.assertRaises(ValueError) as cm:
                    self.build(**kw)
                self.assertIn("--pf-chunk", str(cm.exception))
        with self.subTest("bad-size"), self.assertRaises(ValueError) as cm:
            self.build(iq_model=self.trunk, pf_chunk=2048)
        self.assertIn("--pf-chunk", str(cm.exception))

    def test_main_rejects_pf_chunk_with_engine_cmd(self):
        argv = ["serve.py", "--engine-cmd", "./myengine --serve-stdin", "--pf-chunk", "8192"]
        with patch.object(serve.sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit):
                serve.main()
        self.assertIn("--engine-cmd", err.getvalue())


if __name__ == "__main__":
    unittest.main()
