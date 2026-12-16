"""CPU tests for tools.serve._decode_video_frames (ffmpeg/ffprobe, tiny local sample)."""
import base64
import os
import shutil
import subprocess
import tempfile
import time
import unittest

from unittest.mock import patch

from tools import serve

ffmpeg = shutil.which("ffmpeg")
ffprobe = shutil.which("ffprobe")


def _make_sample(dirpath, seconds=2):
    path = os.path.join(dirpath, "sample.mp4")
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-f", "lavfi",
         "-i", "testsrc=size=64x64:rate=10", "-t", str(seconds),
         "-c:v", "mpeg4", path],
        check=True, timeout=30)
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


@unittest.skipUnless(ffmpeg and ffprobe, "ffmpeg/ffprobe required")
class VideoDecodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))
        tempdir = patch.object(tempfile, "tempdir", self.tmp)
        tempdir.start()
        self.addCleanup(tempdir.stop)
        self.b64 = _make_sample(self.tmp)

    def bins(self):
        return [n for n in os.listdir(self.tmp) if n.endswith(".bin")]

    def test_normal_frame_count_and_return_shape(self):
        # 2s at 2fps -> 4 frames; capped to max_frames when smaller.
        for max_frames, expected in ((512, 4), (2, 2)):
            res = serve._decode_video_frames(self.b64, 512 * 512, max_frames)
            self.assertIsNotNone(res)
            vw, vh, frames, fps = res
            self.assertEqual((vw, vh), (96, 96))
            self.assertEqual(fps, 2.0)
            self.assertEqual(len(frames), expected)
            self.assertTrue(all(len(f) == vw * vh * 3 for f in frames))
        self.assertEqual(self.bins(), [])

    def test_invalid_input_returns_none_and_cleans_up(self):
        bad = base64.b64encode(b"not a video").decode()
        self.assertIsNone(serve._decode_video_frames(bad, 512 * 512, 512))
        self.assertEqual(self.bins(), [])

    @unittest.skipUnless(os.name == "posix", "fake executable uses a shebang")
    def test_ffmpeg_hang_is_bounded_by_timeout_and_cleans_up(self):
        # Fake ffmpeg: emits two frames then sleeps; real ffprobe still probes sample.
        bindir = os.path.join(self.tmp, "bin")
        os.makedirs(bindir)
        fake = os.path.join(bindir, "ffmpeg")
        with open(fake, "w") as f:
            f.write("#!/usr/bin/env python3\n"
                    "import sys, time\n"
                    "sys.stdout.buffer.write(b'\\xAB' * (96 * 96 * 3) * 2)\n"
                    "sys.stdout.buffer.flush()\n"
                    "time.sleep(60)\n")
        os.chmod(fake, 0o755)
        old_path, old_timeout = os.environ["PATH"], serve.VIDEO_DECODE_TIMEOUT
        os.environ["PATH"] = bindir + os.pathsep + old_path
        serve.VIDEO_DECODE_TIMEOUT = 2
        try:
            t0 = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                serve._decode_video_frames(self.b64, 512 * 512, 512)
            self.assertLess(time.monotonic() - t0, 15)
        finally:
            os.environ["PATH"] = old_path
            serve.VIDEO_DECODE_TIMEOUT = old_timeout
        self.assertEqual(self.bins(), [])


if __name__ == "__main__":
    unittest.main()
