import io
import json
import unittest
from unittest.mock import Mock, patch

from tools import serve


class MediaTests(unittest.TestCase):
    def test_resize_thin_and_ordinary_images(self):
        for cap in (serve.VISION_ENGINE_MAX_PIXELS, serve.VISION_VIDEO_MAX_PIXELS):
            for dimensions in ((1, 100000), (100000, 1)):
                with self.subTest(cap=cap, dimensions=dimensions):
                    w, h = serve._smart_resize(*dimensions, cap)
                    self.assertGreaterEqual(min(w, h), serve.VISION_ALIGN)
                    self.assertEqual(w % serve.VISION_ALIGN, 0)
                    self.assertEqual(h % serve.VISION_ALIGN, 0)
                    self.assertLessEqual(w * h, cap)
        self.assertEqual(serve._smart_resize(640, 480), (640, 480))
        self.assertEqual(serve._smart_resize(64, 64), (96, 96))

    def test_invalid_image_and_decompression_bomb(self):
        try:
            from PIL import Image
        except ImportError:
            self.skipTest('Pillow required')
        for error in (OSError('invalid image'), Image.DecompressionBombError('too large')):
            with self.subTest(error=error):
                with patch.object(Image, 'open', side_effect=error):
                    _, _, message = serve._expand_media_pads([42], [('img', 'eA==')], 42, None)
                self.assertEqual(message, 'Invalid image data')

    def test_interleaved_media_order(self):
        tokenizer = Mock()
        tokenizer.encode.return_value = [7]
        with patch.object(serve, '_decode_image_to_768_rgb', side_effect=[(32, 32, 'first'), (32, 32, 'last')]), \
             patch.object(serve, '_decode_video_frames', return_value=(32, 32, [b'frame'], 2.0)):
            ids, lines, error = serve._expand_media_pads([42, 1, 42, 2, 42],
                                                         [('img', 'a'), ('vid', 'b'), ('img', 'c')], 42, tokenizer)
        self.assertIsNone(error)
        self.assertEqual(ids, [42, 1, 7, 42, 2, 42])
        self.assertEqual([line.split()[0] for line in lines], ['IMG', 'IMG2', 'IMG'])
        self.assertTrue(lines[0].rstrip().endswith('first'))
        self.assertTrue(lines[2].rstrip().endswith('last'))

    def test_invalid_media_returns_400_on_all_endpoints(self):
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest('Pillow required')
        for kind in ('image', 'video'):
            url = 'data:application/octet-stream;base64,a'
            part = ({'type': 'image_url', 'image_url': {'url': url}} if kind == 'image'
                    else {'type': 'video_url', 'video_url': {'url': url}})
            for path in ('/v1/chat/completions', '/v1/messages', '/v1/responses'):
                with self.subTest(kind=kind, path=path):
                    body = ({'input': [{'role': 'user', 'content': [part]}]} if path.endswith('responses')
                            else {'messages': [{'role': 'user', 'content': [part]}], 'max_tokens': 16})
                    raw = json.dumps(body).encode()
                    ctx = Mock(model_id='model', max_seq=4096, default_max_tokens=16)
                    ctx.encode_chat.return_value = ([42], False)
                    ctx.image_pad_id.return_value = 42
                    handler_cls = serve.make_handler(ctx)
                    handler = handler_cls.__new__(handler_cls)
                    handler.path = path
                    handler.rfile = io.BytesIO(raw)
                    handler._framing_reject = Mock(return_value=False)
                    handler._check_auth = Mock(return_value=True)
                    handler._content_length = Mock(return_value=len(raw))
                    handler._send_json = Mock()
                    handler.do_POST()
                    self.assertEqual(handler._send_json.call_args.args[0], 400)
                    self.assertEqual(handler._send_json.call_args.args[1]['error']['type'], 'invalid_request_error')
                    ctx.stream_reply.assert_not_called()


if __name__ == '__main__':
    unittest.main()
