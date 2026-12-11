import io
import os
import socket
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import serve


class ReachedBind(Exception):
    pass


class BindValidationTests(unittest.TestCase):
    def check_startup(self, flags, env, bind_host=None):
        with (
            patch.dict(os.environ, env, clear=True),
            patch.object(serve.sys, "argv", [
                "serve.py", "--tokenizer", str(Path(__file__).parent),
                "--engine-cmd", "fake-engine", *flags,
            ]),
            patch.object(serve.ThreadingHTTPServer, "__init__", side_effect=ReachedBind) as bind,
            patch.object(serve, "load_qwen4_tokenizer") as load_tokenizer,
            patch.object(serve, "EngineWorker") as engine,
            patch.object(serve, "detect_nvidia_gpu", return_value=(None, 0, 0)),
        ):
            if bind_host is None:
                with patch.object(serve.sys, "stderr", new_callable=io.StringIO) as stderr:
                    with self.assertRaises(SystemExit) as error:
                        serve.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--api-key", stderr.getvalue())
                self.assertIn("QWEN4_API_KEY", stderr.getvalue())
                bind.assert_not_called()
            else:
                with self.assertRaises(ReachedBind):
                    serve.main()
                bind.assert_called_once_with((bind_host, 8080), serve.BaseHTTPRequestHandler)
            load_tokenizer.assert_not_called()
            engine.assert_not_called()

    def test_default_loopback_and_localhost_without_key(self):
        loopback = "127.0.0.1"
        self.check_startup([], {}, loopback)
        self.check_startup(["--host", "127.0.0.2"], {}, "127.0.0.2")
        with patch.object(socket, "gethostbyname", return_value="127.0.0.2") as resolve:
            self.check_startup(["--host", "localhost"], {}, "127.0.0.2")
            resolve.assert_called_once_with("localhost")
        with patch.object(socket, "gethostbyname", return_value="192.0.2.1"):
            self.check_startup(["--host", "localhost"], {})

    def test_external_and_unproven_bindings_require_key(self):
        for host in ("0.0.0.0", "192.0.2.1", ""):
            with self.subTest(host=host):
                self.check_startup(["--host", host], {})
        self.check_startup(["--host", "192.0.2.1", "--api-key", "  "], {})
        with patch.object(socket, "gethostbyname", side_effect=socket.gaierror):
            self.check_startup(["--host", "unresolved.invalid"], {})

    def test_external_binding_accepts_cli_or_environment_key(self):
        self.check_startup(["--host", "0.0.0.0", "--api-key", "fake-key"], {}, "0.0.0.0")
        self.check_startup(["--host", "192.0.2.1"], {"QWEN4_API_KEY": "fake-key"}, "192.0.2.1")


class RequestAuthTests(unittest.TestCase):
    def status(self, address, key, headers=b""):
        ctx = SimpleNamespace(api_key=key, model_id="test-model")
        wire = io.BytesIO()
        handler_cls = serve.make_handler(ctx)
        handler = handler_cls.__new__(handler_cls)
        handler.client_address = (address, 12345)
        handler.rfile = io.BytesIO(b"GET /v1/models HTTP/1.1\r\nHost: test\r\nConnection: close\r\n" + headers + b"\r\n")
        handler.wfile = wire
        with patch.object(handler, "log_message"):
            handler.handle_one_request()
        return int(wire.getvalue().split()[1])

    def test_remote_rejects_empty_server_key_even_with_credentials(self):
        for key in ("", "  "):
            self.assertEqual(self.status("192.0.2.34", key), 401)
            self.assertEqual(self.status("192.0.2.34", key, b"x-api-key: fake-key\r\n"), 401)

    def test_remote_requires_matching_credentials(self):
        for headers, expected in (
            (b"", 401),
            (b"Authorization: Bearer wrong\r\n", 401),
            (b"x-api-key: wrong\r\n", 401),
            (b"Authorization: Bearer fake-key\r\n", 200),
            (b"x-api-key: fake-key\r\n", 200),
        ):
            with self.subTest(headers=headers):
                self.assertEqual(self.status("192.0.2.34", "fake-key", headers), expected)

    def test_loopback_waives_key_and_preserves_origin_check(self):
        for address in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1", "::ffff:127.0.0.2"):
            with self.subTest(address=address):
                self.assertEqual(self.status(address, ""), 200)
                self.assertEqual(self.status(address, "fake-key"), 200)
                self.assertEqual(self.status(address, "", b"Origin: https://untrusted.invalid\r\n"), 403)
        self.assertEqual(self.status("192.0.2.34", "fake-key", b"Origin: https://untrusted.invalid\r\nx-api-key: fake-key\r\n"), 403)

    def test_non_loopback_and_invalid_addresses_do_not_waive_key(self):
        for address in ("192.0.2.34", "::ffff:192.0.2.34", "", None, "not-an-ip", "127.0.0.999"):
            with self.subTest(address=address):
                self.assertEqual(self.status(address, ""), 401)
                self.assertEqual(self.status(address, "fake-key", b"X-Forwarded-For: 127.0.0.1\r\n"), 401)
                self.assertEqual(self.status(address, "fake-key", b"Origin: https://untrusted.invalid\r\n"), 403)
