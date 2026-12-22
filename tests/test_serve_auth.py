import io
import json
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

    def test_ipv6_loopback(self):
        self.check_startup(["--host", "::1"], {}, "::1")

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
    def response(self, address, key, request, model_id="test-model", vision=False, effort="high"):
        ctx = SimpleNamespace(api_key=key, model_id=model_id, max_seq=32768, default_reasoning_effort=effort)
        wire = io.BytesIO()
        handler_cls = serve.make_handler(ctx)
        ctx.vision_enabled = vision
        handler = handler_cls.__new__(handler_cls)
        handler.server = SimpleNamespace(server_port=80)
        handler.client_address = (address, 12345)
        handler.rfile = io.BytesIO(request)
        handler.wfile = wire
        with patch.object(handler, "log_message"):
            handler.handle()
        return wire.getvalue()

    def status(self, address, key, headers=b""):
        request = b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n" + headers + b"\r\n"
        return int(self.response(address, key, request).split()[1])

    def test_loopback_exemption_checks_host_and_port(self):
        def status(headers):
            request = b"GET /v1/models HTTP/1.1\r\nConnection: close\r\nHost: " + headers + b"\r\n\r\n"
            return int(self.response("127.0.0.1", "secret", request).split()[1])
        for host in (b"external.invalid", b"external.invalid\r\nOrigin: http://external.invalid",
                     b"localhost:81", b"localhost\r\nHost: external.invalid"):
            self.assertEqual(status(host), 401)
        self.assertEqual(status(b"[::1]:80"), 200)
        self.assertEqual(status(b"external.invalid\r\nAuthorization: Bearer secret"), 200)

    def test_rejected_post_does_not_parse_body_as_next_request(self):
        body = b'{"name":"qwen4-35b-a3b"}'
        for path, status in (("/missing", 404), ("/api/show", 401), ("/v1/responses", 401)):
            with self.subTest(path=path):
                request = f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(body)}\r\n\r\n"
                wire = self.response("192.0.2.34", "fake-key", request.encode() + body)
                self.assertEqual(int(wire.split()[1]), status)
                self.assertNotIn(b"Bad request syntax", wire)
                self.assertIn(b"Connection: close\r\n", wire)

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

    def request(self, method, path, body=None, key="", address="127.0.0.1",
                vision=False, model_id="test-model", headers=b"", effort="high"):
        raw = b""
        if body is not None:
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        request = (f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
                   f"Content-Length: {len(raw)}\r\n").encode() + headers + b"\r\n" + raw
        wire = self.response(address, key, request, model_id, vision, effort)
        head, _, payload = wire.partition(b"\r\n\r\n")
        return int(head.split()[1]), json.loads(payload), head

    def test_openai_models_runtime_values_and_alias_dedup(self):
        status, body, _ = self.request("GET", "/v1/models")
        self.assertEqual(status, 200)
        ids = [m["id"] for m in body["data"]]
        self.assertEqual(ids, ["test-model", "Qwen4-35B-A3B"])
        for m in body["data"]:
            self.assertEqual(m["context_length"], 32768)
            self.assertEqual(m["max_model_len"], 32768)
            self.assertEqual(m["object"], "model")
        status, body, _ = self.request("GET", "/models")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in body["data"]], ["test-model", "Qwen4-35B-A3B"])
        # when ctx.model_id IS the legacy alias, no duplicate entry
        status, body, _ = self.request("GET", "/v1/models", model_id="Qwen4-35B-A3B")
        self.assertEqual(status, 200)
        self.assertEqual([m["id"] for m in body["data"]], ["Qwen4-35B-A3B"])

    def test_lmstudio_models_loaded_subset(self):
        status, body, _ = self.request("GET", "/api/v1/models")
        self.assertEqual(status, 200)
        models = body["models"]
        self.assertEqual([m["key"] for m in models], ["test-model", "Qwen4-35B-A3B"])
        for m in models:
            self.assertEqual(m["type"], "llm")
            self.assertEqual(m["loaded_instances"][0]["config"]["context_length"], 32768)
            self.assertEqual(m["capabilities"]["vision"], False)
            self.assertEqual(m["capabilities"]["trained_for_tool_use"], True)
        status, body, _ = self.request("GET", "/api/v1/models", vision=True)
        self.assertEqual(status, 200)
        self.assertEqual(body["models"][0]["capabilities"]["vision"], True)

    def test_native_and_lmstudio_reasoning(self):
        levels = ["off", "low", "high", "xhigh"]
        for effort in levels:
            with self.subTest(effort=effort):
                status, body, _ = self.request("GET", "/api/v1/models", effort=effort)
                self.assertEqual(status, 200)
                for model in body["models"]:
                    self.assertEqual(model["qwen4_fast"]["reasoning"], {
                        "allowed_options": levels, "default": effort,
                    })
                    if effort == "xhigh":
                        self.assertNotIn("reasoning", model["capabilities"])
                    else:
                        self.assertEqual(model["capabilities"]["reasoning"], {
                            "allowed_options": ["off", "low", "high"], "default": effort,
                        })

    def test_ollama_tags_and_show(self):
        status, body, _ = self.request("GET", "/api/tags")
        self.assertEqual(status, 200)
        self.assertEqual([m["name"] for m in body["models"]], ["test-model", "Qwen4-35B-A3B"])
        for m in body["models"]:
            self.assertEqual(m["name"], m["model"])
        status, body, _ = self.request("POST", "/api/show", body={"model": "test-model"})
        self.assertEqual(status, 200)
        self.assertEqual(body["parameters"], "num_ctx 32768")
        self.assertEqual(body["capabilities"], ["completion", "tools", "thinking"])
        # legacy `name` + :latest suffix accepted
        status, body, _ = self.request("POST", "/api/show", body={"name": "Qwen4-35B-A3B:latest"})
        self.assertEqual(status, 200)
        self.assertIn("num_ctx 32768", body["parameters"])
        # vision only when enabled
        status, body, _ = self.request("POST", "/api/show", body={"model": "test-model"}, vision=True)
        self.assertEqual(status, 200)
        self.assertIn("vision", body["capabilities"])

    def test_show_bad_requests_and_unknown_model(self):
        for payload, expected in (
            ({"model": "nope"}, 404),
            ({"model": ""}, 400),
            ({"model": 42}, 400),
            ({}, 400),
            (b"not-json", 400),
            (b"x" * (serve.SHOW_MAX_BODY_BYTES + 1), 400),
        ):
            with self.subTest(payload=str(payload)[:40]):
                status, _, _ = self.request("POST", "/api/show", body=payload)
                self.assertEqual(status, expected)

    def test_props_and_version(self):
        for path in ("/props", "/v1/props"):
            status, body, _ = self.request("GET", path)
            self.assertEqual(status, 200)
            self.assertEqual(body["default_generation_settings"]["n_ctx"], 32768)
            self.assertEqual(body["model_alias"], "test-model")
            self.assertEqual(body["modalities"], {"vision": False})
        status, body, _ = self.request("GET", "/props", vision=True)
        self.assertEqual(body["modalities"], {"vision": True})
        status, body, _ = self.request("GET", "/version")
        self.assertEqual(status, 200)
        self.assertIn("qwen4_fast", body["version"])

    def test_discovery_requires_auth_remotely(self):
        for method, path, body in (
            ("GET", "/api/v1/models", None),
            ("GET", "/api/tags", None),
            ("GET", "/props", None),
            ("GET", "/version", None),
            ("POST", "/api/show", {"model": "test-model"}),
        ):
            with self.subTest(path=path):
                status, _, _ = self.request(method, path, body=body, key="fake-key", address="192.0.2.34")
                self.assertEqual(status, 401)
                status, _, _ = self.request(method, path, body=body, key="fake-key", address="192.0.2.34", headers=b"Authorization: Bearer fake-key\r\n")
                self.assertEqual(status, 200)

    def test_discovery_responses_carry_cors(self):
        status, _, head = self.request("GET", "/api/v1/models")
        self.assertEqual(status, 200)
        self.assertIn(b"Access-Control-Allow-Methods", head)
