import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from tools import serve


def ids_of(t):
    return [ord(c) for c in t]


class FakeTokenizer:
    def convert_tokens_to_ids(self, s):
        return -1

    def encode(self, text, add_special_tokens=False):
        return ids_of(text)

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids if 0 <= i < 0x110000)

    def apply_chat_template(self, messages, **kw):
        return ids_of("".join(f"[{m.get('role')}]{m.get('content')}" for m in messages)) + [serve.TOK_THINK_START]


class FakeWorker:
    sampling_enabled = True
    default_mode = "hybrid"
    calls = []

    def stream_tokens(self, prompt_ids, max_new, stop_ids, mode=None, temperature=0.0, top_p=1.0, top_k=0, seed=None, img_lines=None):
        FakeWorker.calls.append(dict(max_new=max_new, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed))
        yield ("tokens", ids_of("ok") + [serve.STOP_TOKEN_IM_END])
        yield ("done", {"completion_tokens": 3, "prefill_tps": 100.0, "decode_tps": 10.0, "avg_accept": 1.0})


def make_server_ctx():
    worker = FakeWorker()
    return serve.ServerContext(worker=worker, tokenizer=FakeTokenizer(), model_id="fake",
                               default_reasoning_effort="low", default_max_tokens=64,
                               backend_desc="fake", max_seq=100000)


def raw(ctx, request: bytes):
    from unittest.mock import patch
    wire = io.BytesIO()
    handler_cls = serve.make_handler(ctx)
    h = handler_cls.__new__(handler_cls)
    h.server = SimpleNamespace(server_port=80)
    h.client_address = ("127.0.0.1", 12345)
    h.rfile = io.BytesIO(request)
    h.wfile = wire
    with patch.object(h, "log_message"):
        h.handle()
    head, _, payload = wire.getvalue().partition(b"\r\n\r\n")
    try:
        body = json.loads(payload) if payload else {}
    except Exception:
        body = {}
    return int(head.split()[1]), body, head


def post(ctx, path, body=None, raw_body=None):
    data = raw_body if raw_body is not None else json.dumps(body).encode()
    req = f"POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data
    return raw(ctx, req)


APIs = ["/v1/chat/completions", "/v1/messages", "/v1/responses", "/v1/messages/count_tokens"]


def base_body(path):
    if path == "/v1/responses":
        return {"input": "hi", "max_output_tokens": 8}
    if path == "/v1/messages/count_tokens":
        return {"messages": [{"role": "user", "content": "hi"}]}
    return {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.ctx = make_server_ctx()
        FakeWorker.calls = []

    def assert400(self, path, body):
        st, resp, _ = post(self.ctx, path, body)
        self.assertEqual(st, 400, f"{path} {body!r} -> {st} {resp}")

    def test_non_object_body_400_all_apis(self):
        for path in APIs:
            for raw_body in (b"[1,2]", b'"x"', b"42", b"null", b"true"):
                with self.subTest(path=path, raw=raw_body):
                    st, _, _ = post(self.ctx, path, raw_body=raw_body)
                    self.assertEqual(st, 400)

    def test_invalid_message_structure_400(self):
        bad = [{"messages": "hi"}, {"messages": [42]},
               {"messages": [{"role": 7, "content": "hi"}]},
               {"messages": [{"role": "user", "content": 42}]},
               {"messages": [{"role": "user", "content": [{"type": "text", "text": None}]}]},
               {"messages": [{"role": "user", "content": [{"type": "text", "text": 3}]}]},
               {"messages": [{"role": "user", "content": [3]}]}, {"messages": []}]
        for path in ("/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"):
            for b in bad:
                b2 = dict(b)
                if path == "/v1/messages":
                    b2.setdefault("max_tokens", 8)
                with self.subTest(path=path, b=b):
                    if b == {"messages": []} and path == "/v1/messages/count_tokens":
                        st, _, _ = post(self.ctx, path, b2)
                        self.assertEqual(st, 200)
                    else:
                        self.assert400(path, b2)

    def test_responses_invalid_input_400(self):
        for b in ({"input": 42}, {"input": None},
                  {"input": [{"content": [{"type": "input_text", "text": None}]}]},
                  {"input": [{"role": "user", "content": 5}]},
                  {"instructions": 5, "input": "hi"}):
            with self.subTest(b=b):
                self.assert400("/v1/responses", b)

    def test_anthropic_invalid_system_400(self):
        for b in ({"messages": [{"role": "user", "content": "hi"}], "system": 5, "max_tokens": 8},
                  {"messages": [{"role": "user", "content": "hi"}], "system": [{"type": "text", "text": None}], "max_tokens": 8}):
            with self.subTest(b=b):
                self.assert400("/v1/messages", b)
                self.assert400("/v1/messages/count_tokens", {k: v for k, v in b.items() if k != "max_tokens"})

    def test_invalid_tools_model_stream_options_400(self):
        for path in APIs:
            for extra in ({"tools": 5}, {"tools": "x"}, {"model": 5}):
                b = base_body(path); b.update(extra)
                with self.subTest(path=path, extra=extra):
                    self.assert400(path, b)
        st, _, _ = post(self.ctx, "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi"}], "stream_options": 5, "max_tokens": 8})
        self.assertEqual(st, 400)

    def test_invalid_sampling_400_all_apis(self):
        bads = [{"temperature": "hot"}, {"temperature": -1}, {"temperature": True},
                {"temperature": float("inf")}, {"temperature": float("nan")},
                {"top_p": 2}, {"top_p": -0.1}, {"top_p": "x"}, {"top_p": float("nan")}, {"top_p": float("inf")},
                {"top_k": -1}, {"top_k": 1.5}, {"top_k": "x"}, {"top_k": True},
                {"seed": "x"}, {"seed": 1.5}, {"seed": True}, {"seed": float("inf")},
                {"thinking_budget": float("inf")}]
        for path in APIs:
            for extra in bads:
                b = base_body(path); b.update(extra)
                with self.subTest(path=path, extra=extra):
                    self.assert400(path, b)

    def test_zero_length_is_400_not_default(self):
        cases = [("/v1/chat/completions", {"max_completion_tokens": 0}),
                 ("/v1/chat/completions", {"max_tokens": 0}),
                 ("/v1/chat/completions", {"max_completion_tokens": 0, "max_tokens": 8}),
                 ("/v1/chat/completions", {"max_tokens": -3}),
                 ("/v1/chat/completions", {"max_tokens": "x"}),
                 ("/v1/chat/completions", {"max_tokens": 1.5}),
                 ("/v1/chat/completions", {"max_tokens": True}),
                 ("/v1/messages", {"max_tokens": 0}), ("/v1/messages", {"max_tokens": -1}),
                 ("/v1/responses", {"max_output_tokens": 0}),
                 ("/v1/responses", {"max_output_tokens": -2}),
                 ("/v1/responses", {"max_output_tokens": "x"})]
        for path, extra in cases:
            b = base_body(path); b.update(extra)
            with self.subTest(path=path, extra=extra):
                self.assert400(path, b)

    def test_huge_length_capped_not_crash(self):
        b = base_body("/v1/chat/completions"); b["max_tokens"] = 10**30
        st, resp, _ = post(self.ctx, "/v1/chat/completions", b)
        self.assertEqual(st, 200, resp)
        self.assertLessEqual(FakeWorker.calls[-1]["max_new"], self.ctx.max_seq)

    def test_out_of_width_sampling_400(self):
        bads = [{"temperature": 10**400}, {"temperature": -(10**400)},
                {"temperature": 1e39}, {"temperature": 3.5e38},
                {"temperature": (2 - 2**-23) * 2**127 + 2**104},  # next float above f32 max (2**104 = 1 ulp there)
                {"top_k": 2**31}, {"top_k": 10**30}, {"top_k": float(2**31)},
                {"seed": 2**64}, {"seed": -(2**63) - 1}, {"seed": 10**30}, {"seed": float(2**64)}]
        for path in APIs:
            for extra in bads:
                b = base_body(path); b.update(extra)
                with self.subTest(path=path, extra=extra):
                    self.assert400(path, b)

    def test_width_bounds_accepted(self):
        ok = [(2**31 - 1, "top_k"), (0, "top_k"),
              (-1, "seed"), (-(2**63), "seed"), (2**63, "seed"), (2**64 - 1, "seed"), (0, "seed")]
        for val, field in ok:
            b = base_body("/v1/chat/completions"); b[field] = val
            st, resp, _ = post(self.ctx, "/v1/chat/completions", b)
            self.assertEqual(st, 200, f"{field}={val} -> {st} {resp}")
            self.assertEqual(FakeWorker.calls[-1][field], val)
        for val in (3.4028234663852886e38, 1e38, 0, 1):
            b = base_body("/v1/chat/completions"); b["temperature"] = val
            st, resp, _ = post(self.ctx, "/v1/chat/completions", b)
            self.assertEqual(st, 200, f"temperature={val} -> {st} {resp}")

    def test_direct_extract_sampling_rejects_out_of_width(self):
        for extra in ({"temperature": 10**400}, {"temperature": 1e39}, {"top_k": 2**31},
                      {"seed": 2**64}, {"seed": -(2**63) - 1}):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    self.ctx.extract_sampling(extra)

    def test_invalid_tool_entries_400(self):
        bads = [[42], ["x"], [None], [[]], [{"function": 42}],
                [{"type": "function", "function": {"name": 5}}],
                [{"type": "function", "function": {"name": None}}]]
        for path in APIs:
            for tools in bads:
                b = base_body(path); b["tools"] = tools
                with self.subTest(path=path, tools=tools):
                    self.assert400(path, b)
        for tools in ([{"name": 5}], [{"name": {"a": 1}}]):
            for path in ("/v1/messages", "/v1/messages/count_tokens"):
                b = base_body(path); b["tools"] = tools
                with self.subTest(path=path, tools=tools):
                    self.assert400(path, b)

    def test_valid_tool_shapes_preserved(self):
        for path in APIs:
            for tools in ([{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
                          [{"name": "f", "input_schema": {"type": "object", "properties": {}}}]):
                b = base_body(path); b["tools"] = tools
                st, resp, _ = post(self.ctx, path, b)
                self.assertEqual(st, 200, f"{path} tools={tools} -> {st} {resp}")

    def test_valid_compat_preserved(self):
        for path in APIs:
            b = base_body(path)
            b.update({"temperature": 0, "top_p": 0, "top_k": 0})
            if path in ("/v1/chat/completions", "/v1/messages"):
                b["max_tokens"] = 8
            if path == "/v1/responses":
                b["max_output_tokens"] = 8
            with self.subTest(path=path):
                st, resp, _ = post(self.ctx, path, b)
                self.assertEqual(st, 200, f"{path} -> {st} {resp}")
        for body in ({"messages": [{"role": "user", "content": None}], "max_tokens": 8},
                     {"messages": [{"role": "user"}], "max_tokens": 8}):
            st, _, _ = post(self.ctx, "/v1/chat/completions", body)
            self.assertEqual(st, 200)
        st, _, _ = post(self.ctx, "/v1/messages/count_tokens", {"messages": []})
        self.assertEqual(st, 200)
        st, _, _ = post(self.ctx, "/v1/chat/completions",
                        {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8.0, "top_k": 3.0, "seed": 7.0})
        self.assertEqual(st, 200)
        self.assertEqual(FakeWorker.calls[-1]["max_new"], 8)


class EngineStopTests(unittest.TestCase):
    def test_killed_engine_is_reaped(self):
        worker = serve.EngineWorker.__new__(serve.EngineWorker)
        proc = Mock(); proc.poll.return_value = None; proc.stdin = Mock()
        proc.wait.side_effect = [Exception("timeout"), 0]
        worker.proc = proc
        worker.stop()
        proc.kill.assert_called_once()
        self.assertEqual(proc.wait.call_count, 2)
        self.assertIsNone(worker.proc)


if __name__ == "__main__":
    unittest.main()
