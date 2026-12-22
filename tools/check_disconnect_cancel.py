#!/usr/bin/env python3
"""Acceptance check for the client-disconnect fix.

Reproduces the failure that used to freeze the whole queue: one streaming client that stops
reading (asleep laptop, frozen tab, buffering proxy) while keeping its TCP connection open.

    python3 tools/check_disconnect_cancel.py                 # default http://127.0.0.1:8080
    python3 tools/check_disconnect_cancel.py --timeout 30 --probes 3 --api-key $KEY

Steps
  1. open a streaming /v1/chat/completions request, read at least 4 KiB of SSE body
     (by default) and confirm generation has started, then stop reading
     (the socket stays open, exactly like a suspended client);
  2. fire --probes normal short requests and time them;
  3. print the verdict and close the stalled socket.

Exit code 0 = queue stayed usable, 2 = invalid setup, 3 = one or more probes failed.
"""
from __future__ import annotations

import argparse
import http.client
import json
import math
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request


def build_body(model: str, prompt: str, max_tokens: int, stream: bool) -> bytes:
    return json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": stream,
    }).encode("utf-8")


def chat_choice(data: bytes) -> dict:
    obj = json.loads(data)
    if not isinstance(obj, dict) or "error" in obj:
        raise ValueError("invalid or errored chat response")
    choices = obj.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ValueError("missing chat choice")
    return choices[0]


def streaming_delta(event: bytes) -> bool:
    lines = event.splitlines()
    if any(line.startswith(b"event:") and line[6:].strip() == b"error" for line in lines):
        raise ValueError("SSE error event")
    data = b"\n".join(line[5:].lstrip() for line in lines if line.startswith(b"data:"))
    if not data:  # comment or keepalive
        return False
    if data == b"[DONE]":
        raise ValueError("stream ended before the reader stalled")
    choice = chat_choice(data)
    if choice.get("finish_reason") is not None:
        raise ValueError("generation finished before the reader stalled")
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        raise ValueError("missing chat stream delta")
    return any(isinstance(delta.get(k), str) and delta[k] for k in ("content", "reasoning_content"))


def read_stream_start(response: http.client.HTTPResponse, read_bytes: int) -> int:
    response.begin()
    if response.status != 200:
        raise ValueError(f"stalled request returned HTTP {response.status}, expected 200")
    if response.headers.get_content_type() != "text/event-stream":
        raise ValueError("stalled request did not return text/event-stream")
    got, pending, generated = 0, b"", False
    while got < read_bytes or not generated:
        chunk = response.read1(4096)
        got += len(chunk)
        if not chunk or response.length == 0:
            raise ValueError(f"stream ended after {got} body bytes, need an active stream and >= {read_bytes} bytes")
        # Inspect every complete event in this read, including errors or a coalesced [DONE].
        *events, pending = re.split(rb"\r?\n\r?\n", pending + chunk)
        for event in events:
            generated |= streaming_delta(event)
        if len(pending) > 65536:
            raise ValueError("oversized or unterminated SSE event")
    return got


def open_stalled_stream(url: str, api_key: str, model: str, max_tokens: int, read_bytes: int) -> socket.socket:
    if read_bytes <= 0 or max_tokens <= 0:
        raise ValueError("--read-bytes and --stalled-max-tokens must be positive")
    u = urllib.parse.urlparse(url)
    host, port = u.hostname or "127.0.0.1", u.port or (443 if u.scheme == "https" else 80)
    path = u.path or "/v1/chat/completions"
    body = build_body(model, "Write a very long essay about the history of computing.", max_tokens, True)
    headers = [
        f"POST {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        "Accept: text/event-stream",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if api_key:
        headers.append(f"Authorization: Bearer {api_key}")
    req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body

    sock = socket.create_connection((host, port), timeout=15)
    try:
        if u.scheme == "https":
            import ssl
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
        sock.sendall(req)
        # Closing the response releases its buffered reader, leaving the raw socket open.
        with http.client.HTTPResponse(sock) as response:
            got = read_stream_start(response, read_bytes)
        print(f"stalled client: read {got} SSE body bytes, now intentionally stops reading (socket stays open)")
        return sock
    except BaseException:
        sock.close()
        raise


def probe(url: str, api_key: str, model: str, timeout: float) -> float:
    body = build_body(model, "Say hello in five words.", 32, False)
    req = urllib.request.Request(url, data=body, method="POST",
                                headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise ValueError(f"probe returned HTTP {resp.status}, expected 200")
        if not isinstance(chat_choice(resp.read()).get("message"), dict):
            raise ValueError("missing probe reply message")
    return time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="Stalled-reader acceptance check")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--probes", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=45.0, help="per-probe timeout (s)")
    ap.add_argument("--stalled-max-tokens", type=int, default=2048)
    ap.add_argument("--read-bytes", type=int, default=4096, help="minimum SSE body bytes before stalling")
    args = ap.parse_args()
    if args.probes <= 0:
        ap.error("--probes must be positive")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be positive and finite")

    try:
        stalled = open_stalled_stream(args.url, args.api_key, args.model, args.stalled_max_tokens, args.read_bytes)
    except (OSError, ValueError, http.client.HTTPException) as exc:
        print(f"FAIL: cannot establish stalled stream: {exc}", file=sys.stderr)
        return 2
    failed = 0
    try:
        for i in range(args.probes):
            try:
                dt = probe(args.url, args.api_key, args.model, args.timeout)
                print(f"probe {i + 1}: {dt:.2f}s")
            except (OSError, ValueError, http.client.HTTPException) as exc:
                if isinstance(exc, urllib.error.HTTPError):
                    exc.close()
                failed += 1
                print(f"probe {i + 1}: failed ({exc})")
    finally:
        stalled.close()

    if failed:
        print(f"VERDICT: {failed}/{args.probes} probes failed with a stalled reader")
        return 3
    print("VERDICT: queue unaffected by a stalled reader -> OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())