#!/usr/bin/env python3
"""Acceptance check for the client-disconnect fix.

Reproduces the failure that used to freeze the whole queue: one streaming client that stops
reading (asleep laptop, frozen tab, buffering proxy) while keeping its TCP connection open.

    python3 tools/check_disconnect_cancel.py                 # default http://127.0.0.1:8080
    python3 tools/check_disconnect_cancel.py --timeout 30 --probes 3 --api-key $KEY

Steps
  1. open a streaming /v1/chat/completions request, read ~4 KiB, then stop reading forever
     (the socket stays open, exactly like a suspended client);
  2. fire --probes normal short requests and time them;
  3. print the verdict and close the stalled socket.

Exit code 0 = the queue stayed usable, 3 = the probes were blocked (bug reproduced).
"""
from __future__ import annotations

import argparse
import json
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


def open_stalled_stream(url: str, api_key: str, model: str, max_tokens: int, read_bytes: int) -> socket.socket:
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
    if u.scheme == "https":
        import ssl
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    sock.sendall(req)
    got = 0
    while got < read_bytes:
        chunk = sock.recv(4096)
        if not chunk:
            break
        got += len(chunk)
    print(f"stalled client: read {got} bytes, now intentionally stops reading (socket stays open)")
    return sock


def probe(url: str, api_key: str, model: str, timeout: float) -> float:
    body = build_body(model, "Say hello in five words.", 32, False)
    req = urllib.request.Request(url, data=body, method="POST",
                                headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp.read()
    return time.monotonic() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description="Stalled-reader acceptance check")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--probes", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=45.0, help="per-probe timeout (s)")
    ap.add_argument("--stalled-max-tokens", type=int, default=2048)
    ap.add_argument("--read-bytes", type=int, default=4096)
    args = ap.parse_args()

    stalled = open_stalled_stream(args.url, args.api_key, args.model, args.stalled_max_tokens, args.read_bytes)
    blocked = 0
    try:
        for i in range(args.probes):
            try:
                dt = probe(args.url, args.api_key, args.model, args.timeout)
                print(f"probe {i + 1}: {dt:.2f}s")
            except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as e:
                blocked += 1
                print(f"probe {i + 1}: blocked after {args.timeout:.0f}s ({e})")
    finally:
        stalled.close()

    if blocked:
        print(f"VERDICT: {blocked}/{args.probes} probes were blocked by one stalled reader -> bug reproduced")
        return 3
    print("VERDICT: queue unaffected by a stalled reader -> OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())