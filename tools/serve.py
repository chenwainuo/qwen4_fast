#!/usr/bin/env python3
"""
qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode / Cursor / OpenAI SDK ready).

Wraps the persistent `--serve-stdin` native C++/CUDA engine (`./qwen4_fast` or `./qwen4_fast_iq`)
using Python's stdlib ThreadingHTTPServer + Qwen4's exact Hugging Face tokenizer & Jinja chat template.
Zero extra dependencies beyond `transformers` / `tokenizers` / `jinja2` already installed by deploy.sh.

Supports:
  - GET  /health
  - GET  /v1/telemetry (and /metrics.json)
  - GET  /v1/models
  - GET  /api/v1/models (LM Studio metadata plus models[].qwen4_fast.reasoning)
  - GET  /api/tags, /props, /v1/props, /version and POST /api/show (discovery only)
  - POST /v1/chat/completions (streaming SSE + non-streaming JSON)
  - POST /v1/messages (Anthropic Messages API, streaming + non-streaming)
  - POST /v1/responses (OpenAI Responses API, streaming + non-streaming)
  - POST /v1/search (optional privacy-first web search for the chat UI; stdlib DuckDuckGo HTML, opt-in only)
  - Qwen4 <think>...</think> -> OpenAI `reasoning_content` / Anthropic `thinking`
  - Qwen4 <tool_call><function=...><parameter=...> -> OpenAI `tool_calls` (multi-turn safe)
  - Optional thinking budget (`--thinking-budget`, request `thinking_budget`): thinking that overruns is closed and answered
"""
from __future__ import annotations

import argparse
import array
import ipaddress
import json
import math
import os
import re
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
import zlib
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


STOP_TOKEN_IM_END = 248046      # <|im_end|>
STOP_TOKEN_EOS = 248044         # <|endoftext|>
TOK_TOOL_CALL_START = 248058    # <tool_call>
TOK_TOOL_CALL_END = 248059      # </tool_call>
TOK_THINK_START = 248068        # <think>
TOK_THINK_END = 248069          # </think>

DEFAULT_MODEL_ID = "qwen4-35b-a3b"
GEN_MAX_BODY_BYTES = 64 * 1024 * 1024  # bound for generation-path JSON bodies (images/video base64 included)
REASONING_EFFORTS = ("off", "low", "high", "xhigh")
LEGACY_MODEL_ID = "Qwen4-35B-A3B"  # pre-existing public alias, served alongside ctx.model_id when distinct
SHOW_MAX_BODY_BYTES = 64 * 1024  # bound for POST /api/show JSON bodies
CONTEXT_MARGIN_TOKENS = 16      # Same headroom below --max-seq as the request paths and the engine keep
# Thinking budget (--thinking-budget): what a reply keeps for its answer / tool call when thinking is cut short.
THINK_BUDGET_MIN_ANSWER_TOKENS = 2048
DEFAULT_THINK_BUDGET_NOTE = "I have thought enough; I will act now."
DEFAULT_THINK_LOOP_NOTE = "I am repeating myself; let me stop thinking and give a direct answer now."
VALID_DECODE_MODES = ("hybrid", "dflash2", "nospec")


# --- vision (mmproj) support helpers ------------------------------------------------
# The engine loads an mmproj clip tower via --mmproj; serve.py smart-resizes each
# image (Qwen-VL rule: keep aspect, align to 32, pixel count clamped), expands each
# template <|image_pad|> in place into (w/32)*(h/32) vision tokens, and ships raw
# RGB plus the grid as an "IMG" stdin line before the GEN line. Video parts are
# anchored by dummy image parts so their frame-group pads land at the original
# content position (each 2-frame group preceded by its midpoint timestamp).
VISION_ALIGN = 32  # patch 16 * spatial merge 2
VISION_PAD_TOKEN = "<|image_pad|>"
VISION_MIN_PIXELS = 8 * 32 * 32
VISION_MAX_PIXELS = 4096 * 32 * 32
VISION_ENGINE_MAX_PIXELS = 1024 * 1024  # engine buffer cap for the vision tower


def _smart_resize(w: int, h: int, max_pix: Optional[int] = None):
    """Qwen-VL style resize: preserve aspect ratio, align to 32, clamp pixel count."""
    import math
    f = VISION_ALIGN
    wb = max(f, round(w / f) * f)
    hb = max(f, round(h / f) * f)
    max_pix = min(VISION_MAX_PIXELS, max_pix or VISION_ENGINE_MAX_PIXELS)
    if wb * hb > max_pix:
        beta = math.sqrt(w * h / max_pix)
        wb = max(f, math.floor(w / beta / f) * f)
        hb = max(f, math.floor(h / beta / f) * f)
    elif wb * hb < VISION_MIN_PIXELS:
        beta = math.sqrt(VISION_MIN_PIXELS / (w * h))
        wb = max(f, math.ceil(w * beta / f) * f)
        hb = max(f, math.ceil(h * beta / f) * f)
    # Minimum side alignment can push very thin images past the engine cap.
    if wb * hb > max_pix:
        if wb >= hb:
            wb = max_pix // hb // f * f
        else:
            hb = max_pix // wb // f * f
    return wb, hb


VISION_VIDEO_MAX_FRAMES = 512         # hard ceiling; fixed 2fps, frames = min(ceil(2*duration), ceiling)
VISION_VIDEO_MAX_PIXELS = 512 * 512   # per frame, keeps video token cost sane


def _walk_video_b64(obj, out):
    """Collect video payloads (data: URLs) from content parts in order."""
    if isinstance(obj, dict):
        t = obj.get("type")
        if t in ("video", "video_url"):
            u = obj.get("video") or obj.get("video_url")
            url = u.get("url") if isinstance(u, dict) else u
            if isinstance(url, str) and url.startswith("data:") and "," in url:
                out.append(url.split(",", 1)[1])
        for v in obj.values():
            _walk_video_b64(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_video_b64(v, out)
    return out


VIDEO_DECODE_TIMEOUT = 60  # seconds; covers the whole ffmpeg read, not just proc.wait()


def _decode_video_frames(b64str: str, max_pix: int, max_frames: int):
    """Decode a video to raw RGB frames at 2 fps via ffmpeg. Returns (w, h, [frames])."""
    import base64
    import os
    import subprocess
    import tempfile
    raw = base64.b64decode(b64str)
    fd, path = tempfile.mkstemp(suffix=".bin")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        del raw
        pr = subprocess.run(
            ["ffprobe", "-protocol_whitelist", "file", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0:s=x", path],
            capture_output=True, text=True, timeout=60)
        dims = pr.stdout.strip().split("x")
        if len(dims) < 2:
            return None
        w, h = int(dims[0]), int(dims[1])
        # fixed 2fps sampling; frame count adapts to duration (whole clip covered at
        # 2fps up to VISION_VIDEO_MAX_FRAMES frames, then the ceiling truncates)
        fps_eff = 2.0
        cap = max_frames
        try:
            pr2 = subprocess.run(
                ["ffprobe", "-protocol_whitelist", "file", "-v", "error", "-show_entries", "format=duration",
                 "-of", "csv=p=0", path],
                capture_output=True, text=True, timeout=60)
            d = float(pr2.stdout.strip())
            if d > 0:
                cap = min(max_frames, int(math.ceil(2.0 * d)))
        except Exception:
            pass
        vw, vh = _smart_resize(w, h, max_pix)
        fsz = vw * vh * 3
        # Pipe output to a temp file and let subprocess.run own the timeout/kill
        # for the whole read (a bare stdout.read() before wait() can block forever).
        with tempfile.TemporaryFile() as out:
            result = subprocess.run(
                ["ffmpeg", "-protocol_whitelist", "file", "-v", "error", "-i", path,
                 "-vf", f"fps={fps_eff},scale={vw}:{vh}:flags=area",
                 "-frames:v", str(cap),
                 "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                stdout=out, stderr=subprocess.DEVNULL, timeout=VIDEO_DECODE_TIMEOUT)
            if result.returncode:
                return None
            out.seek(0)
            frames = []
            while len(frames) < cap:
                buf = out.read(fsz)
                if len(buf) < fsz:
                    break
                frames.append(buf)
        if not frames:
            return None
        return vw, vh, frames, fps_eff
    finally:
        os.unlink(path)


def _walk_image_b64(obj, out):
    """Collect base64 image payloads (data: URLs / anthropic base64 sources) in order."""
    if isinstance(obj, dict):
        t = obj.get("type")
        if t == "image_url":
            u = obj.get("image_url")
            url = u.get("url") if isinstance(u, dict) else u
            if isinstance(url, str) and url.startswith("data:") and "," in url:
                out.append(url.split(",", 1)[1])
        elif t == "input_image":
            u = obj.get("image_url")
            if isinstance(u, str) and u.startswith("data:") and "," in u:
                out.append(u.split(",", 1)[1])
        elif t == "image":
            src = obj.get("source")
            if isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
                out.append(src["data"])
        for v in obj.values():
            _walk_image_b64(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_image_b64(v, out)
    return out


def _decode_image_to_768_rgb(b64str: str):
    """Decode an encoded image to smart-resized RGB; returns (w, h, raw b64).

    Pillow is an OPTIONAL enhancement (not a heavy runtime dep): without it we
    cannot resize and return None so the caller fails loudly.
    """
    import base64
    import io
    try:
        from PIL import Image
        from PIL.Image import DecompressionBombError
    except ImportError:
        return None
    try:
        raw = base64.b64decode(b64str)
        im = Image.open(io.BytesIO(raw))
        im = im.convert("RGB")
        w, h = im.size
        wb, hb = _smart_resize(w, h)
        if (wb, hb) != (w, h):
            im = im.resize((wb, hb), Image.BILINEAR)
        return wb, hb, base64.b64encode(im.tobytes()).decode()
    except DecompressionBombError as e:
        raise ValueError(f"image too large: {e}") from e


def _walk_media_parts(obj, out=None):
    """(kind, payload) pairs in content order: ("img", b64) / ("vid", b64)."""
    if out is None:
        out = []
    if isinstance(obj, dict):
        t = obj.get("type")
        if t == "image_url":
            u = obj.get("image_url")
            url = u.get("url") if isinstance(u, dict) else u
            if isinstance(url, str) and url.startswith("data:") and "," in url:
                out.append(("img", url.split(",", 1)[1]))
        elif t in ("video", "video_url"):
            u = obj.get("video") or obj.get("video_url")
            url = u.get("url") if isinstance(u, dict) else u
            if isinstance(url, str) and url.startswith("data:") and "," in url:
                out.append(("vid", url.split(",", 1)[1]))
        elif t == "input_image":
            u = obj.get("image_url")
            if isinstance(u, str) and u.startswith("data:") and "," in u:
                out.append(("img", u.split(",", 1)[1]))
        elif t == "image":
            src = obj.get("source")
            if isinstance(src, dict) and src.get("type") == "base64" and src.get("data"):
                out.append(("img", src["data"]))
        for v in obj.values():
            _walk_media_parts(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk_media_parts(v, out)
    return out


_DUMMY_IMG_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="


def _replace_video_parts(obj):
    """Deep copy with video parts swapped for 1x1 image parts (template pad anchor)."""
    import copy

    def rec(o):
        if isinstance(o, dict):
            if o.get("type") in ("video", "video_url"):
                return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + _DUMMY_IMG_B64}}
            return {k: rec(v) for k, v in o.items()}
        if isinstance(o, list):
            return [rec(v) for v in o]
        return copy.deepcopy(o)

    return rec(obj)


_MEDIA_TYPES = ("image_url", "video", "video_url", "input_image", "image")


def _media_part_to_openai(part: Any) -> Optional[Dict[str, Any]]:
    """Native (Anthropic / Responses) media block -> canonical OpenAI content part.

    Only inline payloads (base64 sources / data: URLs) are kept: the engine needs the raw
    pixels, and a part that cannot be decoded must never reach the template (it would
    render an <|image_pad|> with no matching IMG line). Returns None for anything else.
    """
    if not isinstance(part, dict):
        return None
    t = part.get("type")
    if t in ("image_url", "input_image"):
        u = part.get("image_url")
        url = u.get("url") if isinstance(u, dict) else u
        if isinstance(url, str) and url.startswith("data:") and "," in url:
            return {"type": "image_url", "image_url": {"url": url}}
        return None
    if t == "image":
        src = part.get("source")
        if isinstance(src, dict):
            if src.get("type") == "base64" and src.get("data"):
                return {"type": "image_url", "image_url": {
                    "url": f"data:{src.get('media_type') or 'image/png'};base64,{src['data']}"}}
            if src.get("type") == "url":
                url = src.get("url")
                if isinstance(url, str) and url.startswith("data:") and "," in url:
                    return {"type": "image_url", "image_url": {"url": url}}
        return None
    if t in ("video", "video_url"):
        u = part.get("video") or part.get("video_url")
        url = u.get("url") if isinstance(u, dict) else u
        if isinstance(url, str) and url.startswith("data:") and "," in url:
            return part
        return None
    return None


def _strip_history_media(messages: List[Dict[str, Any]]) -> None:
    """Only the LAST user message keeps its media; earlier turns get a text placeholder.

    Re-sending a video in every request re-uploads/re-decodes/re-encodes it and buries
    the new image under thousands of stale vision pads.
    """
    if not isinstance(messages, list) or not messages:
        return
    last_user = -1
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            last_user = i
    for i, m in enumerate(messages):
        if i == last_user or not isinstance(m, dict):
            continue
        c = m.get("content")
        if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in _MEDIA_TYPES for p in c):
            m["content"] = [
                p if not (isinstance(p, dict) and p.get("type") in _MEDIA_TYPES)
                else {"type": "text", "text": "[media omitted from history]"}
                for p in c
            ]


def _expand_media_pads(prompt_ids, media, pad_id, tokenizer):
    """Expand each single-pad run in content order and build the engine IMG / IMG2 lines.

    Returns (prompt_ids, lines, error_message); error_message is None on success.
    """
    lines: List[str] = []
    import base64 as _b64
    queue = []
    for kind, payload in media:
        if kind == "img":
            try:
                d = _decode_image_to_768_rgb(payload)  # smart-resized (w, h, b64)
            except (ValueError, OSError, TypeError):
                return prompt_ids, lines, "Invalid image data"
            if d is None:
                return prompt_ids, lines, "image input requires Pillow on the server (pip install pillow)"
            queue.append(("img", d))
        else:
            try:
                dec = _decode_video_frames(payload, VISION_VIDEO_MAX_PIXELS, VISION_VIDEO_MAX_FRAMES)
            except (ValueError, OSError, TypeError, subprocess.TimeoutExpired):
                dec = None
            if dec is None:
                return prompt_ids, lines, "video decode failed (ffmpeg required)"
            vw, vh, frames, fps_eff = dec
            groups = []
            step = 2.0 / fps_eff  # seconds per sampled frame
            fi = 0
            gj = 0
            while fi < len(frames):
                f0 = frames[fi]
                f1 = frames[fi + 1] if fi + 1 < len(frames) else f0
                groups.append((vw, vh, f0, f1, gj * step + step / 2))
                gj += 1
                fi += 2
            queue.append(("vid", groups))
    # expand each single-pad run in place, in content order
    out = []
    qi = 0
    i = 0
    n_ids = len(prompt_ids)
    while i < n_ids:
        if prompt_ids[i] == pad_id:
            j = i
            while j < n_ids and prompt_ids[j] == pad_id:
                j += 1
            if qi >= len(queue):
                return prompt_ids, lines, "media/pad run count mismatch after template encoding"
            kind, payload = queue[qi]
            qi += 1
            if kind == "img":
                w, h, b = payload
                cells = (w // 32) * (h // 32)
                p0 = len(out)
                out.extend([pad_id] * cells)
                lines.append(f"IMG {w} {h} {pad_id} {w // 32} {h // 32} {p0} {b}\n")
            else:
                for (vw, vh, f0, f1, mid) in payload:
                    ts_tok = tokenizer.encode(f"<{mid:.1f} seconds>", add_special_tokens=False)
                    cells = (vw // 32) * (vh // 32)
                    p0 = len(out) + len(ts_tok)
                    out.extend(ts_tok)
                    out.extend([pad_id] * cells)
                    lines.append(f"IMG2 {vw} {vh} {pad_id} {vw // 32} {vh // 32} {p0} "
                                 f"{_b64.b64encode(f0).decode()} {_b64.b64encode(f1).decode()}\n")
            i = j
            continue
        out.append(prompt_ids[i])
        i += 1
    if qi != len(queue):
        return prompt_ids, lines, "media/pad run count mismatch after template encoding"
    prompt_ids = out
    import sys as _sys
    try:
        print(f"[media] queue={[(k, (len(p) if k == 'vid' else 1)) for k, p in queue]} "
              f"runs_expanded={qi} lines={len(lines)} ids={len(prompt_ids)}",
              file=_sys.stderr, flush=True)
    except Exception:
        pass  # logging must never break the request path
    return prompt_ids, lines, None


def detect_thinking_loop(
    tokens: List[int],
    min_period: int = 6,
    max_period: int = 128,
    min_repeats: int = 4,
    min_total: int = 96,
) -> int:
    """Detect an exact repeating token cycle at the tail of a <think> buffer.

    Returns the repeating period `p` (>= min_period) when the tail contains at least
    `max(min_repeats, ceil(min_total / p))` consecutive identical copies of a `p`-token block,
    or 0 when no loop is present. Amortized O(max_period) per step via 2-point prefilter.
    """
    n = len(tokens)
    if n < min_total:
        return 0
    last = tokens[-1]
    max_p = min(max_period, n // min_repeats)
    for p in range(min_period, max_p + 1):
        if tokens[-1 - p] != last or tokens[-1 - 2 * p] != last:
            continue
        reps = max(min_repeats, (min_total + p - 1) // p)
        if n < p * reps:
            continue
        block = tokens[n - p:]
        matched = True
        for r in range(2, reps + 1):
            if tokens[n - r * p : n - (r - 1) * p] != block:
                matched = False
                break
        if matched:
            return p
    return 0


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except (TypeError, ValueError):
        return default


# A client that keeps its TCP connection open but stops reading (asleep laptop, frozen tab,
# buffering proxy) used to block `wfile.write()` forever *while the single engine lock was
# held*, which froze every queued request. Bound both waits, and treat a dead peer as a
# cancellation so the GPU goes straight back to the next request in line.
CLIENT_IDLE_READ_TIMEOUT_S = _env_float("QWEN4_CLIENT_READ_TIMEOUT", 300.0)
CLIENT_WRITE_TIMEOUT_S = _env_float("QWEN4_CLIENT_WRITE_TIMEOUT", 10.0)
CLIENT_CANCEL_DRAIN_WARN_S = _env_float("QWEN4_CLIENT_CANCEL_DRAIN_WARN", 5.0)


def _binary_contains_marker(bin_path: Any, marker: bytes) -> bool:
    """Instant (<5 ms), zero-subprocess binary capability probe."""
    try:
        p = Path(bin_path)
        if not p.is_file():
            resolved = shutil.which(str(bin_path))
            if not resolved:
                return False
            p = Path(resolved)
        overlap = b""
        tail = max(16, len(marker))
        with open(p, "rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf = overlap + chunk
                if marker in buf:
                    return True
                overlap = buf[-tail:]
        return False
    except OSError:
        return False


def binary_supports_sampling(bin_path: Any) -> bool:
    """Instant (<5 ms), zero-subprocess check for GEN_S lossless sampling support in native engine binary."""
    return _binary_contains_marker(bin_path, b"GEN_S")


def binary_supports_prefix_cache(bin_path: Any) -> bool:
    """Instant (<5 ms), zero-subprocess check for --prefix-cache-slots support in native engine binary."""
    return _binary_contains_marker(bin_path, b"--prefix-cache-slots")


def _prompt_to_i64_array(ids: List[int]) -> array.array:
    arr = array.array("q", ids)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def _lcp_and_crc32(prev: array.array, cur: array.array) -> Tuple[int, int]:
    """Fast C-speed memoryview binary-search LCP + IEEE CRC32 over little-endian int64 token IDs."""
    n = min(len(prev), len(cur))
    if n == 0:
        return 0, 0
    mp = memoryview(prev)
    mc = memoryview(cur)
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mp[:mid] == mc[:mid]:
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        return 0, 0
    return lo, zlib.crc32(mc[:lo]) & 0xFFFFFFFF


def probe_gpu_memory() -> Dict[str, Any]:
    """Query live GPU VRAM (CUDA via nvidia-smi) or Unified Memory (macOS via vm_stat/sysctl)."""
    if sys.platform == "darwin":
        try:
            mem_bytes = int(subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip())
            total_mb = mem_bytes // (1024 * 1024)
            vm_out = subprocess.check_output(["vm_stat"], text=True, stderr=subprocess.DEVNULL, timeout=2)
            page_sz = 16384
            m_ps = re.search(r"page size of (\d+) bytes", vm_out)
            if m_ps:
                page_sz = int(m_ps.group(1))
            pages = 0
            for key in ("Pages active", "Pages wired down", "Pages occupied by compressor"):
                m = re.search(rf"{re.escape(key)}:\s+(\d+)", vm_out)
                if m:
                    pages += int(m.group(1))
            used_mb = (pages * page_sz) // (1024 * 1024)
            chip, _ = detect_apple_silicon()
            return {
                "gpu_name": chip or "Apple Silicon",
                "gpu_vram_used_mb": used_mb,
                "gpu_vram_total_mb": total_mb,
                "memory_type": "unified",
            }
        except Exception:
            return {}
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip().splitlines()
        gpus = []
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                def _opt_int(val: str) -> Optional[int]:
                    try:
                        return int(float(val))
                    except Exception:
                        return None
                gpus.append((
                    parts[0],
                    parts[1],
                    _opt_int(parts[2]),
                    _opt_int(parts[3]),
                    _opt_int(parts[4]) if len(parts) > 4 else None,
                    _opt_int(parts[5]) if len(parts) > 5 else None,
                ))
        if not gpus:
            return {}
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        pick = None
        if cvd and cvd not in ("all", "-1"):
            first_id = cvd.split(",")[0].strip()
            pick = next((g for g in gpus if g[0] == first_id), None)
        if pick is None:
            pick = max(gpus, key=lambda g: (g[3] or 0))
        return {
            "gpu_name": pick[1],
            "gpu_vram_used_mb": pick[2],
            "gpu_vram_total_mb": pick[3],
            "gpu_util_pct": pick[4],
            "gpu_temp_c": pick[5],
            "memory_type": "vram",
        }
    except Exception:
        return {}


def detect_nvidia_gpu() -> Tuple[str, int, int]:
    """Return (gpu_name, vram_mb, sm_major) respecting CUDA_VISIBLE_DEVICES (or highest-VRAM GPU)."""
    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip().splitlines()
        gpus = []
        for ln in lines:
            parts = [p.strip() for p in ln.split(",")]
            if len(parts) >= 4:
                gpus.append((parts[0], parts[1], int(float(parts[2])), int(parts[3].split(".")[0])))
        if not gpus:
            return "", 0, 0
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvd and cvd not in ("all", "-1"):
            first_id = cvd.split(",")[0].strip()
            for idx, name, vram, cc in gpus:
                if idx == first_id:
                    return name, vram, cc
        # Pick highest-VRAM GPU (preferring newer SM on tie)
        best = max(gpus, key=lambda g: (g[2], g[3]))
        if not cvd and len(gpus) > 1 and best[0] != "0":
            os.environ["CUDA_VISIBLE_DEVICES"] = best[0]
        return best[1], best[2], best[3]
    except Exception:
        return "", 0, 0


def detect_apple_silicon() -> Tuple[str, int]:
    """Return (chip_name, mem_gb) on macOS Apple Silicon, or ('', 0) elsewhere."""
    if sys.platform != "darwin":
        return "", 0
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip() or "Apple Silicon"
    except Exception:
        chip = "Apple Silicon"
    try:
        mem_bytes = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip())
        mem_gb = mem_bytes // (1024 ** 3)
    except Exception:
        mem_gb = 16
    return chip, mem_gb


def _exe(path: Path) -> Path:
    if os.name == "nt":
        win_p = path.with_suffix(".exe")
        if win_p.exists():
            return win_p
    return path


IQ_MODEL_SUFFIXES = (".gguf", ".q4iq")
IQ_MODEL_TRACKS = ("auto", "ud_iq4_xs", "iq3_xxs")


def validate_iq_model(iq_model: Any, track: str) -> Path:
    """Validate an explicit --iq-model override; returns the expanded path.

    Only the CUDA IQ engine understands a direct trunk .gguf (its loader
    auto-detects the --model file type) or a .q4iq pack, so Metal and the
    Blackwell NVFP4 backend are rejected here instead of being launched
    with a model they cannot load.
    """
    p = Path(iq_model).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"--iq-model file not found: {p}")
    if p.suffix.lower() not in IQ_MODEL_SUFFIXES:
        raise ValueError(f"--iq-model must be a .gguf or .q4iq file: {iq_model}")
    if sys.platform == "darwin" or track == "metal":
        raise ValueError("--iq-model is only supported on the CUDA IQ backend, not Metal (--track metal / macOS)")
    if track not in IQ_MODEL_TRACKS:
        raise ValueError(
            f"--iq-model is incompatible with --track {track!r}; "
            "use --track auto, ud_iq4_xs, or iq3_xxs (CUDA IQ tracks)"
        )
    return p


def build_default_engine_cmd(
    repo_root: Path,
    models_dir: Path,
    track: str,
    prec_flag: str,
    max_seq: Optional[int],
    kv_mode: Optional[str],
    expert_profile: Optional[str],
    iq_model: Optional[Any] = None,
    mmproj: Optional[str] = None,
) -> Tuple[List[str], str]:
    """Auto-detect binary, weights, KV precision, and 12 GB / 16 GB expert profile."""
    iq_model_path: Optional[Path] = validate_iq_model(iq_model, track) if iq_model is not None else None
    if iq_model_path is None and (sys.platform == "darwin" or track == "metal"):
        chip, mem_gb = detect_apple_silicon()
        metal_bin = repo_root / "qwen4_fast_metal"
        if not metal_bin.exists():
            raise FileNotFoundError(f"Metal engine binary not found: {metal_bin}. Run `bash deploy.sh` first.")
        seq = max_seq or (65536 if mem_gb >= 24 else 16384)
        kv = kv_mode or ("bf16" if mem_gb >= 32 else "int8")
        cmd = [
            str(metal_bin),
            "--model", str(models_dir / "iq3_xxs" / "qwen4_iq.q4iq"),
            "--ple-gguf", str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
            "--dflash", str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        prof = expert_profile
        if not prof:
            cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
            cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
            if cand_a.exists():
                prof = str(cand_a)
            elif cand_b.exists():
                prof = str(cand_b)
        if prof:
            cmd.extend(["--expert-profile", prof])
        desc = f"metal iq3_xxs (kv={kv}, max_seq={seq}, chip={chip} {mem_gb} GB)"
        return cmd, desc

    gpu_name, vram_mb, cc_major = detect_nvidia_gpu()
    nvfp4_bin = _exe(repo_root / "qwen4_fast")
    iq_bin = _exe(repo_root / "qwen4_fast_iq")

    if iq_model_path is not None:
        # Explicit trunk override: always the CUDA IQ binary, whatever
        # auto-detection would otherwise have picked (including Blackwell).
        # Preserve an explicit ud_iq4_xs/iq3_xxs track (drives KV/profile
        # defaults below); only `auto` gets the iq3_xxs default.
        if track == "auto":
            track = "iq3_xxs"
    elif track == "auto":
        nvfp4_weights = models_dir / "nvfp4" / "qwen4_gpu.q4b"
        ud_iq4_weights = models_dir / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq"
        iq_weights = models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
        if cc_major >= 12 and vram_mb >= 28000 and nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        elif vram_mb >= 22000 and iq_bin.exists() and ud_iq4_weights.exists():
            track = "ud_iq4_xs"
        elif iq_bin.exists() and iq_weights.exists():
            track = "iq3_xxs"
        elif iq_bin.exists() and ud_iq4_weights.exists():
            track = "ud_iq4_xs"
        elif nvfp4_bin.exists() and nvfp4_weights.exists():
            track = "nvfp4"
        else:
            track = "ud_iq4_xs" if vram_mb >= 22000 else "iq3_xxs"

    if track == "nvfp4":
        binary = nvfp4_bin
        if not binary.exists():
            raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
        seq = max_seq or 262144
        kv = kv_mode or "fp8"
        cmd = [
            str(binary),
            "--model", str(models_dir / "nvfp4" / "qwen4_gpu.q4b"),
            "--dflash", str(models_dir / "nvfp4" / "dflash2.q4b"),
            "--ple-dir", str(models_dir / "nvfp4" / "ple_fp8"),
            prec_flag,
            "--max-seq", str(seq),
            "--kv", kv,
            "--serve-stdin",
        ]
        desc = f"nvfp4 ({prec_flag}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
        return cmd, desc

    binary = iq_bin
    if not binary.exists():
        raise FileNotFoundError(f"Engine binary not found: {binary}. Run deploy.sh / deploy.ps1 first.")
    is_ud_iq4 = (track == "ud_iq4_xs")
    seq = max_seq or (32768 if (0 < vram_mb < 11000) else 65536)
    if kv_mode:
        kv = kv_mode
    elif is_ud_iq4:
        # 4-bit UD-IQ4_XS fits 100% of 10,240 experts in 24 GB VRAM (20.77 / 23.56 GiB) with INT8 KV!
        kv = "bf16" if vram_mb >= 32000 else "int8"
    elif vram_mb >= 22000:
        kv = "bf16"
    else:
        kv = "int8"

    model_path = iq_model_path if iq_model_path is not None else (
        models_dir / "ud_iq4_xs" / "qwen4_ud_iq4xs.q4iq"
        if is_ud_iq4
        else models_dir / "iq3_xxs" / "qwen4_iq.q4iq"
    )
    cmd = [
        str(binary),
        "--model", str(model_path),
        "--ple-gguf", str(models_dir / "iq3_xxs" / "Qwen4-35B-A3B-ngram-IQ4_NL.gguf"),
        "--dflash", str(models_dir / "iq3_xxs" / "dflash2_q4.q4iq"),
        "--max-seq", str(seq),
        "--kv", kv,
        "--serve-stdin",
    ]
    prof = expert_profile
    if not prof and 0 < vram_mb < (22000 if is_ud_iq4 else 15000):
        cand_a = repo_root / "profiles" / "expert_profile_q4ep.bin"
        cand_b = models_dir / "iq3_xxs" / "expert_profile_q4ep.bin"
        if cand_a.exists():
            prof = str(cand_a)
        elif cand_b.exists():
            prof = str(cand_b)
    if prof:
        cmd.extend(["--expert-profile", prof])
    if mmproj:
        cmd.extend(["--mmproj", mmproj])
    desc = f"{'ud_iq4_xs' if is_ud_iq4 else 'iq3_xxs'} (kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
    if iq_model_path is not None:
        desc = f"iq ({iq_model_path.name}, kv={kv}, max_seq={seq}, gpu={gpu_name or 'CUDA'})"
    return cmd, desc


def normalize_messages_for_qwen4(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Normalize OpenAI/OpenCode messages so Qwen4's chat_template.jinja never trips on parts or tool args."""
    out: List[Dict[str, Any]] = []
    for raw in messages:
        msg = dict(raw)
        content = msg.get("content")
        if content is None:
            msg["content"] = ""
        elif isinstance(content, list):
            norm_parts = []
            for part in content:
                if isinstance(part, str):
                    norm_parts.append({"type": "text", "text": part})
                elif isinstance(part, dict):
                    ptype = part.get("type")
                    if ptype in ("text", "input_text", "output_text"):
                        norm_parts.append({"type": "text", "text": str(part.get("text") or "")})
                    elif ptype in ("image", "image_url", "video", "video_url", "audio", "audio_url"):
                        norm_parts.append(part)
                    elif "text" in part:
                        norm_parts.append({"type": "text", "text": str(part.get("text") or "")})
            msg["content"] = norm_parts if norm_parts else ""
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            fixed_calls = []
            for tc in msg["tool_calls"]:
                tc_copy = dict(tc)
                fn = dict(tc_copy.get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    s = args.strip()
                    if not s:
                        fn["arguments"] = {}
                    else:
                        try:
                            parsed = json.loads(s)
                            fn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                        except Exception:
                            fn["arguments"] = {"raw": s}
                elif args is None:
                    fn["arguments"] = {}
                tc_copy["function"] = fn
                fixed_calls.append(tc_copy)
            msg["tool_calls"] = fixed_calls
        out.append(msg)
    return out


def coerce_param_value(raw_val: str, schema: Optional[Dict[str, Any]]) -> Any:
    """Coerce XML parameter string according to the declared tool JSON schema when present."""
    val = raw_val
    ptype = (schema or {}).get("type")
    if ptype == "string":
        return val
    stripped = val.strip()
    if ptype == "boolean":
        if stripped.lower() == "true":
            return True
        if stripped.lower() == "false":
            return False
    if ptype == "integer":
        try:
            return int(stripped)
        except ValueError:
            pass
    if ptype == "number":
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, (int, float)) and not isinstance(parsed, bool):
                return parsed
        except Exception:
            try:
                return float(stripped)
            except ValueError:
                pass
    if ptype in ("array", "object") or ptype is None:
        if stripped and stripped[0] in "[{\"0123456789-tfn":
            try:
                parsed = json.loads(stripped)
                if ptype is None and isinstance(parsed, (dict, list, bool, int, float)):
                    return parsed
                if ptype == "array" and isinstance(parsed, list):
                    return parsed
                if ptype == "object" and isinstance(parsed, dict):
                    return parsed
            except Exception:
                pass
    return val


def parse_qwen4_tool_call(body: str, tools: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
    """Parse a single Qwen4 <tool_call>...</tool_call> inner body into an OpenAI function call dict."""
    text = body.strip()
    if not text:
        return None

    # Build schema lookup by function name -> property schemas
    prop_schemas: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for t in (tools or []):
        fn = t.get("function") if isinstance(t, dict) and "function" in t else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn.get("name"):
            params = fn.get("parameters") or {}
            props = params.get("properties") if isinstance(params, dict) else {}
            prop_schemas[fn["name"]] = props if isinstance(props, dict) else {}

    # Primary Qwen4 format: <function=name><parameter=k>v</parameter></function>
    m_fn = re.search(r"<function=([^>\s]+)>([\s\S]*?)(?:</function>|$)", text)
    if m_fn:
        fn_name = m_fn.group(1).strip()
        fn_body = m_fn.group(2)
        fn_props = prop_schemas.get(fn_name, {})
        args: Dict[str, Any] = {}
        for pm in re.finditer(r"<parameter=([^>\s]+)>\r?\n?([\s\S]*?)\r?\n?</parameter>", fn_body):
            k = pm.group(1).strip()
            v = pm.group(2)
            args[k] = coerce_param_value(v, fn_props.get(k))
        return {
            "id": f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {
                "name": fn_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }

    # Fallback JSON format: {"name": "...", "arguments": {...}}
    try:
        obj = json.loads(text)
        if isinstance(obj, dict) and obj.get("name"):
            args = obj.get("arguments", {})
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            return {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": str(obj["name"]), "arguments": args},
            }
    except Exception:
        pass
    return None


class IncrementalDecoder:
    """Safe O(1) streaming BPE decoder that avoids splitting multi-byte UTF-8 characters."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.ids: List[int] = []

    def reset(self) -> None:
        self.ids.clear()

    def push_many(self, token_ids: List[int]) -> str:
        if not token_ids:
            return ""
        self.ids.extend(token_ids)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        # Hold back incomplete trailing UTF-8 sequence (replacement char), capping buffer at 8 tokens
        if text.endswith("\ufffd") and len(self.ids) < 8:
            return ""
        self.ids.clear()
        return text

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        if text.endswith("\ufffd") and len(self.ids) < 8:
            return ""
        self.ids.clear()
        return text

    def flush(self) -> str:
        if not self.ids:
            return ""
        text = self.tokenizer.decode(self.ids, skip_special_tokens=False)
        self.ids.clear()
        return text


class StopSequenceFilter:
    """Hold back a trailing suffix that is a proper prefix of a stop sequence.

    Feed decoded text pieces as they arrive; a stop sequence split across
    pieces (or across speculative bursts) is still caught, text before it is
    emitted, and neither the stop text nor anything after it is leaked.
    `matched` records the stop sequence that fired (or None).
    """

    def __init__(self, stop_sequences: Iterable[str]):
        self.stops = [s for s in stop_sequences if isinstance(s, str) and s]
        self.held = ""
        self.matched: Optional[str] = None

    def feed(self, piece: str, final: bool = False) -> str:
        if self.matched is not None:
            return ""
        if not self.stops:
            return piece
        text = self.held + piece
        self.held = ""
        best_pos, best = None, None
        for ss in self.stops:
            pos = text.find(ss)
            if pos >= 0 and (best_pos is None or pos < best_pos):
                best_pos, best = pos, ss
        if best is not None:
            self.matched = best
            return text[:best_pos]
        if final:
            return text
        hold = 0
        for ss in self.stops:
            for k in range(min(len(ss) - 1, len(text)), hold, -1):
                if text.endswith(ss[:k]):
                    hold = k
                    break
        if hold:
            self.held, text = text[-hold:], text[:-hold]
        return text

    def flush(self) -> str:
        return self.feed("", final=True)


def _anthropic_system_text(sys_val: Any) -> str:
    if isinstance(sys_val, str):
        return sys_val
    if isinstance(sys_val, list):
        return "\n".join(str(b.get("text", "")) for b in sys_val if isinstance(b, dict) and b.get("type") == "text")
    return ""


def _anthropic_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(b.get("text", "")) for b in content if isinstance(b, dict) and b.get("type") == "text")
    return str(content)


def anthropic_to_openai(body: Dict[str, Any], *, keep_media: bool = False) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Shared Anthropic Messages -> (OpenAI messages, tools, fake OpenAI body).

    Used by both /v1/messages and /v1/messages/count_tokens so their token
    accounting (and reasoning settings) can never drift apart.

    keep_media=True keeps decodable image/video blocks as OpenAI content parts in
    their original block order (the template then renders one <|image_pad|> per
    part); the default leaves the text-only conversion byte-identical.
    """
    oa_msgs: List[Dict[str, Any]] = []
    sys_val = body.get("system")
    sys_txt = _anthropic_system_text(sys_val)
    if sys_txt:
        oa_msgs.append({"role": "system", "content": sys_txt})

    for m in body.get("messages") or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, str):
            oa_msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            oa_msgs.append({"role": role, "content": str(content)})
            continue
        text_parts: List[str] = []
        ordered_parts: List[Dict[str, Any]] = []
        tool_calls: List[Dict[str, Any]] = []
        tool_results: List[Dict[str, Any]] = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                text_parts.append(str(blk.get("text", "")))
                if keep_media:
                    ordered_parts.append({"type": "text", "text": str(blk.get("text", ""))})
            elif btype == "tool_use":
                tool_calls.append({
                    "id": blk.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": blk.get("name", ""),
                        "arguments": json.dumps(blk.get("input", {}), ensure_ascii=False),
                    },
                })
            elif btype == "tool_result":
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": blk.get("tool_use_id", ""),
                    "content": _anthropic_content_text(blk.get("content", "")),
                })
            elif btype in ("thinking", "redacted_thinking"):
                # Keep reasoning visible to the template instead of dropping it.
                txt = blk.get("thinking") or blk.get("text") or ""
                if txt:
                    text_parts.append(str(txt))
                    if keep_media:
                        ordered_parts.append({"type": "text", "text": str(txt)})
            elif keep_media:
                mp = _media_part_to_openai(blk)
                if mp is not None:
                    ordered_parts.append(mp)
        if role == "assistant":
            msg_obj: Dict[str, Any] = {"role": "assistant", "content": "\n".join(text_parts)}
            if tool_calls:
                msg_obj["tool_calls"] = tool_calls
            oa_msgs.append(msg_obj)
        else:
            for tr in tool_results:
                oa_msgs.append(tr)
            if keep_media and any(p.get("type") != "text" for p in ordered_parts):
                oa_msgs.append({"role": role, "content": ordered_parts})
            elif text_parts:
                oa_msgs.append({"role": role, "content": "\n".join(text_parts)})
            elif not tool_results:
                oa_msgs.append({"role": role, "content": ""})

    oa_tools: Optional[List[Dict[str, Any]]] = None
    if isinstance(body.get("tools"), list) and body["tools"]:
        oa_tools = []
        for t in body["tools"]:
            if isinstance(t, dict) and t.get("name"):
                oa_tools.append({
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": t.get("description", ""),
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                })

    fake_oa_body: Dict[str, Any] = {}
    th = body.get("thinking")
    if isinstance(th, dict) and th.get("type") == "disabled":
        fake_oa_body["reasoning_effort"] = "off"
    elif isinstance(th, dict) and th.get("type") == "enabled":
        fake_oa_body["reasoning_effort"] = "high"
    elif body.get("reasoning_effort"):
        fake_oa_body["reasoning_effort"] = body["reasoning_effort"]
    # Preserve other reasoning knobs so count_tokens encodes identically.
    for key in ("thinking_budget", "thinking_token_budget", "reasoning_budget_tokens",
                "chat_template_kwargs", "reasoning"):
        if body.get(key) is not None:
            fake_oa_body[key] = body[key]
    if isinstance(th, dict) and th.get("budget_tokens") is not None:
        fake_oa_body["thinking"] = th
    return oa_msgs, oa_tools, fake_oa_body


def _close_generator(gen: Any) -> None:
    close = getattr(gen, "close", None)
    if callable(close):
        close()


class EngineWorker:
    """Thread-safe manager around the persistent `--serve-stdin` CUDA engine process."""

    def __init__(self, cmd: List[str], default_mode: str = "hybrid", sampling_enabled: bool = False):
        self.cmd = cmd
        self.default_mode = default_mode
        self.sampling_enabled = sampling_enabled
        self.proc: Optional[subprocess.Popen[str]] = None
        self.lock = threading.Lock()
        # Set from the engine's `CAPS ...` handshake (see start()). Older binaries
        # do not print it, and sending SIGUSR1 to those would kill the engine process.
        self.cancel_supported = False
        self.delta_prompt_supported = False
        self.sample_penalties_supported = False
        self._last_prompt_arr: Optional[array.array] = None
        self.start()

    def start(self) -> None:
        self.stop()
        env = os.environ.copy()
        if sys.platform.startswith("linux"):
            # Expose pip-installed nvidia-cublas-cu12 / nvidia-cuda-runtime-cu12 libs if present
            import site
            extra_libs: List[str] = []
            for sp in site.getsitepackages() + [site.getusersitepackages()]:
                nv = Path(sp) / "nvidia"
                if nv.is_dir():
                    for lib_dir in nv.glob("*/lib"):
                        if lib_dir.is_dir():
                            extra_libs.append(str(lib_dir))
            if extra_libs:
                cur_ld = env.get("LD_LIBRARY_PATH", "")
                env["LD_LIBRARY_PATH"] = ":".join(extra_libs + ([cur_ld] if cur_ld else []))
        print(f"[serve] Starting engine: {' '.join(shlex.quote(c) for c in self.cmd)}", flush=True)
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None
        self.cancel_supported = False
        self.delta_prompt_supported = False
        self.sample_penalties_supported = False
        self._last_prompt_arr = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.wait()
                raise RuntimeError(f"Engine exited before READY (rc={rc})")
            s = line.strip()
            if s == "READY":
                print("[serve] Engine READY (weights resident in VRAM).", flush=True)
                return
            if s.startswith("CAPS"):
                # e.g. `CAPS cancel_sigusr1 delta_prompt sample_penalties`
                caps = set(s.split()[1:])
                self.cancel_supported = "cancel_sigusr1" in caps and hasattr(signal, "SIGUSR1")
                self.delta_prompt_supported = "delta_prompt" in caps
                self.sample_penalties_supported = "sample_penalties" in caps
                print(
                    f"[serve] Engine caps: {' '.join(sorted(caps))}"
                    f" (cancel={'on' if self.cancel_supported else 'off'},"
                    f" delta_prompt={'on' if self.delta_prompt_supported else 'off'},"
                    f" penalties={'on' if self.sample_penalties_supported else 'off'})",
                    flush=True,
                )
                continue
            if s:
                print(f"[engine] {s}", flush=True)

    def request_cancel(self) -> bool:
        """Ask the native engine to stop the in-flight generation at its next decode step.

        Returns True when the signal was delivered. Engines without the
        `CAPS cancel_sigusr1` handshake are left alone on purpose: SIGUSR1's default action
        is to terminate the process, which would drop the weights out of VRAM.
        """
        if not self.cancel_supported:
            return False
        sig = getattr(signal, "SIGUSR1", None)
        if sig is None or self.proc is None or self.proc.poll() is not None:
            return False
        try:
            self.proc.send_signal(sig)
            return True
        except Exception:
            return False

    def stop(self) -> None:
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                assert proc.stdin is not None
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                finally:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        pass
        self.proc = None
        self._last_prompt_arr = None

    def _format_full_req(
        self,
        use_mode: str,
        max_new: int,
        stops_csv: str,
        prompt_ids: List[int],
        temperature: float,
        top_p: float,
        top_k: int,
        eff_seed: int,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
    ) -> str:
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        if self.sampling_enabled:
            want_pen = (
                self.sample_penalties_supported
                and (
                    presence_penalty != 0.0
                    or frequency_penalty != 0.0
                    or repetition_penalty != 1.0
                    or min_p != 0.0
                )
            )
            if want_pen:
                return (
                    f"GEN_SP {use_mode} {max_new} {float(temperature):.6g} {float(top_p):.6g} "
                    f"{int(top_k)} {eff_seed} {float(presence_penalty):.6g} {float(frequency_penalty):.6g} "
                    f"{float(repetition_penalty):.6g} {float(min_p):.6g} {stops_csv} {prompt_csv}\n"
                )
            return (
                f"GEN_S {use_mode} {max_new} {float(temperature):.6g} {float(top_p):.6g} "
                f"{int(top_k)} {eff_seed} {stops_csv} {prompt_csv}\n"
            )
        return f"GEN {use_mode} {max_new} {stops_csv} {prompt_csv}\n"

    def stream_tokens(
        self,
        prompt_ids: List[int],
        max_new: int,
        stop_ids: List[int],
        mode: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: Optional[int] = None,
        img_lines: Optional[List[str]] = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
    ) -> Iterable[Tuple[str, Any]]:
        """
        Yield ('tokens', [id, ...]) as each speculative verify step completes,
        ending with ('done', stats_dict) or raising RuntimeError on ERR.
        """
        if img_lines is None:
            img_lines = []

        use_mode = mode or self.default_mode
        stops_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        eff_seed = int(seed) if seed is not None else (int.from_bytes(os.urandom(8), "little") & ((1 << 63) - 1))

        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
            cur_arr: Optional[array.array] = None
            used_delta = False
            req_line = ""
            want_pen = (
                self.sampling_enabled
                and self.sample_penalties_supported
                and (
                    presence_penalty != 0.0
                    or frequency_penalty != 0.0
                    or repetition_penalty != 1.0
                    or min_p != 0.0
                )
            )
            # Vision: a request that ships IMG lines must not use delta prefix reuse - its
            # prefix would be rebuilt from the previous prompt (the engine refuses it too).
            if self.delta_prompt_supported and prompt_ids and not img_lines:
                cur_arr = _prompt_to_i64_array(prompt_ids)
                if self._last_prompt_arr is not None and len(self._last_prompt_arr) >= 64:
                    lcp, crc = _lcp_and_crc32(self._last_prompt_arr, cur_arr)
                    if lcp >= 64:
                        suffix_csv = ",".join(str(x) for x in prompt_ids[lcp:]) if lcp < len(prompt_ids) else "-"
                        if self.sampling_enabled:
                            if want_pen:
                                req_line = (
                                    f"GEN_DSP {use_mode} {max_new} {float(temperature):.6g} {float(top_p):.6g} "
                                    f"{int(top_k)} {eff_seed} {float(presence_penalty):.6g} {float(frequency_penalty):.6g} "
                                    f"{float(repetition_penalty):.6g} {float(min_p):.6g} "
                                    f"{stops_csv} {lcp} {crc:08x} {suffix_csv}\n"
                                )
                            else:
                                req_line = (
                                    f"GEN_DS {use_mode} {max_new} {float(temperature):.6g} {float(top_p):.6g} "
                                    f"{int(top_k)} {eff_seed} {stops_csv} {lcp} {crc:08x} {suffix_csv}\n"
                                )
                        else:
                            req_line = f"GEN_D {use_mode} {max_new} {stops_csv} {lcp} {crc:08x} {suffix_csv}\n"
                        used_delta = True
            if not used_delta:
                req_line = self._format_full_req(
                    use_mode, max_new, stops_csv, prompt_ids, temperature, top_p, top_k, eff_seed,
                    presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                    repetition_penalty=repetition_penalty, min_p=min_p,
                )
            if img_lines:
                # A prompt that carried image pads must never seed a later delta prefix.
                self._last_prompt_arr = None

            def _send(line_to_send: str) -> None:
                assert self.proc is not None and self.proc.stdin is not None
                try:
                    for il in img_lines:
                        self.proc.stdin.write(il)
                    self.proc.stdin.write(line_to_send)
                    self.proc.stdin.flush()
                except BrokenPipeError:
                    self.start()
                    assert self.proc is not None and self.proc.stdin is not None
                    full_line = self._format_full_req(
                        use_mode, max_new, stops_csv, prompt_ids, temperature, top_p, top_k, eff_seed,
                        presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                        repetition_penalty=repetition_penalty, min_p=min_p,
                    )
                    for il in img_lines:
                        self.proc.stdin.write(il)
                    self.proc.stdin.write(full_line)
                    self.proc.stdin.flush()

            _send(req_line)
            if cur_arr is not None and self.delta_prompt_supported:
                self._last_prompt_arr = cur_arr

            finished = False
            try:
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        rc = self.proc.wait()
                        self.proc = None
                        self._last_prompt_arr = None
                        finished = True
                        raise RuntimeError(f"Engine process crashed mid-generation (rc={rc})")
                    s = line.strip()
                    if not s:
                        continue
                    if s.startswith("T "):
                        ids = [int(x) for x in s[2:].split(",") if x]
                        yield ("tokens", ids)
                    elif s.startswith("DONE "):
                        finished = True
                        parts = s.split()
                        stats = {
                            "completion_tokens": int(parts[1]) if len(parts) > 1 else 0,
                            "prefill_tps": float(parts[2]) if len(parts) > 2 else 0.0,
                            "decode_tps": float(parts[3]) if len(parts) > 3 else 0.0,
                            "avg_accept": float(parts[4]) if len(parts) > 4 else 1.0,
                        }
                        yield ("done", stats)
                        return
                    elif s.startswith("ERR "):
                        err_msg = s[4:]
                        if used_delta and err_msg == "prefix_mismatch":
                            # Engine rejected the delta prefix (e.g. restarted or diverged);
                            # seamlessly retry once with the full prompt.
                            used_delta = False
                            full_line = self._format_full_req(
                                use_mode, max_new, stops_csv, prompt_ids, temperature, top_p, top_k, eff_seed,
                                presence_penalty=presence_penalty, frequency_penalty=frequency_penalty,
                                repetition_penalty=repetition_penalty, min_p=min_p,
                            )
                            _send(full_line)
                            continue
                        finished = True
                        self._last_prompt_arr = None
                        raise ValueError(err_msg)
            finally:
                # If the client cancelled/disconnected mid-stream (Esc in OpenCode, Stop in the UI,
                # closed tab, dropped Wi-Fi), tell the engine to stop NOW instead of burning the rest
                # of max_new tokens, then drain until DONE/ERR so the stdin protocol never desyncs.
                if not finished and self.proc is not None and self.proc.stdout is not None:
                    cancelled = self.request_cancel()
                    drain_t0 = time.monotonic()
                    while True:
                        dline = self.proc.stdout.readline()
                        if not dline:
                            self.proc = None
                            break
                        ds = dline.strip()
                        if ds.startswith("DONE ") or ds.startswith("ERR "):
                            break
                    drain_dt = time.monotonic() - drain_t0
                    if cancelled and drain_dt > CLIENT_CANCEL_DRAIN_WARN_S:
                        sys.stderr.write(
                            f"[serve] warning: engine took {drain_dt:.1f}s to stop after cancel\n"
                        )


def _req_number(v: Any, f: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{f} must be a finite number")
    try:
        fv = float(v)
    except (OverflowError, ValueError):  # e.g. huge int (10**400) overflows float()
        raise ValueError(f"{f} must be a finite number") from None
    if not math.isfinite(fv):
        raise ValueError(f"{f} must be a finite number")
    return fv


def _req_int(v: Any, f: str, lo: Optional[int] = None, hi: Optional[int] = None) -> int:
    if isinstance(v, bool):
        raise ValueError(f"{f} must be an integer")
    if isinstance(v, int):
        iv = v
    elif isinstance(v, float) and math.isfinite(v) and v.is_integer():
        iv = int(v)
    else:
        raise ValueError(f"{f} must be an integer")
    if (lo is not None and iv < lo) or (hi is not None and iv > hi):
        raise ValueError(f"{f} must be between {lo} and {hi}")
    return iv


# GEN_S line is parsed in C++ as float/int32_t/uint64_t (engine.cu, engine_iq.cu);
# values outside those widths fail extraction (-> ERR bad_request) or overflow.
_F32_MAX = (2 - 2**-23) * 2**127
_INT32_MAX = 2**31 - 1
# uint64_t extraction wraps int64 negatives (-1 -> 2**64-1), so accept the union
# of signed-64 negatives and unsigned-64 positives; reject beyond either.
_SEED_RANGE = (-(2**63), 2**64 - 1)


def _sampling_values(body: Dict[str, Any]) -> Dict[str, Any]:
    """Validate present sampling fields once; shared by _validate_body and extract_sampling."""
    out: Dict[str, Any] = {}
    t = body.get("temperature")
    if t is not None:
        fv = _req_number(t, "temperature")
        if fv < 0 or fv > _F32_MAX:
            raise ValueError("temperature must be between 0 and 3.4028234663852886e+38")
        out["temperature"] = fv
    p = body.get("top_p")
    if p is not None:
        fv = _req_number(p, "top_p")
        if not 0.0 <= fv <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        out["top_p"] = fv
    if body.get("top_k") is not None:
        out["top_k"] = _req_int(body["top_k"], "top_k", 0, _INT32_MAX)
    sd = body.get("seed")
    if sd is not None and sd != "":
        out["seed"] = _req_int(sd, "seed", *_SEED_RANGE)
    pp = body.get("presence_penalty")
    if pp is not None:
        fv = _req_number(pp, "presence_penalty")
        if not -2.0 <= fv <= 2.0:
            raise ValueError("presence_penalty must be between -2 and 2")
        out["presence_penalty"] = fv
    fp = body.get("frequency_penalty")
    if fp is not None:
        fv = _req_number(fp, "frequency_penalty")
        if not -2.0 <= fv <= 2.0:
            raise ValueError("frequency_penalty must be between -2 and 2")
        out["frequency_penalty"] = fv
    rp = body.get("repetition_penalty")
    if rp is not None:
        fv = _req_number(rp, "repetition_penalty")
        if not (0.0 < fv <= 10.0):
            raise ValueError("repetition_penalty must be > 0 and <= 10")
        out["repetition_penalty"] = fv
    mp = body.get("min_p")
    if mp is not None:
        fv = _req_number(mp, "min_p")
        if not 0.0 <= fv <= 1.0:
            raise ValueError("min_p must be between 0 and 1")
        out["min_p"] = fv
    return out


def _block_err(block: Any) -> Optional[str]:
    if isinstance(block, str):
        return None
    if not isinstance(block, dict):
        return "content blocks must be strings or objects"
    text = block.get("text")
    if ("text" in block and text is not None and not isinstance(text, str)) \
            or (block.get("type") in ("text", "input_text", "output_text") and text is None):
        return "text must be a string"
    if isinstance(block.get("content"), list):
        for sub in block["content"]:
            err = _block_err(sub)
            if err:
                return err
    return None


def _msgs_err(messages: Any, *, allow_empty: bool = False) -> Optional[str]:
    if not isinstance(messages, list):
        return "messages must be a list"
    if not allow_empty and not messages:
        return "messages must be a non-empty list"
    for m in messages:
        if not isinstance(m, dict):
            return "message must be an object"
        if m.get("role") is not None and not isinstance(m.get("role"), str):
            return "role must be a string"
        c = m.get("content")
        if c is None or isinstance(c, str):
            continue
        if not isinstance(c, list):
            return "content must be a string, list, or null"
        for b in c:
            err = _block_err(b)
            if err:
                return err
    return None


_LENS = {"chat": ("max_completion_tokens", "max_tokens"), "anthropic": ("max_tokens",),
         "responses": ("max_output_tokens",)}


def _max_tokens(body: Dict[str, Any], kind: str, default: int) -> int:
    """First present (non-null) length field wins; 0/negative/non-int is a 400, not 'use default'."""
    for f in _LENS[kind]:
        if f in body and body[f] is not None:
            v = _req_int(body[f], f)
            if v < 1:
                raise ValueError(f"{f} must be a positive integer")
            return v
    return default


def _validate_body(body: Any, kind: str) -> Optional[str]:
    """Single shared gate for all 3 generation APIs + count_tokens. kind in _LENS or 'count'."""
    if not isinstance(body, dict):
        return "request body must be a JSON object"
    try:
        _sampling_values(body)
        if kind in _LENS:
            _max_tokens(body, kind, 1)  # validate only; handlers re-read via _max_tokens
        elif kind == "count" and body.get("max_tokens") is not None:
            _max_tokens(body, "anthropic", 1)  # count_tokens ignores length, but 0/garbage must not pass
        for f in ("thinking_budget", "thinking_token_budget", "reasoning_budget_tokens"):
            v = body.get(f)
            if isinstance(v, float) and not math.isfinite(v):
                return f"{f} must be finite"
        for nest, key in (("reasoning", "max_tokens"), ("thinking", "budget_tokens")):
            v = body.get(nest, {}).get(key) if isinstance(body.get(nest), dict) else None
            if isinstance(v, float) and not math.isfinite(v):
                return f"{nest}.{key} must be finite"
    except ValueError as e:
        return str(e)
    if body.get("model") is not None and not isinstance(body["model"], str):
        return "model must be a string"
    if body.get("tools") is not None:
        if not isinstance(body["tools"], list):
            return "tools must be a list"
        for tool in body["tools"]:
            if not isinstance(tool, dict):
                return "tools entries must be objects"
            fn = tool.get("function")
            if fn is not None and not isinstance(fn, dict):
                return "tools entries must be objects"
            if fn is not None and "name" in fn and not isinstance(fn.get("name"), str):
                return "tool function name must be a string"
            if kind in ("anthropic", "count") and "function" not in tool and "name" in tool and not isinstance(tool.get("name"), str):
                return "tool function name must be a string"
    if kind == "chat":
        so = body.get("stream_options")
        if so is not None and not isinstance(so, dict):
            return "stream_options must be an object"
        return _msgs_err(body.get("messages"))
    if kind in ("anthropic", "count"):
        err = _msgs_err(body.get("messages") if body.get("messages") is not None else [],
                        allow_empty=(kind == "count"))
        if err:
            return err
        sys_v = body.get("system")
        if sys_v is not None and not isinstance(sys_v, (str, list)):
            return "system must be a string or list"
        if isinstance(sys_v, list):
            for b in sys_v:
                err = _block_err(b)
                if err:
                    return err
        return None
    # responses
    if body.get("instructions") is not None and not isinstance(body["instructions"], str):
        return "instructions must be a string"
    inp = body.get("input", "")
    if inp is not None and not isinstance(inp, (str, list)):
        return "`input` must be a string or list"
    if isinstance(inp, list):
        for item in inp:
            if isinstance(item, dict) and item.get("type") in (None, "message"):
                c = item.get("content")
                if isinstance(c, list):
                    for b in c:
                        err = _block_err(b)
                        if err:
                            return err
                elif c is not None and not isinstance(c, str):
                    return "content must be a string or list"
    return None


class ServerContext:
    def __init__(
        self,
        worker: EngineWorker,
        tokenizer: Any,
        model_id: str,
        default_reasoning_effort: str,
        default_max_tokens: int,
        backend_desc: str,
        max_seq: int = 65536,
        track: str = "auto",
        api_key: str = "",
        default_temp: Optional[float] = None,
        default_top_p: float = 0.95,
        default_top_k: int = 20,
        default_presence_penalty: float = 0.0,
        default_frequency_penalty: float = 0.0,
        default_repetition_penalty: float = 1.0,
        default_min_p: float = 0.0,
        thinking_budget: int = 0,
        thinking_budget_note: str = "",
        thinking_loop_guard: bool = False,
        thinking_loop_note: str = DEFAULT_THINK_LOOP_NOTE,
        thinking_answer_reserve: int = 0,
    ):
        self.worker = worker
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.default_reasoning_effort = default_reasoning_effort
        self.default_max_tokens = default_max_tokens
        self.backend_desc = backend_desc
        self.max_seq = max_seq
        self.vision_enabled = False
        self.track = track
        self.api_key = api_key
        self._temp_explicit = default_temp is not None
        if default_temp is not None:
            self.default_temp = max(0.0, float(default_temp))
        else:
            self.default_temp = 1.0 if getattr(worker, "sampling_enabled", False) else 0.0
        self.default_top_p = float(default_top_p)
        self.default_top_k = int(default_top_k)
        self.default_presence_penalty = float(default_presence_penalty)
        self.default_frequency_penalty = float(default_frequency_penalty)
        self.default_repetition_penalty = float(default_repetition_penalty)
        self.default_min_p = float(default_min_p)

        # Live telemetry state
        self.start_time = time.monotonic()
        self._stats_lock = threading.Lock()
        self.requests_total: int = 0
        self.active_requests: int = 0
        self.last_prompt_tokens: int = 0
        self.last_completion_tokens: int = 0
        self.last_prefill_tps: float = 0.0
        self.last_decode_tps: float = 0.0
        self.last_avg_accept: float = 1.0
        self.last_finish_reason: str = ""
        self._mem_cache_ts: float = 0.0
        self._mem_cache: Dict[str, Any] = {}

        # Resolve special token IDs dynamically from tokenizer (with verified Qwen4 fallbacks)
        def tok_id(tok_str: str, fallback: int) -> int:
            v = tokenizer.convert_tokens_to_ids(tok_str)
            return int(v) if isinstance(v, int) and v >= 0 else fallback

        self.id_im_end = tok_id("<|im_end|>", STOP_TOKEN_IM_END)
        self.id_eos = tok_id("<|endoftext|>", STOP_TOKEN_EOS)
        self.id_think_start = tok_id("<think>", TOK_THINK_START)
        self.id_think_end = tok_id("</think>", TOK_THINK_END)
        self.id_tc_start = tok_id("<tool_call>", TOK_TOOL_CALL_START)
        self.id_tc_end = tok_id("</tool_call>", TOK_TOOL_CALL_END)
        self.stop_ids = sorted({self.id_im_end, self.id_eos})

        # Thinking budget: 0 = off. The chat template renders an assistant turn as
        # `<think>` + reasoning + `</think>` + content with nothing in between, so a forced close is the
        # optional note (as the last words of the reasoning) followed by `</think>` alone.
        self.thinking_budget = max(0, int(thinking_budget))
        self.thinking_answer_reserve = max(0, int(thinking_answer_reserve))
        self.think_close_note_ids: List[int] = []
        if thinking_budget_note:
            self.think_close_note_ids = [int(x) for x in tokenizer.encode("\n\n" + thinking_budget_note, add_special_tokens=False)]
        self.thinking_loop_guard = bool(thinking_loop_guard)
        self.think_loop_note_ids: List[int] = []
        if thinking_loop_note:
            self.think_loop_note_ids = [int(x) for x in tokenizer.encode("\n\n" + thinking_loop_note, add_special_tokens=False)]

    def begin_request(self) -> None:
        with self._stats_lock:
            self.requests_total += 1
            self.active_requests += 1

    def end_request(
        self,
        prompt_tokens: int = 0,
        stats: Optional[Dict[str, Any]] = None,
        finish_reason: str = "",
    ) -> None:
        with self._stats_lock:
            self.active_requests = max(0, self.active_requests - 1)
            if stats is not None or finish_reason:
                self.last_prompt_tokens = int(prompt_tokens)
                if stats is not None:
                    self.last_completion_tokens = int(stats.get("completion_tokens", 0))
                    self.last_prefill_tps = float(stats.get("prefill_tps", 0.0))
                    self.last_decode_tps = float(stats.get("decode_tps", 0.0))
                    self.last_avg_accept = float(stats.get("avg_accept", 1.0))
                if finish_reason:
                    self.last_finish_reason = finish_reason

    def _get_gpu_memory_cached(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._stats_lock:
            if self._mem_cache_ts > 0.0 and (now - self._mem_cache_ts) < 2.0:
                return dict(self._mem_cache)
        mem = probe_gpu_memory()
        with self._stats_lock:
            self._mem_cache = mem
            self._mem_cache_ts = time.monotonic()
            return dict(self._mem_cache)

    def get_telemetry(self) -> Dict[str, Any]:
        mem = self._get_gpu_memory_cached()
        with self._stats_lock:
            snap = {
                "requests_total": self.requests_total,
                "active_requests": self.active_requests,
                "last_prompt_tokens": self.last_prompt_tokens,
                "last_completion_tokens": self.last_completion_tokens,
                "last_prefill_tps": round(self.last_prefill_tps, 2),
                "last_decode_tps": round(self.last_decode_tps, 2),
                "last_avg_accept": round(self.last_avg_accept, 2),
                "last_finish_reason": self.last_finish_reason,
            }
        return {
            "status": "ok",
            "service": "qwen4_fast",
            "model": self.model_id,
            "backend": self.backend_desc,
            "track": self.track,
            "max_seq": self.max_seq,
            "mode": getattr(self.worker, "default_mode", "hybrid"),
            "sampling_enabled": bool(getattr(self.worker, "sampling_enabled", False)),
            "default_temp": self.default_temp,
            "default_top_p": self.default_top_p,
            "default_top_k": self.default_top_k,
            "default_reasoning_effort": self.default_reasoning_effort,
            "pid": os.getpid(),
            "uptime_sec": round(time.monotonic() - self.start_time, 1),
            **snap,
            "vram_used_mb": mem.get("gpu_vram_used_mb"),
            "vram_total_mb": mem.get("gpu_vram_total_mb"),
            "gpu_vram_used_mb": mem.get("gpu_vram_used_mb"),
            "gpu_vram_total_mb": mem.get("gpu_vram_total_mb"),
            "gpu_name": mem.get("gpu_name", ""),
            "gpu_util_pct": mem.get("gpu_util_pct"),
            "gpu_temp_c": mem.get("gpu_temp_c"),
            "memory_type": mem.get("memory_type", ""),
        }

    def extract_mode(self, body: Dict[str, Any]) -> Optional[str]:
        raw = body.get("qwen4_mode") if body.get("qwen4_mode") is not None else body.get("mode")
        if isinstance(raw, str):
            m = raw.strip().lower()
            if m in VALID_DECODE_MODES:
                return m
        return None

    def extract_sampling(
        self,
        body: Dict[str, Any],
        starts_in_think: Optional[bool] = None,
    ) -> Tuple[float, float, int, Optional[int]]:
        vals = _sampling_values(body)  # raises ValueError for direct callers bypassing _validate_body
        if "temperature" in vals:
            temp_f = vals["temperature"]
        elif self._temp_explicit:
            temp_f = self.default_temp
        elif getattr(self.worker, "sampling_enabled", False):
            # Official Qwen4 defaults: Thinking Mode temp=1.0, Non-Thinking temp=0.7
            temp_f = 0.7 if starts_in_think is False else 1.0
        else:
            temp_f = 0.0
        top_p_f = vals.get("top_p", self.default_top_p)
        top_k_i = vals.get("top_k", self.default_top_k)
        return temp_f, top_p_f, top_k_i, vals.get("seed")

    def extract_sampling_penalties(self, body: Dict[str, Any]) -> Tuple[float, float, float, float]:
        vals = _sampling_values(body)
        return (
            vals.get("presence_penalty", self.default_presence_penalty),
            vals.get("frequency_penalty", self.default_frequency_penalty),
            vals.get("repetition_penalty", self.default_repetition_penalty),
            vals.get("min_p", self.default_min_p),
        )

    def extract_thinking_budget(
        self,
        body: Dict[str, Any],
        starts_in_think: bool,
    ) -> Optional[Tuple[int, float]]:
        """Thinking budget for this reply as (tokens, answer temperature), or None when no budget applies.

        First field present wins: `thinking_budget`, `thinking_token_budget`, `reasoning_budget_tokens`,
        `reasoning.max_tokens`, `chat_template_kwargs.thinking_budget`,
        `chat_template_kwargs.reasoning_budget_tokens`, Anthropic `thinking.budget_tokens`;
        else --thinking-budget.
        A value that is not a positive integer means no budget for this request.
        """
        if not starts_in_think:
            return None
        reasoning = body.get("reasoning")
        ctk = body.get("chat_template_kwargs")
        th = body.get("thinking")
        budget: Any = self.thinking_budget
        for raw in (
            body.get("thinking_budget"),
            body.get("thinking_token_budget"),
            body.get("reasoning_budget_tokens"),
            reasoning.get("max_tokens") if isinstance(reasoning, dict) else None,
            ctk.get("thinking_budget") if isinstance(ctk, dict) else None,
            ctk.get("reasoning_budget_tokens") if isinstance(ctk, dict) else None,
            th.get("budget_tokens") if isinstance(th, dict) else None,
        ):
            if raw is not None:
                budget = raw
                break
        if not isinstance(budget, int) or isinstance(budget, bool) or budget <= 0:
            return None
        # The answer after a forced close is not thinking: use the non-thinking default unless the request set one
        return budget, self.extract_sampling(body, starts_in_think=False)[0]

    def stream_reply(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        think_budget: Optional[Tuple[int, float]] = None,
        mode: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        seed: Optional[int] = None,
        img_lines: Optional[List[str]] = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
        starts_in_think: bool = False,
    ) -> Iterable[Tuple[str, Any]]:
        """`worker.stream_tokens` for one reply; with a thinking budget or loop guard, up to two generations."""
        pen_kw: Dict[str, Any] = {}
        if presence_penalty != 0.0 or frequency_penalty != 0.0 or repetition_penalty != 1.0 or min_p != 0.0:
            pen_kw = {
                "presence_penalty": presence_penalty,
                "frequency_penalty": frequency_penalty,
                "repetition_penalty": repetition_penalty,
                "min_p": min_p,
            }
        use_loop_guard = self.thinking_loop_guard and starts_in_think
        use_answer_reserve = (
            starts_in_think
            and think_budget is None
            and self.thinking_answer_reserve > 0
            and max_tokens > 64
        )
        if think_budget is None and not use_loop_guard and not use_answer_reserve:
            return self.worker.stream_tokens(
                prompt_ids, max_tokens, self.stop_ids,
                mode=mode, temperature=temperature, top_p=top_p, top_k=top_k, seed=seed,
                img_lines=img_lines,
                **pen_kw,
            )
        return self._stream_reply_budgeted(
            prompt_ids, max_tokens, think_budget, mode, temperature, top_p, top_k, seed,
            img_lines=img_lines, pen_kw=pen_kw, loop_guard=use_loop_guard,
            answer_reserve=use_answer_reserve,
        )

    def _stream_reply_budgeted(
        self,
        prompt_ids: List[int],
        max_tokens: int,
        think_budget: Optional[Tuple[int, float]],
        mode: Optional[str],
        temperature: float,
        top_p: float,
        top_k: int,
        seed: Optional[int],
        img_lines: Optional[List[str]] = None,
        pen_kw: Optional[Dict[str, Any]] = None,
        loop_guard: bool = False,
        answer_reserve: bool = False,
    ) -> Iterable[Tuple[str, Any]]:
        """
        Generate at most `budget` tokens first (or watch for repeating loops inside `<think>` when
        `loop_guard` is active). If that ends inside `<think>`, close the block and generate again
        over prompt + thinking + close, so the reply still ends in an answer or a tool call.
        At most one forced close per reply.
        """
        if think_budget is not None:
            budget, answer_temp = think_budget
        else:
            budget = 0
            answer_temp = (
                0.7 if (not self._temp_explicit and getattr(self.worker, "sampling_enabled", False) and temperature == 1.0)
                else temperature
            )
        # Room for the whole reply. Thinking never takes all of it when budgeted: the answer keeps
        # THINK_BUDGET_MIN_ANSWER_TOKENS, or half the room when the room is smaller than twice that.
        room = min(max_tokens, max(1, self.max_seq - len(prompt_ids) - CONTEXT_MARGIN_TOKENS))
        if budget > 0:
            max_new = max(1, min(budget, max(room - THINK_BUDGET_MIN_ANSWER_TOKENS, room // 2)))
        elif answer_reserve and room > 64:
            reserve = min(self.thinking_answer_reserve, max(64, room // 3))
            budget = max(1, room - reserve)
            max_new = budget
        else:
            max_new = room
        written: List[int] = []  # Exactly the tokens yielded so far; the next generation's prompt ends with them
        think_toks: List[int] = []
        phases: List[Tuple[int, Dict[str, Any]]] = []
        in_think = True
        in_tool = False
        stopped = False
        close_len = 0
        temp = temperature
        extra_pen = pen_kw or {}
        while True:
            n_new = 0
            loop_hit = False
            stats: Dict[str, Any] = {}
            gen = self.worker.stream_tokens(
                prompt_ids + written if written else prompt_ids, max_new, self.stop_ids,
                mode=mode, temperature=temp, top_p=top_p, top_k=top_k, seed=seed,
                # Each prefill consumes the queued media, including the thinking phase.
                img_lines=img_lines,
                **extra_pen,
            )
            try:
                for ev_type, payload in gen:
                    if ev_type == "done":
                        stats = payload
                        break
                    # A speculative burst must not carry the reply past max_new: drop what would
                    keep = payload[:max_new - n_new]
                    if not keep:
                        continue
                    for tid in keep:
                        if tid in self.stop_ids:
                            stopped = True
                        elif in_tool:
                            in_tool = tid != self.id_tc_end
                        elif tid == self.id_think_start:
                            in_think = True
                        elif tid == self.id_think_end:
                            in_think = False
                        elif tid == self.id_tc_start:
                            in_tool = True
                        elif in_think and loop_guard and not close_len:
                            think_toks.append(tid)
                    n_new += len(keep)
                    written.extend(keep)
                    yield ("tokens", keep)
                    if loop_guard and in_think and not close_len and not stopped:
                        if detect_thinking_loop(think_toks) > 0:
                            loop_hit = True
                            break
            finally:
                gen.close()  # Releases the engine lock (and drains a cancelled generation) before the next one
            phases.append((n_new, stats))
            left = room - len(written)
            if stopped or left <= 0 or (not loop_hit and (budget <= 0 or n_new < max_new)):
                break
            if in_think and not close_len and left > 1:
                # Budget reached or thinking loop detected mid-thought, with room for a close + answer.
                # Leave the note out when it would not leave the answer a token.
                note_ids = self.think_loop_note_ids if loop_hit else self.think_close_note_ids
                close_ids = (note_ids if left > len(note_ids) + 1 else []) + [self.id_think_end]
                close_len = len(close_ids)
                written.extend(close_ids)
                yield ("tokens", close_ids)
                in_think = False
                temp = answer_temp
            elif loop_hit:
                break
            max_new = max(1, room - len(written))
        if len(phases) == 1:
            yield ("done", phases[0][1])
            return
        # One reply: the first generation's prefill rate, every output token counted once
        dec_sec = sum(n / float(st.get("decode_tps") or 0.0) for n, st in phases if float(st.get("decode_tps") or 0.0) > 0.0)
        n_gen = max(1, sum(n for n, _ in phases))
        (n_first, st_first), (n_last, st_last) = phases[0], phases[-1]
        sys.stderr.write(
            f"[gen] thinking-budget think_budget_hit={1 if close_len else 0} budget={budget} room={room} "
            f"phase1={n_first} close={close_len} phase2={n_last} "
            f"phase2_prefill={float(st_last.get('prefill_tps', 0.0)):.0f} tok/s\n"
        )
        yield ("done", {
            "completion_tokens": len(written),
            "prefill_tps": float(st_first.get("prefill_tps", 0.0)),
            "decode_tps": (n_gen / dec_sec) if dec_sec > 0.0 else 0.0,
            "avg_accept": sum(n * float(st.get("avg_accept", 1.0)) for n, st in phases) / n_gen,
        })

    def image_pad_id(self) -> int:
        pid = getattr(self, "_img_pad_id", None)
        if pid is None:
            try:
                v = self.tokenizer.convert_tokens_to_ids(VISION_PAD_TOKEN)
                pid = int(v) if isinstance(v, int) else 248056
            except Exception:
                pid = 248056
            self._img_pad_id = pid
        return pid

    def encode_chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        body: Dict[str, Any],
    ) -> Tuple[List[int], bool]:
        """Encode OpenAI chat messages using Qwen4's exact Jinja template. Returns (ids, starts_in_think)."""
        norm_msgs = normalize_messages_for_qwen4(messages)
        ctk = body.get("chat_template_kwargs") or {}
        if not isinstance(ctk, dict):
            ctk = {}
        effort = body.get("reasoning_effort") or ctk.get("reasoning_effort")
        if not effort and isinstance(body.get("reasoning"), dict):
            effort = body["reasoning"].get("effort")
        if isinstance(effort, str):
            effort = {
                "none": "off",
                "off": "off",
                "minimal": "low",
                "low": "low",
                "medium": "high",
                "high": "high",
                "xhigh": "xhigh",
            }.get(effort.strip().lower(), effort.strip().lower())
        enable_thinking = ctk.get("enable_thinking")
        preserve_thinking = ctk.get("preserve_thinking")

        kwargs: Dict[str, Any] = {
            "add_generation_prompt": True,
            "tokenize": True,
        }
        if tools:
            kwargs["tools"] = tools
        if preserve_thinking is not None:
            kwargs["preserve_thinking"] = bool(preserve_thinking)

        if enable_thinking is False or effort == "off":
            kwargs["enable_thinking"] = False
            starts_in_think = False
        elif effort in ("xhigh", "high", "low"):
            kwargs["reasoning_effort"] = effort
            starts_in_think = True
        elif enable_thinking is True:
            kwargs["enable_thinking"] = True
            starts_in_think = True
        else:
            if self.default_reasoning_effort == "off":
                kwargs["enable_thinking"] = False
                starts_in_think = False
            else:
                kwargs["reasoning_effort"] = self.default_reasoning_effort
                starts_in_think = True

        encoded = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
        # Newer transformers may return BatchEncoding or dict with 'input_ids'
        if hasattr(encoded, "get") and "input_ids" in encoded:
            ids = encoded["input_ids"]
        elif isinstance(encoded, dict) and "input_ids" in encoded:
            ids = encoded["input_ids"]
        else:
            ids = encoded
        if isinstance(ids, list) and (not ids or type(ids[0]) is int):
            return ids, starts_in_think
        return [int(x) for x in ids], starts_in_think


class LightweightQwen4Tokenizer:
    """Zero-transformers fallback using only `tokenizers` + `jinja2`."""

    def __init__(self, tok_dir: Path):
        from tokenizers import Tokenizer
        import jinja2

        self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
        tpl_text = (tok_dir / "chat_template.jinja").read_text(encoding="utf-8")
        # Strip HF training-only {% generation %} markers for inference rendering
        tpl_text = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_text)
        env = jinja2.Environment(
            trim_blocks=False,
            lstrip_blocks=False,
            keep_trailing_newline=True,
        )
        env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
        env.filters["items"] = lambda d: d.items()
        def _raise(msg: str):
            raise ValueError(msg)
        env.globals["raise_exception"] = _raise
        self._tpl = env.from_string(tpl_text)
        # Incremental suffix BPE cache: <|im_end|> (STOP_TOKEN_IM_END) is a special added
        # token so HF `tokenizers` splits strictly around it before BPE; reusing cached
        # prefix IDs up to the deepest matching <|im_end|> boundary is 100% bit-exact.
        self._im_end_id = self.convert_tokens_to_ids("<|im_end|>")
        self._cache_lock = threading.Lock()
        self._cache_rendered = ""
        self._cache_ids: List[int] = []
        self._cache_bounds: List[Tuple[int, int]] = []  # (char_end, tok_end) after <|im_end|>

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        tid = self._tok.token_to_id(tok_str)
        return int(tid) if tid is not None else -1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        ids = self._tok.encode(text, add_special_tokens=add_special_tokens).ids
        return ids if (isinstance(ids, list) and (not ids or type(ids[0]) is int)) else [int(x) for x in ids]

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def _encode_with_im_end_cache(self, rendered: str) -> List[int]:
        im_end = self._im_end_id
        with self._cache_lock:
            prev_str = self._cache_rendered
            prev_ids = self._cache_ids
            prev_bounds = self._cache_bounds

        if rendered == prev_str and prev_ids:
            return list(prev_ids)

        match_char = 0
        match_tok = 0
        kept_bounds: List[Tuple[int, int]] = []
        if im_end >= 0 and prev_bounds:
            rlen = len(rendered)
            for idx in range(len(prev_bounds) - 1, -1, -1):
                c_end, t_end = prev_bounds[idx]
                if c_end <= rlen and rendered[c_end - 1] == prev_str[c_end - 1] and rendered[:c_end] == prev_str[:c_end]:
                    match_char = c_end
                    match_tok = t_end
                    kept_bounds = prev_bounds[: idx + 1]
                    break

        if match_char > 0:
            suffix = rendered[match_char:]
            enc = self._tok.encode(suffix, add_special_tokens=False)
            suf_ids = list(enc.ids)
            full_ids = prev_ids[:match_tok] + suf_ids
            new_bounds = list(kept_bounds)
            offsets = getattr(enc, "offsets", None)
            if im_end >= 0 and offsets and len(offsets) == len(suf_ids):
                for i, tid in enumerate(suf_ids):
                    if tid == im_end:
                        off_end = offsets[i][1]
                        if off_end > 0:
                            new_bounds.append((match_char + off_end, match_tok + i + 1))
        else:
            enc = self._tok.encode(rendered, add_special_tokens=False)
            full_ids = list(enc.ids)
            new_bounds = []
            offsets = getattr(enc, "offsets", None)
            if im_end >= 0 and offsets and len(offsets) == len(full_ids):
                for i, tid in enumerate(full_ids):
                    if tid == im_end:
                        off_end = offsets[i][1]
                        if off_end > 0:
                            new_bounds.append((off_end, i + 1))

        with self._cache_lock:
            self._cache_rendered = rendered
            self._cache_ids = full_ids
            self._cache_bounds = new_bounds
        return list(full_ids)

    def apply_chat_template(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        tokenize: bool = True,
        enable_thinking: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        preserve_thinking: Optional[bool] = None,
        **_extra: Any,
    ) -> Any:
        tpl_kwargs: Dict[str, Any] = dict(
            messages=messages,
            tools=tools or [],
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        if preserve_thinking is not None:
            tpl_kwargs["preserve_thinking"] = preserve_thinking
        rendered = self._tpl.render(**tpl_kwargs)
        if not tokenize:
            return rendered
        return self._encode_with_im_end_cache(rendered)


def load_qwen4_tokenizer(tok_dir: Path) -> Any:
    if (tok_dir / "tokenizer.json").is_file() and (tok_dir / "chat_template.jinja").is_file():
        try:
            return LightweightQwen4Tokenizer(tok_dir)
        except Exception:
            pass
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(tok_dir), trust_remote_code=False)
    except ImportError:
        return LightweightQwen4Tokenizer(tok_dir)



# ---------------------------------------------------------------------------
# Optional web search (POST /v1/search) — Python stdlib only, opt-in from the UI.
# The query is sent to DuckDuckGo's HTML endpoint only when the user explicitly
# toggles Web Search on in the chat UI. No cookies, no API keys, no tracking params.
# ---------------------------------------------------------------------------

SEARCH_ENDPOINTS = (
    "https://html.duckduckgo.com/html/",
    "https://lite.duckduckgo.com/lite/",
)
SEARCH_TIMEOUT_SEC = 8.0
SEARCH_MAX_QUERY_CHARS = 500
SEARCH_MAX_RESULTS = 10
SEARCH_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) qwen4_fast-local-search/1.0"


def _ddg_unwrap_url(href: str) -> str:
    """Resolve DuckDuckGo redirect links (//duckduckgo.com/l/?uddg=...) to the real target URL."""
    href = (href or "").strip()
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    elif href.startswith("/"):
        href = "https://duckduckgo.com" + href
    try:
        u = urllib.parse.urlparse(href)
    except ValueError:
        return ""
    if u.hostname and u.hostname.endswith("duckduckgo.com") and u.path.startswith("/l/"):
        target = urllib.parse.parse_qs(u.query).get("uddg", [""])[0]
        href = target or ""
        try:
            u = urllib.parse.urlparse(href)
        except ValueError:
            return ""
    if u.scheme not in ("http", "https") or not u.hostname:
        return ""
    if u.hostname.endswith("duckduckgo.com") and ("y.js" in u.path or "ad_domain" in u.query):
        return ""  # sponsored result
    return href


class _DDGResultParser(HTMLParser):
    """Extract (title, url, snippet) from DuckDuckGo HTML *or* Lite result pages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: List[Dict[str, str]] = []
        self._cur: Optional[Dict[str, str]] = None
        self._capture: Optional[str] = None  # "title" | "snippet"
        self._capture_tag = ""
        self._depth = 0
        self._buf: List[str] = []

    @staticmethod
    def _classes(attrs: List[Tuple[str, Optional[str]]]) -> List[str]:
        for k, v in attrs:
            if k == "class" and v:
                return v.split()
        return []

    def _start_capture(self, kind: str, tag: str) -> None:
        self._capture = kind
        self._capture_tag = tag
        self._depth = 1
        self._buf = []

    def _end_capture(self) -> None:
        text = re.sub(r"\s+", " ", "".join(self._buf)).strip()
        if self._cur is not None and self._capture:
            if self._capture == "title":
                self._cur["title"] = text
            elif not self._cur.get("snippet"):
                self._cur["snippet"] = text
        self._capture = None
        self._buf = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if self._capture:
            if tag == self._capture_tag:
                self._depth += 1
            return
        cls = self._classes(attrs)
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            href = dict(attrs).get("href") or ""
            url = _ddg_unwrap_url(href)
            if url:
                self._flush()
                self._cur = {"title": "", "url": url, "snippet": ""}
                self._start_capture("title", tag)
            return
        if self._cur is not None and ("result__snippet" in cls or "result-snippet" in cls):
            self._start_capture("snippet", tag)

    def handle_endtag(self, tag: str) -> None:
        if self._capture and tag == self._capture_tag:
            self._depth -= 1
            if self._depth <= 0:
                self._end_capture()

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._buf.append(data)

    def _flush(self) -> None:
        if self._cur and self._cur.get("url") and self._cur.get("title"):
            if all(r["url"] != self._cur["url"] for r in self.results):
                self.results.append(self._cur)
        self._cur = None

    def close(self) -> None:
        super().close()
        if self._capture:
            self._end_capture()
        self._flush()


def parse_ddg_results(html_text: str, max_results: int = 5) -> List[Dict[str, str]]:
    parser = _DDGResultParser()
    try:
        parser.feed(html_text)
        parser.close()
    except Exception:
        pass
    out: List[Dict[str, str]] = []
    for r in parser.results:
        out.append({
            "title": r["title"][:300],
            "url": r["url"][:2000],
            "snippet": (r.get("snippet") or "")[:600],
        })
        if len(out) >= max_results:
            break
    return out


def web_search_ddg(query: str, max_results: int = 5, timeout: float = SEARCH_TIMEOUT_SEC) -> Dict[str, Any]:
    """Query DuckDuckGo HTML (falling back to Lite). Never raises; returns {query, results[, error]}."""
    query = re.sub(r"\s+", " ", query or "").strip()[:SEARCH_MAX_QUERY_CHARS]
    max_results = max(1, min(SEARCH_MAX_RESULTS, int(max_results or 5)))
    if not query:
        return {"query": "", "results": [], "error": "empty query"}
    last_err = ""
    deadline = time.monotonic() + timeout
    for endpoint in SEARCH_ENDPOINTS:
        remaining = deadline - time.monotonic()
        if remaining <= 0.5:
            break
        data = urllib.parse.urlencode({"q": query, "kl": "wt-wt"}).encode("utf-8")
        req = urllib.request.Request(endpoint, data=data, method="POST", headers={
            "User-Agent": SEARCH_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.8",
            "Content-Type": "application/x-www-form-urlencoded",
        })
        try:
            with urllib.request.urlopen(req, timeout=remaining) as resp:
                raw = resp.read(2_000_000)
                charset = resp.headers.get_content_charset() or "utf-8"
            results = parse_ddg_results(raw.decode(charset, errors="replace"), max_results)
            if results:
                return {"query": query, "results": results}
            last_err = "no results"
        except urllib.error.HTTPError as e:
            last_err = f"search provider returned HTTP {e.code}"
        except (urllib.error.URLError, OSError, ValueError) as e:
            reason = getattr(e, "reason", e)
            last_err = f"search unavailable (offline?): {reason}"
    return {"query": query, "results": [], "error": last_err or "search timed out"}


def is_loopback_ip(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def make_handler(ctx: ServerContext):
    model_ids = tuple(dict.fromkeys((ctx.model_id, LEGACY_MODEL_ID)))

    def _extra_reply_kw(body: Dict[str, Any], starts_in_think: bool) -> Dict[str, Any]:
        kw: Dict[str, Any] = {}
        if isinstance(ctx, ServerContext):
            pres, freq, rep, min_p = ctx.extract_sampling_penalties(body)
            if pres != 0.0 or freq != 0.0 or rep != 1.0 or min_p != 0.0:
                kw["presence_penalty"] = pres
                kw["frequency_penalty"] = freq
                kw["repetition_penalty"] = rep
                kw["min_p"] = min_p
            if ctx.thinking_loop_guard and starts_in_think:
                kw["starts_in_think"] = True
        return kw

    class OpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True  # avoid up to 40 ms TCP Delayed-ACK stall on streaming SSE chunks

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def _is_allowed_origin(self, origin: str) -> bool:
            if not origin:
                return True
            try:
                from urllib.parse import urlparse
                u = urlparse(origin)
                if u.scheme not in ("http", "https") or not u.hostname:
                    return False
                host_hdr = (self.headers.get("Host") or "").strip().lower()
                origin_host = (u.netloc or "").strip().lower()
                if host_hdr and origin_host == host_hdr:
                    return True
                if u.hostname.lower() in ("127.0.0.1", "localhost", "::1"):
                    return True
                extra = os.environ.get("QWEN4_CORS_ORIGINS", "")
                if extra:
                    allowed = {x.strip().rstrip("/") for x in extra.split(",") if x.strip()}
                    if origin.rstrip("/") in allowed:
                        return True
            except Exception:
                return False
            return False

        def _send_cors(self) -> None:
            origin = (self.headers.get("Origin") or "").strip()
            if origin and self._is_allowed_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header(
                "Access-Control-Allow-Headers",
                "Authorization, Content-Type, X-Requested-With, x-api-key, anthropic-version",
            )

        def setup(self) -> None:
            super().setup()
            self._stream_write_timeout_armed = False
            try:
                # Idle keep-alive connections must not pin a thread forever either.
                self.connection.settimeout(CLIENT_IDLE_READ_TIMEOUT_S)
            except OSError:
                pass

        def _peer_closed(self) -> bool:
            """True when the client already sent FIN/RST (closed tab, dropped network, …)."""
            conn = getattr(self, "connection", None)
            if conn is None:
                return False
            try:
                readable, _, _ = select.select([conn], [], [], 0)
                if not readable:
                    return False
                return conn.recv(1, socket.MSG_PEEK) == b""
            except (BlockingIOError, InterruptedError, TypeError, ValueError):
                return False
            except OSError:
                return True

        def _arm_stream_write_timeout(self) -> None:
            """A reader that stalls without closing must not block the engine lock forever."""
            if self._stream_write_timeout_armed:
                return
            self._stream_write_timeout_armed = True
            try:
                self.connection.settimeout(CLIENT_WRITE_TIMEOUT_S)
            except OSError:
                pass

        def _is_loopback(self) -> bool:
            ip = (self.client_address[0] if self.client_address else "") or ""
            return is_loopback_ip(ip)

        def _has_valid_key(self) -> bool:
            auth = self.headers.get("Authorization", "")
            xkey = self.headers.get("x-api-key", "")
            return bool(ctx.api_key.strip() and (auth == f"Bearer {ctx.api_key}" or xkey == ctx.api_key))

        def _check_auth(self) -> bool:
            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                self._send_json(403, {"error": {"message": "Origin not allowed", "type": "forbidden_error"}})
                return False
            if self._is_loopback():
                return True
            if self._has_valid_key():
                return True
            self._send_json(401, {"error": {"message": "Unauthorized — include Authorization: Bearer <token>", "type": "authentication_error"}})
            return False

        def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self._send_cors()
                # A rejected request may leave an unread body on the
                # connection (see do_POST / _bodyless_ok; the socket itself
                # is closed via close_connection there).
                if code >= 400:
                    self.send_header("Connection", "close")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except OSError:
                # BrokenPipe / ConnectionReset / socket.timeout — the client is gone.
                pass

        def _content_length(self) -> Optional[int]:
            """Single unambiguous Content-Length, else None. headers.get()
            returns only the first value, so conflicting duplicates (or a
            comma-joined list) would smuggle a second framing past us."""
            raws = self.headers.get_all("Content-Length") or []
            if not raws:
                return 0
            vals: List[str] = []
            for raw in raws:
                vals.extend(v.strip() for v in raw.split(","))
            # ASCII decimal digits only: int() alone accepts signs and
            # underscores, and empty comma members must not be ignored.
            if any(not v or not all("0" <= c <= "9" for c in v) for v in vals):
                return None
            if len(set(vals)) > 1:
                return None
            try:
                return int(vals[0])
            except ValueError:
                return None

        def _framing_reject(self, message: str) -> bool:
            """Reject (and close) a request whose body framing we do not
            decode: any Transfer-Encoding, or an invalid/duplicate/
            disagreeing Content-Length. Returns True when rejected."""
            if self.headers.get_all("Transfer-Encoding") or self._content_length() is None:
                self.close_connection = True
                self._send_json(400, {"error": {"message": message, "type": "invalid_request_error"}})
                return True
            return False

        def _bodyless_ok(self) -> bool:
            """GET/OPTIONS carry no body here. Reject (and close) anything
            that declares a body or uses an unsupported Transfer-Encoding, so
            bytes left on the socket can never be reparsed as the next
            request. A declared zero body keeps the connection."""
            if self._framing_reject("Request bodies are not supported on this method"):
                return False
            if (self._content_length() or 0) != 0:
                self.close_connection = True
                self._send_json(400, {"error": {"message": "Request bodies are not supported on this method",
                                                 "type": "invalid_request_error"}})
                return False
            return True

        def do_OPTIONS(self) -> None:
            if not self._bodyless_ok():
                return
            origin = (self.headers.get("Origin") or "").strip()
            if origin and not self._is_allowed_origin(origin):
                self.send_response(403)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(204)
            self._send_cors()
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _handle_show(self) -> None:
            if not self._check_auth():
                return
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                if clen < 0 or clen > SHOW_MAX_BODY_BYTES:
                    raise ValueError("body too large")
                body = json.loads(self.rfile.read(clen).decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                name = body.get("model", body.get("name"))
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("expected a model name")
            except (ValueError, RecursionError) as e:
                self._send_json(400, {"error": f"Invalid request: {e}"})
                return
            name = name.strip()
            if name not in model_ids and name.removesuffix(":latest") not in model_ids:
                self._send_json(404, {"error": f"model '{name}' not found"})
                return
            self._send_json(200, {
                "parameters": f"num_ctx {ctx.max_seq}",
                "capabilities": ["completion", "tools", "thinking"] + (["vision"] if ctx.vision_enabled else []),
            })

        def do_GET(self) -> None:
            if not self._bodyless_ok():
                return
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                ui_path = Path(__file__).resolve().parent / "chat_ui.html"
                if ui_path.exists():
                    raw = ui_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
            if path == "/manifest.webmanifest":
                self._send_json(200, {
                    "name": "qwen4_fast Local Chat",
                    "short_name": "qwen4_fast",
                    "start_url": "/",
                    "display": "standalone",
                    "background_color": "#0a0a0b",
                    "theme_color": "#0a0a0b",
                })
                return
            if path in ("/health", "/v1/health"):
                payload: Dict[str, Any] = {"status": "ok", "service": "qwen4_fast"}
                # Full detail only for loopback or a valid key; remote clients
                # without a key get bare liveness (no pid/backend/model info).
                origin = (self.headers.get("Origin") or "").strip()
                if not (origin and not self._is_allowed_origin(origin)):
                    if self._is_loopback() or self._has_valid_key():
                        vision_on = bool(getattr(ctx, "vision_enabled", False))
                        payload.update({
                            "model": ctx.model_id,
                            "max_seq": ctx.max_seq,
                            "track": ctx.track,
                            "backend": ctx.backend_desc,
                            "mode": getattr(ctx.worker, "default_mode", "hybrid"),
                            "sampling_enabled": bool(getattr(ctx.worker, "sampling_enabled", False)),
                            "vision": vision_on,
                            "features": ["search"] + (["vision"] if vision_on else []),
                            "pid": os.getpid(),
                        })
                self._send_json(200, payload)
                return
            if path in ("/v1/telemetry", "/telemetry", "/metrics.json"):
                if not self._check_auth():
                    return
                self._send_json(200, ctx.get_telemetry())
                return
            if path in ("/v1/models", "/models", "/api/v1/models", "/api/tags", "/props", "/v1/props", "/version"):
                if not self._check_auth():
                    return
                if path in ("/v1/models", "/models"):
                    now = int(time.time())
                    self._send_json(200, {"object": "list", "data": [{
                        "id": mid, "object": "model", "created": now, "owned_by": "qwen4_fast",
                        "context_length": ctx.max_seq, "max_model_len": ctx.max_seq,
                    } for mid in model_ids]})
                elif path == "/api/v1/models":
                    # Hermes reads the loaded instance's runtime window, not the training limit.
                    caps = {"vision": ctx.vision_enabled, "trained_for_tool_use": True}
                    if ctx.default_reasoning_effort != "xhigh":  # outside LM Studio's effort enum
                        caps["reasoning"] = {
                            "allowed_options": ["off", "low", "high"],
                            "default": ctx.default_reasoning_effort,
                        }
                    self._send_json(200, {"models": [{
                        "key": mid, "display_name": mid, "type": "llm",
                        "loaded_instances": [{"id": ctx.model_id, "config": {"context_length": ctx.max_seq}}],
                        "capabilities": caps,
                        "qwen4_fast": {"reasoning": {
                            "allowed_options": REASONING_EFFORTS,
                            "default": ctx.default_reasoning_effort,
                        }},
                    } for mid in model_ids]})
                elif path == "/api/tags":
                    self._send_json(200, {"models": [{"name": mid, "model": mid} for mid in model_ids]})
                elif path in ("/props", "/v1/props"):
                    self._send_json(200, {
                        "default_generation_settings": {"n_ctx": ctx.max_seq},
                        "model_alias": ctx.model_id,
                        "modalities": {"vision": ctx.vision_enabled},
                    })
                else:
                    self._send_json(200, {"version": "qwen4_fast (unversioned)"})
                return
            self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/v1/search", "/search"):
                self._handle_search()
                return
            if path == "/api/show":
                self._handle_show()
                return
            if path not in (
                "/v1/chat/completions", "/chat/completions",
                "/v1/messages", "/messages",
                "/v1/messages/count_tokens", "/messages/count_tokens",
                "/v1/responses", "/responses",
            ):
                self._send_json(404, {"error": {"message": f"Not found: {path}", "type": "invalid_request_error"}})
                return
            # Reject unsupported/ambiguous framing before auth and before any
            # read: Transfer-Encoding is never decoded here, and disagreeing
            # duplicate Content-Lengths cannot be trusted. The unread body
            # must not be reparsed as the next request, so the socket closes
            # (close_connection actually closes; Connection: close alone not).
            if self._framing_reject("Invalid or unsupported request framing"):
                return
            if not self._check_auth():
                return

            clen = self._content_length() or 0
            if clen > GEN_MAX_BODY_BYTES:
                self.close_connection = True
                self._send_json(413, {"error": {"message": "Request body too large", "type": "invalid_request_error"}})
                return
            try:
                raw_body = self.rfile.read(clen)
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})
                return

            kind = ("count" if path in ("/v1/messages/count_tokens", "/messages/count_tokens")
                    else "anthropic" if path in ("/v1/messages", "/messages")
                    else "responses" if path in ("/v1/responses", "/responses") else "chat")
            err = _validate_body(body, kind)
            if err:
                # Anthropic shape for its endpoints, OpenAI shape otherwise.
                payload = ({"type": "error", "error": {"type": "invalid_request_error", "message": err}}
                           if kind in ("anthropic", "count")
                           else {"error": {"message": err, "type": "invalid_request_error"}})
                self._send_json(400, payload)
                return

            if path in ("/v1/messages/count_tokens", "/messages/count_tokens"):
                self._handle_anthropic_count_tokens(body)
                return
            if path in ("/v1/messages", "/messages"):
                self._handle_anthropic_messages(body)
                return
            if path in ("/v1/responses", "/responses"):
                self._handle_openai_responses(body)
                return

            messages = body["messages"]  # shape already validated in do_POST
            model_name = body.get("model") or ctx.model_id
            tools = body.get("tools")
            stream = bool(body.get("stream", False))
            include_usage = bool((body.get("stream_options") or {}).get("include_usage", False))
            max_tokens = _max_tokens(body, "chat", ctx.default_max_tokens)

            raw_stops = body.get("stop")
            stop_strings: List[str] = []
            if isinstance(raw_stops, str) and raw_stops:
                stop_strings = [raw_stops]
            elif isinstance(raw_stops, list):
                stop_strings = [s for s in raw_stops if isinstance(s, str) and s]

            # strip media from history: only the LAST user message keeps its media.
            # Re-sending a video in every request re-uploads/re-decodes/re-encodes
            # it (tens of seconds per turn) and buries the new image under thousands
            # of stale vision pads (the model then confabulates "no image").
            _MEDIA_TYPES = ("image_url", "video", "video_url", "input_image", "image")
            if isinstance(messages, list) and messages:
                last_user = -1
                for i, m in enumerate(messages):
                    if isinstance(m, dict) and m.get("role") == "user":
                        last_user = i
                for i, m in enumerate(messages):
                    if i == last_user or not isinstance(m, dict):
                        continue
                    c = m.get("content")
                    if isinstance(c, list) and any(isinstance(p, dict) and p.get("type") in _MEDIA_TYPES for p in c):
                        m["content"] = [
                            p if not (isinstance(p, dict) and p.get("type") in _MEDIA_TYPES)
                            else {"type": "text", "text": "[media omitted from history]"}
                            for p in c
                        ]

            # media in content order (images and videos interleaved). The template
            # renders one <|image_pad|> per image part; video parts are replaced by
            # dummy image parts so their pads anchor at the original content position.
            media = _walk_media_parts(messages)
            enc_messages = _replace_video_parts(messages) if any(k == "vid" for k, _ in media) else messages
            try:
                prompt_ids, starts_in_think = ctx.encode_chat(enc_messages, tools, body)
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Chat template encoding failed: {e}", "type": "invalid_request_error"}})
                return

            pad_id = ctx.image_pad_id()
            lines = []
            if media:
                prompt_ids, lines, media_err = _expand_media_pads(prompt_ids, media, pad_id, ctx.tokenizer)
                if media_err:
                    self._send_json(400, {"error": {"message": media_err, "type": "invalid_request_error"}})
                    return
            # (lines are passed per-request to stream_tokens; no shared state)

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())
            prompt_tok_count = len(prompt_ids)
            if prompt_tok_count >= ctx.max_seq - 16:
                self._send_json(400, {
                    "error": {
                        "message": f"This model's maximum context length is {ctx.max_seq} tokens. However, your messages resulted in {prompt_tok_count} tokens.",
                        "type": "invalid_request_error",
                        "param": "messages",
                        "code": "context_length_exceeded",
                    }
                })
                return

            max_tokens = min(max_tokens, max(1, ctx.max_seq - prompt_tok_count - 16))
            sampling = ctx.extract_sampling(body, starts_in_think=starts_in_think)
            think_budget = ctx.extract_thinking_budget(body, starts_in_think)
            req_mode = ctx.extract_mode(body)
            extra_kw = _extra_reply_kw(body, starts_in_think)
            if stream:
                self._handle_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings, include_usage,
                    sampling=sampling,
                    req_mode=req_mode,
                    think_budget=think_budget,
                    img_lines=lines,
                    extra_reply_kw=extra_kw,
                )
            else:
                self._handle_non_stream(
                    req_id, created, model_name, prompt_ids, prompt_tok_count,
                    max_tokens, starts_in_think, tools, stop_strings,
                    sampling=sampling,
                    req_mode=req_mode,
                    think_budget=think_budget,
                    img_lines=lines,
                    extra_reply_kw=extra_kw,
                )

        def _handle_search(self) -> None:
            """POST /v1/search {"query": str, "max_results": int} -> {"query", "results": [{title,url,snippet}]}."""
            if self._framing_reject("Invalid or unsupported request framing"):
                return
            if not self._check_auth():
                return
            try:
                clen = self._content_length() or 0
                if clen > 64 * 1024:
                    self.close_connection = True
                    self._send_json(413, {"error": {"message": "Request body too large", "type": "invalid_request_error"}})
                    return
                body = json.loads(self.rfile.read(clen).decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
            except Exception as e:
                self._send_json(400, {"error": {"message": f"Invalid JSON body: {e}", "type": "invalid_request_error"}})
                return
            query = body.get("query")
            if not isinstance(query, str) or not query.strip():
                self._send_json(400, {"error": {"message": "`query` must be a non-empty string", "type": "invalid_request_error"}})
                return
            try:
                max_results = int(body.get("max_results", 5))
            except (TypeError, ValueError):
                max_results = 5
            result = web_search_ddg(query, max_results=max_results)
            sys.stderr.write(f"[search] results={len(result.get('results', []))}"
                             f"{' error=' + result['error'] if result.get('error') else ''}\n")
            self._send_json(200, result)

        def _send_sse_event(self, event_name: str, obj: Dict[str, Any]) -> bool:
            if self._peer_closed():
                return False
            chunk = f"event: {event_name}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self._arm_stream_write_timeout()
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except OSError:
                # BrokenPipe / ConnectionReset / socket.timeout — the client is gone.
                self.close_connection = True
                return False

        def _handle_anthropic_count_tokens(self, body: Dict[str, Any]) -> None:
            """Native Anthropic POST /v1/messages/count_tokens for Claude Code."""
            oa_msgs, oa_tools, fake_oa_body = anthropic_to_openai(body)
            if not oa_msgs:
                self._send_json(200, {"input_tokens": 0})
                return
            try:
                ids, _ = ctx.encode_chat(oa_msgs, oa_tools, fake_oa_body)
                self._send_json(200, {"input_tokens": len(ids)})
            except Exception:
                approx = sum(len(str(m.get("content", ""))) for m in oa_msgs) // 4
                self._send_json(200, {"input_tokens": max(1, approx)})

        def _handle_anthropic_messages(self, body: Dict[str, Any]) -> None:
            """Native Anthropic /v1/messages endpoint for official Claude Code (`claude`)."""
            stop_seqs = body.get("stop_sequences", [])
            if not isinstance(stop_seqs, list) or any(not isinstance(s, str) or not s for s in stop_seqs):
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "stop_sequences must be a list of non-empty strings"}})
                return

            oa_msgs, oa_tools, fake_oa_body = anthropic_to_openai(body, keep_media=True)  # shape validated in do_POST via _validate_body

            model_name = body.get("model") or ctx.model_id
            stream = bool(body.get("stream", False))
            max_tokens = _max_tokens(body, "anthropic", ctx.default_max_tokens)
            max_tokens = min(max_tokens, max(1, ctx.max_seq))  # bound runaway lengths; handlers also clamp by context below

            # strip media from history: only the LAST user message keeps its media.
            _strip_history_media(oa_msgs)
            # media in content order (images and videos interleaved). The template
            # renders one <|image_pad|> per image part; video parts are replaced by
            # dummy image parts so their pads anchor at the original content position.
            media = _walk_media_parts(oa_msgs)
            enc_msgs = _replace_video_parts(oa_msgs) if any(k == "vid" for k, _ in media) else oa_msgs
            try:
                prompt_ids, starts_in_think = ctx.encode_chat(enc_msgs, oa_tools, fake_oa_body)
            except Exception as e:
                self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
                return

            pad_id = ctx.image_pad_id()
            lines: List[str] = []
            if media:
                prompt_ids, lines, media_err = _expand_media_pads(prompt_ids, media, pad_id, ctx.tokenizer)
                if media_err:
                    self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": media_err}})
                    return

            msg_id = f"msg_{uuid.uuid4().hex[:24]}"
            in_toks = len(prompt_ids)
            if in_toks >= ctx.max_seq - 16:
                self._send_json(400, {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "code": "context_length_exceeded",
                        "message": f"This model's maximum context length is {ctx.max_seq} tokens. However, your messages resulted in {in_toks} tokens.",
                    },
                })
                return

            s_temp, s_top_p, s_top_k, s_seed = ctx.extract_sampling(body, starts_in_think=starts_in_think)
            think_budget = ctx.extract_thinking_budget(body, starts_in_think)
            req_mode = ctx.extract_mode(body)
            extra_kw = _extra_reply_kw(body, starts_in_think)

            stop_filter_sync = StopSequenceFilter(stop_seqs)
            if not stream:
                in_think = starts_in_think
                in_tool = False
                think_parts: List[str] = []
                txt_parts: List[str] = []
                tool_blocks: List[List[int]] = []
                cur_tool: List[int] = []
                hit_eos = False
                consumed = 0
                stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
                stop_reason = ""
                ended = False
                just_left_think = False
                think_dec = IncrementalDecoder(ctx.tokenizer)
                content_dec = IncrementalDecoder(ctx.tokenizer)
                ctx.begin_request()
                gen = None
                try:
                    try:
                        gen = ctx.stream_reply(
                            prompt_ids, max_tokens, think_budget,
                            mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                            img_lines=lines,
                            **extra_kw,
                        )
                        for ev_type, payload in gen:
                            if ev_type == "done":
                                stats = payload
                                break
                            for tid in payload:
                                consumed += 1
                                if tid in ctx.stop_ids:
                                    hit_eos = True
                                    continue
                                if in_tool:
                                    if tid == ctx.id_tc_end:
                                        tool_blocks.append(list(cur_tool)); cur_tool.clear(); in_tool = False
                                    else:
                                        cur_tool.append(tid)
                                    continue
                                if tid == ctx.id_think_start:
                                    if not in_think:
                                        rem = stop_filter_sync.feed(content_dec.flush(), final=True)
                                        if rem:
                                            txt_parts.append(rem)
                                        content_dec.reset()
                                        if stop_filter_sync.matched is not None:
                                            break
                                    in_think = True; continue
                                if tid == ctx.id_think_end and in_think:
                                    rem = think_dec.flush()
                                    if rem:
                                        think_parts.append(rem)
                                    think_dec.reset(); in_think = False; just_left_think = True; continue
                                if tid == ctx.id_tc_start:
                                    rem = stop_filter_sync.feed(content_dec.flush(), final=True)
                                    if rem:
                                        txt_parts.append(rem)
                                    content_dec.reset()
                                    if stop_filter_sync.matched is not None:
                                        break
                                    in_tool = True; cur_tool.clear(); continue
                                if in_think:
                                    piece = think_dec.push(tid)
                                    if piece:
                                        think_parts.append(piece)
                                else:
                                    piece = content_dec.push(tid)
                                    if just_left_think and piece:
                                        piece = piece.lstrip("\n")
                                        if piece:
                                            just_left_think = False
                                    piece = stop_filter_sync.feed(piece) if piece else ""
                                    if piece:
                                        txt_parts.append(piece)
                                    if stop_filter_sync.matched is not None:
                                        break
                            if stop_filter_sync.matched is not None:
                                break
                    except ValueError as e:
                        self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    except Exception as e:
                        self._send_json(500, {"type": "error", "error": {"type": "api_error", "message": str(e)}})
                        return
                    finally:
                        _close_generator(gen)
                    if stop_filter_sync.matched is None:
                        if cur_tool:
                            tool_blocks.append(list(cur_tool))
                        if in_think:
                            rem = think_dec.flush()
                            if rem:
                                think_parts.append(rem)
                            think_dec.reset()
                        elif not in_tool:
                            rem = stop_filter_sync.feed(content_dec.flush(), final=True)
                            if rem:
                                txt_parts.append(rem)
                    txt = "".join(txt_parts)
                    thinking_text = "".join(think_parts)
                    blocks: List[Dict[str, Any]] = []
                    if thinking_text:
                        blocks.append({"type": "thinking", "thinking": thinking_text})
                    if txt:
                        blocks.append({"type": "text", "text": txt})
                    has_tools = False
                    for tb in tool_blocks:
                        parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tb, skip_special_tokens=False), oa_tools)
                        if parsed:
                            has_tools = True
                            try:
                                arg_obj = json.loads(parsed["function"]["arguments"])
                            except Exception:
                                arg_obj = {}
                            blocks.append({"type": "tool_use", "id": parsed["id"], "name": parsed["function"]["name"], "input": arg_obj})
                    if not blocks:
                        blocks.append({"type": "text", "text": ""})
                    if stop_filter_sync.matched is not None:
                        out_toks = consumed
                        stats = {**stats, "completion_tokens": consumed}
                    else:
                        out_toks = stats.get("completion_tokens", 0)
                    if stop_filter_sync.matched is not None:
                        stop_reason = "stop_sequence"
                    elif has_tools:
                        stop_reason = "tool_use"
                    else:
                        stop_reason = "end_turn" if (hit_eos or out_toks < max_tokens) else "max_tokens"
                    ctx.end_request(in_toks, stats, stop_reason)
                    ended = True
                finally:
                    if not ended:
                        ctx.end_request()
                self._send_json(200, {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                    "content": blocks, "stop_reason": stop_reason, "stop_sequence": stop_filter_sync.matched,
                    "usage": {"input_tokens": in_toks, "output_tokens": out_toks},
                })
                sys.stderr.write(
                    f"[gen] anthropic-sync prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={stop_reason}\n"
                )
                return

            # Anthropic SSE Streaming
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            alive = self._send_sse_event("message_start", {
                "type": "message_start",
                "message": {
                    "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                    "content": [], "stop_reason": None, "stop_sequence": None,
                    "usage": {"input_tokens": in_toks, "output_tokens": 0},
                },
            })
            blk_idx = -1
            cur_blk_type: Optional[str] = None
            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(ctx.tokenizer)
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            has_tools = False
            hit_eos = False
            consumed_toks = 0
            stats = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
            stop_reason = ""

            def close_block():
                nonlocal cur_blk_type, alive
                if cur_blk_type is not None and alive:
                    alive = self._send_sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                cur_blk_type = None

            def ensure_block(btype: str):
                nonlocal blk_idx, cur_blk_type, alive
                if cur_blk_type == btype:
                    return
                close_block()
                blk_idx += 1
                cur_blk_type = btype
                if alive:
                    init_blk = {"type": "thinking", "thinking": ""} if btype == "thinking" else {"type": "text", "text": ""}
                    alive = self._send_sse_event("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": init_blk})

            def emit_tool(parsed: Dict[str, Any]):
                nonlocal blk_idx, has_tools, alive
                close_block()
                has_tools = True
                blk_idx += 1
                if not alive:
                    return
                alive = self._send_sse_event("content_block_start", {
                    "type": "content_block_start", "index": blk_idx,
                    "content_block": {"type": "tool_use", "id": parsed["id"], "name": parsed["function"]["name"], "input": {}},
                })
                if alive:
                    alive = self._send_sse_event("content_block_delta", {
                        "type": "content_block_delta", "index": blk_idx,
                        "delta": {"type": "input_json_delta", "partial_json": parsed["function"]["arguments"]},
                    })
                if alive:
                    alive = self._send_sse_event("content_block_stop", {"type": "content_block_stop", "index": blk_idx})

            stop_filter = StopSequenceFilter(stop_seqs)
            ctx.begin_request()
            gen = None
            try:
                gen = ctx.stream_reply(
                    prompt_ids, max_tokens, think_budget,
                    mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                    img_lines=lines,
                    **extra_kw,
                )
                for ev_type, payload in gen:
                    if ev_type == "done":
                        stats = payload; break
                    if not alive or self._peer_closed():
                        # Client is gone: stop decoding instead of burning the rest of max_tokens.
                        break
                    if stop_filter.matched is not None:
                        break
                    for tid in payload:
                        if not alive or stop_filter.matched is not None:
                            break
                        consumed_toks += 1
                        if tid in ctx.stop_ids:
                            hit_eos = True; continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                                tool_ids.clear(); in_tool = False
                                if parsed:
                                    emit_tool(parsed)
                            else:
                                tool_ids.append(tid)
                            continue
                        if tid == ctx.id_think_start:
                            rem = stop_filter.feed(content_dec.flush(), final=True)
                            if rem and alive:
                                ensure_block("text")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": rem}})
                            content_dec.reset()
                            if stop_filter.matched is not None:
                                break
                            in_think = True; continue
                        if tid == ctx.id_think_end and in_think:
                            rem = think_dec.flush()
                            if rem and alive:
                                ensure_block("thinking")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": rem}})
                            think_dec.reset(); in_think = False; just_left_think = True
                            close_block(); continue
                        if tid == ctx.id_tc_start:
                            rem = stop_filter.feed(content_dec.flush(), final=True)
                            if rem and alive:
                                ensure_block("text")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": rem}})
                            content_dec.reset(); close_block()
                            if stop_filter.matched is not None:
                                break
                            in_tool = True; tool_ids.clear(); continue
                        if in_think:
                            piece = think_dec.push(tid)
                            if piece and alive:
                                ensure_block("thinking")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": piece}})
                        else:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            piece = stop_filter.feed(piece) if piece else ""
                            if piece and alive:
                                ensure_block("text")
                                alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": piece}})
                    if stop_filter.matched is not None:
                        break
                if stop_filter.matched is None:
                    if in_think:
                        rem = think_dec.flush()
                        if rem and alive:
                            ensure_block("thinking")
                            alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "thinking_delta", "thinking": rem}})
                    elif in_tool and tool_ids:
                        parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                        if parsed:
                            emit_tool(parsed)
                    else:
                        rem = stop_filter.feed(content_dec.flush(), final=True)
                        if rem and alive:
                            ensure_block("text")
                            alive = self._send_sse_event("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": rem}})
                close_block()
                out_toks = consumed_toks if stop_filter.matched is not None else stats.get("completion_tokens", 0)
                if stop_filter.matched is not None:
                    stats = {**stats, "completion_tokens": out_toks}
                    stop_reason = "stop_sequence"
                elif has_tools:
                    stop_reason = "tool_use"
                else:
                    stop_reason = "end_turn" if (hit_eos or out_toks < max_tokens) else "max_tokens"
                if alive:
                    self._send_sse_event("message_delta", {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": stop_filter.matched}, "usage": {"output_tokens": out_toks}})
                    self._send_sse_event("message_stop", {"type": "message_stop"})
                sys.stderr.write(
                    f"[gen] anthropic-stream prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={stop_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] anthropic stream failed: {e}\n")
                if alive:
                    self._send_sse_event("error", {"type": "error", "error": {"type": "api_error", "message": str(e)}})
            finally:
                _close_generator(gen)
                ctx.end_request(in_toks, stats, stop_reason)

        def _handle_openai_responses(self, body: Dict[str, Any]) -> None:
            """Native OpenAI /v1/responses endpoint for official Codex CLI (`codex`)."""
            oa_msgs: List[Dict[str, Any]] = []
            if body.get("instructions"):
                oa_msgs.append({"role": "system", "content": str(body["instructions"])})
            inp = body.get("input", "")
            if isinstance(inp, str):
                oa_msgs.append({"role": "user", "content": inp})
            elif isinstance(inp, list):
                for item in inp:
                    if not isinstance(item, dict):
                        continue
                    itype = item.get("type", "message")
                    if itype == "function_call":
                        oa_msgs.append({
                            "role": "assistant", "content": "",
                            "tool_calls": [{
                                "id": item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                                "type": "function",
                                "function": {"name": item.get("name", ""), "arguments": item.get("arguments", "{}")},
                            }],
                        })
                    elif itype == "function_call_output":
                        oa_msgs.append({
                            "role": "tool",
                            "tool_call_id": item.get("call_id", ""),
                            "content": str(item.get("output", "")),
                        })
                    else:
                        role = item.get("role", "user")
                        c = item.get("content", "")
                        if isinstance(c, list):
                            parts: List[Dict[str, Any]] = []
                            has_media = False
                            for x in c:
                                if not isinstance(x, dict):
                                    continue
                                mp = _media_part_to_openai(x)
                                if mp is not None:
                                    parts.append(mp)
                                    has_media = True
                                elif "text" in x:
                                    parts.append({"type": "text", "text": x.get("text", "")})
                            if has_media:
                                oa_msgs.append({"role": role, "content": parts})
                                continue
                            c = "\n".join(x.get("text", "") for x in c if isinstance(x, dict) and "text" in x)
                        oa_msgs.append({"role": role, "content": str(c)})
            if not oa_msgs:
                self._send_json(400, {"error": {"message": "`input` is empty", "type": "invalid_request_error"}})
                return

            oa_tools: Optional[List[Dict[str, Any]]] = None
            if isinstance(body.get("tools"), list) and body["tools"]:
                oa_tools = []
                for t in body["tools"]:
                    if isinstance(t, dict) and t.get("type") == "function":
                        fn = t.get("function") if isinstance(t.get("function"), dict) else t
                        if fn.get("name"):
                            oa_tools.append({
                                "type": "function",
                                "function": {
                                    "name": fn["name"],
                                    "description": fn.get("description", ""),
                                    "parameters": fn.get("parameters") or {"type": "object", "properties": {}},
                                },
                            })

            model_name = body.get("model") or ctx.model_id
            stream = bool(body.get("stream", False))
            max_tokens = min(_max_tokens(body, "responses", ctx.default_max_tokens), max(1, ctx.max_seq))
            # strip media from history: only the LAST user message keeps its media.
            _strip_history_media(oa_msgs)
            # media in content order (images and videos interleaved). The template
            # renders one <|image_pad|> per image part; video parts are replaced by
            # dummy image parts so their pads anchor at the original content position.
            media = _walk_media_parts(oa_msgs)
            enc_msgs = _replace_video_parts(oa_msgs) if any(k == "vid" for k, _ in media) else oa_msgs
            try:
                prompt_ids, starts_in_think = ctx.encode_chat(enc_msgs, oa_tools, body)
            except Exception as e:
                self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return

            pad_id = ctx.image_pad_id()
            lines: List[str] = []
            if media:
                prompt_ids, lines, media_err = _expand_media_pads(prompt_ids, media, pad_id, ctx.tokenizer)
                if media_err:
                    self._send_json(400, {"error": {"message": media_err, "type": "invalid_request_error"}})
                    return

            resp_id = f"resp_{uuid.uuid4().hex[:24]}"
            msg_item_id = f"msg_{uuid.uuid4().hex[:20]}"
            in_toks = len(prompt_ids)
            created = int(time.time())
            if in_toks >= ctx.max_seq - 16:
                self._send_json(400, {
                    "error": {
                        "message": f"This model's maximum context length is {ctx.max_seq} tokens. However, your input resulted in {in_toks} tokens.",
                        "type": "invalid_request_error",
                        "param": "input",
                        "code": "context_length_exceeded",
                    }
                })
                return

            s_temp, s_top_p, s_top_k, s_seed = ctx.extract_sampling(body, starts_in_think=starts_in_think)
            think_budget = ctx.extract_thinking_budget(body, starts_in_think)
            req_mode = ctx.extract_mode(body)
            extra_kw = _extra_reply_kw(body, starts_in_think)

            if not stream:
                in_think = starts_in_think; in_tool = False
                # Ordered segments so non-stream output preserves the same
                # text/tool interleaving the SSE path emits.
                segments: List[Tuple[str, List[int]]] = []
                cur_tool: List[int] = []
                stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
                ended = False
                ctx.begin_request()
                try:
                    try:
                        for ev_type, payload in ctx.stream_reply(
                            prompt_ids, max_tokens, think_budget,
                            mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                            img_lines=lines,
                            **extra_kw,
                        ):
                            if ev_type == "done":
                                stats = payload; break
                            for tid in payload:
                                if tid in ctx.stop_ids: continue
                                if in_tool:
                                    if tid == ctx.id_tc_end:
                                        segments.append(("tool", list(cur_tool))); cur_tool.clear(); in_tool = False
                                    else:
                                        cur_tool.append(tid)
                                    continue
                                if tid == ctx.id_think_start: in_think = True; continue
                                if tid == ctx.id_think_end and in_think: in_think = False; continue
                                if tid == ctx.id_tc_start: in_tool = True; cur_tool.clear(); continue
                                if not in_think:
                                    if segments and segments[-1][0] == "text":
                                        segments[-1][1].append(tid)
                                    else:
                                        segments.append(("text", [tid]))
                    except ValueError as e:
                        self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                        return
                    except Exception as e:
                        self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                        return
                    if cur_tool:
                        segments.append(("tool", list(cur_tool)))
                    # Mirror SSE: one message item placed where first text
                    # appeared; function calls keep their relative order.
                    tool_items: List[Dict[str, Any]] = []
                    text_parts: List[str] = []
                    msg_index: Optional[int] = None
                    for kind, seg_ids in segments:
                        if kind == "text":
                            if msg_index is None:
                                msg_index = len(tool_items)
                            text_parts.append(ctx.tokenizer.decode(seg_ids, skip_special_tokens=False))
                        else:
                            parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(seg_ids, skip_special_tokens=False), oa_tools)
                            if parsed:
                                tool_items.append({
                                    "id": f"fc_{uuid.uuid4().hex[:16]}", "type": "function_call", "status": "completed",
                                    "call_id": parsed["id"], "name": parsed["function"]["name"], "arguments": parsed["function"]["arguments"],
                                })
                    out_text = "".join(text_parts).lstrip("\n")
                    has_tools = bool(tool_items)
                    output_items = list(tool_items)
                    if msg_index is not None or not tool_items:
                        msg_item = {
                            "id": msg_item_id, "type": "message", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": out_text, "annotations": []}],
                        }
                        output_items.insert(msg_index if msg_index is not None else 0, msg_item)
                    out_toks = stats.get("completion_tokens", 0)
                    finish_reason = "tool_calls" if has_tools else "completed"
                    ctx.end_request(in_toks, stats, finish_reason)
                    ended = True
                finally:
                    if not ended:
                        ctx.end_request()
                self._send_json(200, {
                    "id": resp_id, "object": "response", "created_at": created, "status": "completed",
                    "model": model_name, "output": output_items, "output_text": out_text,
                    "usage": {"input_tokens": in_toks, "output_tokens": out_toks, "total_tokens": in_toks + out_toks},
                })
                sys.stderr.write(
                    f"[gen] responses-sync prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
                return

            # Responses SSE Streaming
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            alive = self._send_sse_event("response.created", {
                "type": "response.created",
                "response": {"id": resp_id, "object": "response", "created_at": created, "status": "in_progress", "model": model_name, "output": []},
            })
            in_think = starts_in_think; in_tool = False; just_left_think = False
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            output_items: List[Dict[str, Any]] = []
            acc_text = ""
            msg_started = False
            msg_index = -1
            stats = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
            finish_reason = ""

            def ensure_msg_started():
                nonlocal msg_started, msg_index, alive
                if not msg_started and alive:
                    msg_started = True
                    msg_index = len(output_items)
                    alive = self._send_sse_event("response.output_item.added", {
                        "type": "response.output_item.added", "output_index": msg_index,
                        "item": {"id": msg_item_id, "type": "message", "role": "assistant", "status": "in_progress", "content": []},
                    })

            def emit_fc(parsed: Dict[str, Any]):
                nonlocal alive
                fc_item = {
                    "id": f"fc_{uuid.uuid4().hex[:16]}", "type": "function_call", "status": "completed",
                    "call_id": parsed["id"], "name": parsed["function"]["name"], "arguments": parsed["function"]["arguments"],
                }
                # msg occupies msg_index once started; fc indexes skip over it.
                out_idx = len(output_items) + (1 if msg_started else 0)
                output_items.append(fc_item)
                if alive:
                    alive = self._send_sse_event("response.output_item.added", {"type": "response.output_item.added", "output_index": out_idx, "item": fc_item})
                    alive = self._send_sse_event("response.function_call_arguments.done", {"type": "response.function_call_arguments.done", "item_id": fc_item["id"], "output_index": out_idx, "arguments": fc_item["arguments"]})
                    alive = self._send_sse_event("response.output_item.done", {"type": "response.output_item.done", "output_index": out_idx, "item": fc_item})

            ctx.begin_request()
            try:
                for ev_type, payload in ctx.stream_reply(
                    prompt_ids, max_tokens, think_budget,
                    mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                    img_lines=lines,
                    **extra_kw,
                ):
                    if ev_type == "done":
                        stats = payload; break
                    if not alive or self._peer_closed():
                        # Client is gone: stop decoding instead of burning the rest of max_tokens.
                        break
                    for tid in payload:
                        if not alive:
                            break
                        if tid in ctx.stop_ids: continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                                tool_ids.clear(); in_tool = False
                                if parsed:
                                    emit_fc(parsed)
                            else:
                                tool_ids.append(tid)
                            continue
                        if tid == ctx.id_think_start: in_think = True; continue
                        if tid == ctx.id_think_end and in_think: in_think = False; just_left_think = True; continue
                        if tid == ctx.id_tc_start:
                            rem = content_dec.flush()
                            if rem and alive:
                                ensure_msg_started(); acc_text += rem
                                alive = self._send_sse_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": msg_index, "content_index": 0, "delta": rem})
                            content_dec.reset(); in_tool = True; tool_ids.clear(); continue
                        if not in_think:
                            piece = content_dec.push(tid)
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece: just_left_think = False
                            if piece and alive:
                                ensure_msg_started(); acc_text += piece
                                alive = self._send_sse_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": msg_index, "content_index": 0, "delta": piece})

                if in_tool and tool_ids:
                    parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(tool_ids, skip_special_tokens=False), oa_tools)
                    tool_ids.clear()
                    if parsed:
                        emit_fc(parsed)
                rem = content_dec.flush()
                if rem and alive:
                    ensure_msg_started(); acc_text += rem
                    alive = self._send_sse_event("response.output_text.delta", {"type": "response.output_text.delta", "item_id": msg_item_id, "output_index": msg_index, "content_index": 0, "delta": rem})
                if msg_started:
                    msg_done = {"id": msg_item_id, "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": acc_text, "annotations": []}]}
                    if alive:
                        alive = self._send_sse_event("response.output_text.done", {"type": "response.output_text.done", "item_id": msg_item_id, "output_index": msg_index, "content_index": 0, "text": acc_text})
                        alive = self._send_sse_event("response.output_item.done", {"type": "response.output_item.done", "output_index": msg_index, "item": msg_done})
                final_items = list(output_items)
                if msg_started:
                    final_items.insert(msg_index, msg_done)
                out_toks = stats.get("completion_tokens", 0)
                finish_reason = "tool_calls" if output_items else "completed"
                if alive:
                    self._send_sse_event("response.completed", {
                        "type": "response.completed",
                        "response": {
                            "id": resp_id, "object": "response", "created_at": created, "status": "completed",
                            "model": model_name, "output": final_items, "output_text": acc_text,
                            "usage": {"input_tokens": in_toks, "output_tokens": out_toks, "total_tokens": in_toks + out_toks},
                        },
                    })
                sys.stderr.write(
                    f"[gen] responses-stream prompt={in_toks} comp={out_toks} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] responses stream failed: {e}\n")
                if alive:
                    self._send_sse_event("error", {"type": "error", "error": {"message": str(e), "type": "server_error"}})
            finally:
                ctx.end_request(in_toks, stats, finish_reason)

        def _send_sse(self, obj: Dict[str, Any]) -> bool:
            if self._peer_closed():
                return False
            chunk = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self._arm_stream_write_timeout()
                self.wfile.write(chunk)
                self.wfile.flush()
                return True
            except OSError:
                # BrokenPipe / ConnectionReset / socket.timeout — the client is gone.
                self.close_connection = True
                return False

        def _handle_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            include_usage: bool,
            sampling: Tuple[float, float, int, Optional[int]] = (0.0, 1.0, 0, None),
            req_mode: Optional[str] = None,
            think_budget: Optional[Tuple[int, float]] = None,
            img_lines: Optional[List[str]] = None,
            extra_reply_kw: Optional[Dict[str, Any]] = None,
        ) -> None:
            self.send_response(200)
            self._send_cors()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            # Initial role chunk
            client_alive = self._send_sse({
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
            })

            in_think = starts_in_think
            in_tool = False
            just_left_think = False
            think_dec = IncrementalDecoder(ctx.tokenizer)
            content_dec = IncrementalDecoder(ctx.tokenizer)
            tool_ids: List[int] = []
            tool_calls_out: List[Dict[str, Any]] = []
            held_stop_tail = ""
            hit_stop_string = False
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}
            finish_reason = ""

            def emit_delta(delta: Dict[str, Any]) -> None:
                nonlocal client_alive
                if not client_alive or not delta:
                    return
                client_alive = self._send_sse({
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                })

            def emit_content(piece: str, final: bool = False) -> None:
                nonlocal held_stop_tail, hit_stop_string
                if hit_stop_string:
                    return
                if stop_strings:
                    piece = held_stop_tail + piece
                    held_stop_tail = ""
                    cut = min((pos for ss in stop_strings if (pos := piece.find(ss)) >= 0), default=None)
                    if cut is not None:
                        piece = piece[:cut]
                        hit_stop_string = True
                    elif not final:
                        # Only a suffix matching a proper stop prefix can span batches.
                        hold = 0
                        for ss in stop_strings:
                            for k in range(min(len(ss) - 1, len(piece)), hold, -1):
                                if piece.endswith(ss[:k]):
                                    hold = k
                                    break
                        if hold:
                            held_stop_tail, piece = piece[-hold:], piece[:-hold]
                if piece:
                    emit_delta({"content": piece})

            ctx.begin_request()
            try:
                s_temp, s_top_p, s_top_k, s_seed = sampling
                for ev_type, payload in ctx.stream_reply(
                    prompt_ids, max_tokens, think_budget,
                    mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                    img_lines=img_lines,
                    **(extra_reply_kw or {}),
                ):
                    if ev_type == "done":
                        stats = payload
                        break
                    if not client_alive or self._peer_closed():
                        # Client is gone: stop decoding instead of burning the rest of max_tokens.
                        break
                    if hit_stop_string:
                        # Drain remaining engine tokens cleanly so pipe stays synced
                        continue
                    batch_think: List[int] = []
                    batch_content: List[int] = []

                    def flush_batches() -> None:
                        nonlocal just_left_think
                        if batch_think:
                            piece = think_dec.push_many(batch_think)
                            batch_think.clear()
                            if piece:
                                emit_delta({"reasoning_content": piece})
                        if batch_content and not hit_stop_string:
                            piece = content_dec.push_many(batch_content)
                            batch_content.clear()
                            if just_left_think and piece:
                                piece = piece.lstrip("\n")
                                if piece:
                                    just_left_think = False
                            if piece:
                                emit_content(piece)

                    for tid in payload:
                        if not client_alive:
                            break
                        if hit_stop_string:
                            continue
                        if tid in ctx.stop_ids:
                            flush_batches()
                            emit_content(content_dec.flush(), final=True)
                            hit_eos_token = True
                            continue
                        if in_tool:
                            if tid == ctx.id_tc_end:
                                tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                                tool_ids.clear()
                                in_tool = False
                                parsed = parse_qwen4_tool_call(tc_text, tools)
                                if parsed:
                                    idx = len(tool_calls_out)
                                    tool_calls_out.append(parsed)
                                    emit_delta({
                                        "tool_calls": [{
                                            "index": idx,
                                            "id": parsed["id"],
                                            "type": "function",
                                            "function": parsed["function"],
                                        }]
                                    })
                            else:
                                tool_ids.append(tid)
                            continue

                        if tid == ctx.id_think_start:
                            flush_batches()
                            emit_content(content_dec.flush(), final=True)
                            in_think = True
                            continue
                        if tid == ctx.id_think_end and in_think:
                            flush_batches()
                            rem = think_dec.flush()
                            if rem:
                                emit_delta({"reasoning_content": rem})
                            think_dec.reset()
                            in_think = False
                            just_left_think = True
                            continue
                        if tid == ctx.id_tc_start:
                            flush_batches()
                            emit_content(content_dec.flush(), final=True)
                            in_tool = True
                            tool_ids.clear()
                            continue

                        if in_think:
                            batch_think.append(tid)
                        else:
                            batch_content.append(tid)
                    flush_batches()

                # Flush decoders & unclosed tool call if any
                if in_think:
                    rem = think_dec.flush()
                    if rem:
                        emit_delta({"reasoning_content": rem})
                elif in_tool and tool_ids:
                    tc_text = ctx.tokenizer.decode(tool_ids, skip_special_tokens=False)
                    parsed = parse_qwen4_tool_call(tc_text, tools)
                    if parsed:
                        idx = len(tool_calls_out)
                        tool_calls_out.append(parsed)
                        emit_delta({
                            "tool_calls": [{
                                "index": idx,
                                "id": parsed["id"],
                                "type": "function",
                                "function": parsed["function"],
                            }]
                        })
                else:
                    emit_content(content_dec.flush(), final=True)

                comp_tokens = stats.get("completion_tokens", 0)
                if tool_calls_out:
                    finish_reason = "tool_calls"
                elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                if client_alive:
                    final_chunk: Dict[str, Any] = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                        "timings": {
                            "prefill_tokens_per_second": round(float(stats.get("prefill_tps", 0.0)), 2),
                            "decode_tokens_per_second": round(float(stats.get("decode_tps", 0.0)), 2),
                            "spec_avg_accept": round(float(stats.get("avg_accept", 1.0)), 2),
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": comp_tokens,
                        },
                    }
                    if include_usage:
                        final_chunk["usage"] = {
                            "prompt_tokens": prompt_tok_count,
                            "completion_tokens": comp_tokens,
                            "total_tokens": prompt_tok_count + comp_tokens,
                        }
                    self._send_sse(final_chunk)
                    try:
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass

                sys.stderr.write(
                    f"[gen] stream prompt={prompt_tok_count} comp={comp_tokens} "
                    f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                    f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
                )
            except Exception as e:
                sys.stderr.write(f"[error] stream failed: {e}\n")
                if client_alive:
                    self._send_sse({"error": {"message": str(e), "type": "server_error"}})
            finally:
                ctx.end_request(prompt_tok_count, stats, finish_reason)

        def _handle_non_stream(
            self,
            req_id: str,
            created: int,
            model_name: str,
            prompt_ids: List[int],
            prompt_tok_count: int,
            max_tokens: int,
            starts_in_think: bool,
            tools: Optional[List[Dict[str, Any]]],
            stop_strings: List[str],
            sampling: Tuple[float, float, int, Optional[int]] = (0.0, 1.0, 0, None),
            req_mode: Optional[str] = None,
            think_budget: Optional[Tuple[int, float]] = None,
            img_lines: Optional[List[str]] = None,
            extra_reply_kw: Optional[Dict[str, Any]] = None,
        ) -> None:
            in_think = starts_in_think
            in_tool = False
            think_ids: List[int] = []
            content_ids: List[int] = []
            tool_blocks: List[List[int]] = []
            cur_tool: List[int] = []
            hit_eos_token = False
            stats: Dict[str, Any] = {"completion_tokens": 0, "prefill_tps": 0.0, "decode_tps": 0.0, "avg_accept": 1.0}

            ended = False
            ctx.begin_request()
            try:
                try:
                    s_temp, s_top_p, s_top_k, s_seed = sampling
                    for ev_type, payload in ctx.stream_reply(
                        prompt_ids, max_tokens, think_budget,
                        mode=req_mode, temperature=s_temp, top_p=s_top_p, top_k=s_top_k, seed=s_seed,
                        img_lines=img_lines,
                        **(extra_reply_kw or {}),
                    ):
                        if ev_type == "done":
                            stats = payload
                            break
                        if self._peer_closed():
                            # Client is gone: stop decoding instead of burning the rest of max_tokens.
                            break
                        for tid in payload:
                            if tid in ctx.stop_ids:
                                hit_eos_token = True
                                continue
                            if in_tool:
                                if tid == ctx.id_tc_end:
                                    tool_blocks.append(list(cur_tool))
                                    cur_tool.clear()
                                    in_tool = False
                                else:
                                    cur_tool.append(tid)
                                continue
                            if tid == ctx.id_think_start:
                                in_think = True
                                continue
                            if tid == ctx.id_think_end and in_think:
                                in_think = False
                                continue
                            if tid == ctx.id_tc_start:
                                in_tool = True
                                cur_tool.clear()
                                continue
                            if in_think:
                                think_ids.append(tid)
                            else:
                                content_ids.append(tid)
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                    return
                except Exception as e:
                    self._send_json(500, {"error": {"message": str(e), "type": "server_error"}})
                    return

                if cur_tool:
                    tool_blocks.append(cur_tool)

                reasoning_text = ctx.tokenizer.decode(think_ids, skip_special_tokens=False).strip() if think_ids else ""
                content_text = ctx.tokenizer.decode(content_ids, skip_special_tokens=False) if content_ids else ""
                if reasoning_text:
                    content_text = content_text.lstrip("\n")

                hit_stop_string = False
                for ss in stop_strings:
                    idx = content_text.find(ss)
                    if idx != -1:
                        content_text = content_text[:idx]
                        hit_stop_string = True

                tool_calls = []
                for blk in tool_blocks:
                    parsed = parse_qwen4_tool_call(ctx.tokenizer.decode(blk, skip_special_tokens=False), tools)
                    if parsed:
                        tool_calls.append(parsed)

                comp_tokens = stats.get("completion_tokens", 0)
                if tool_calls:
                    finish_reason = "tool_calls"
                elif hit_eos_token or hit_stop_string or comp_tokens < max_tokens:
                    finish_reason = "stop"
                else:
                    finish_reason = "length"

                ctx.end_request(prompt_tok_count, stats, finish_reason)
                ended = True
            finally:
                if not ended:
                    ctx.end_request()

            msg: Dict[str, Any] = {
                "role": "assistant",
                "content": content_text if (content_text or not tool_calls) else None,
            }
            if reasoning_text:
                msg["reasoning_content"] = reasoning_text
            if tool_calls:
                msg["tool_calls"] = tool_calls

            resp = {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                    "total_tokens": prompt_tok_count + comp_tokens,
                },
                "timings": {
                    "prefill_tokens_per_second": round(float(stats.get("prefill_tps", 0.0)), 2),
                    "decode_tokens_per_second": round(float(stats.get("decode_tps", 0.0)), 2),
                    "spec_avg_accept": round(float(stats.get("avg_accept", 1.0)), 2),
                    "prompt_tokens": prompt_tok_count,
                    "completion_tokens": comp_tokens,
                },
            }
            self._send_json(200, resp)
            sys.stderr.write(
                f"[gen] sync prompt={prompt_tok_count} comp={comp_tokens} "
                f"prefill={stats.get('prefill_tps', 0):.0f} tok/s decode={stats.get('decode_tps', 0):.1f} tok/s "
                f"accept={stats.get('avg_accept', 1.0):.2f}x finish={finish_reason}\n"
            )

    return OpenAIHandler


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="qwen4_fast OpenAI-compatible HTTP/SSE server (OpenCode ready)")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--models-dir", default=None, help="Directory containing downloaded weights & tokenizer-compat (auto-detects ~/.qwen4_fast/models or ./models)")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: <models-dir>/tokenizer-compat)")
    ap.add_argument("--track", choices=["auto", "nvfp4", "ud_iq4_xs", "iq3_xxs", "metal"], default="auto", help="Weight track")
    ap.add_argument("--iq-model", default=None, help="Explicit CUDA IQ trunk model path (.gguf or .q4iq); selects the CUDA IQ backend (requires --track auto/ud_iq4_xs/iq3_xxs)")
    ap.add_argument("--fp6", action="store_true", help="Use --fp6 (Zero-Loss default on Blackwell)")
    ap.add_argument("--fp4", action="store_true", help="Use --fp4 (Max Speed on Blackwell)")
    ap.add_argument("--max-seq", type=int, default=None, help="Context window limit (e.g. 65536, 262144)")
    ap.add_argument("--mmproj", default=None, help="vision mmproj gguf path; enables image input on /v1/chat/completions")
    ap.add_argument("--kv", choices=["bf16", "fp8", "int8", "int4"], default=None, help="KV cache precision")
    ap.add_argument("--expert-profile", default=None, help="Optional 12 GB expert profile (.bin)")
    ap.add_argument("--mode", choices=["hybrid", "dflash2", "nospec"], default="hybrid", help="Decode mode (default: hybrid)")
    ap.add_argument("--reasoning-effort", choices=REASONING_EFFORTS, default="high", help="Default Qwen4 reasoning effort")
    ap.add_argument("--max-tokens", type=int, default=32768, help="Default max_tokens when omitted by client")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Served OpenAI model ID")
    ap.add_argument("--api-key", default=os.environ.get("QWEN4_API_KEY", ""), help="API key required for non-loopback binds (or set QWEN4_API_KEY)")
    ap.add_argument("--auto-port", action="store_true", help="Auto-pick next free port if --port is occupied")
    ap.add_argument("--open", action="store_true", help="Open local browser chat UI automatically")
    ap.add_argument("--allow-sampling", action="store_true", help="Enable exact Qwen4 top-k/top-p/temp lossless speculative sampling (GEN_S; auto-enabled when binary supports it)")
    ap.add_argument("--no-sampling", action="store_true", help="Disable GEN_S sampling even when supported by the native binary (greedy legacy mode)")
    ap.add_argument("--default-temp", type=float, default=None, help="Override default sampling temperature when omitted by client (default: Qwen4 official 1.0 thinking / 0.7 non-thinking)")
    ap.add_argument("--default-top-p", type=float, default=0.95, help="Default top_p when omitted by client (Qwen4 official: 0.95)")
    ap.add_argument("--default-top-k", type=int, default=20, help="Default top_k when omitted by client (Qwen4 official: 20)")
    ap.add_argument("--default-presence-penalty", type=float, default=0.0, help="Default presence_penalty when omitted by client (-2..2; Qwen4 thinking-loop anti-repeat: 1.5)")
    ap.add_argument("--default-frequency-penalty", type=float, default=0.0, help="Default frequency_penalty when omitted by client (-2..2)")
    ap.add_argument("--default-repetition-penalty", type=float, default=1.0, help="Default repetition_penalty when omitted by client (>0, 1.0=off)")
    ap.add_argument("--default-min-p", type=float, default=0.0, help="Default min_p when omitted by client (0..1, 0=off)")
    ap.add_argument("--thinking-budget", type=int, default=0, help="Thinking tokens allowed per reply before the server closes the thinking block and lets the model answer (default: 0 = off; a request can set its own with `thinking_budget`)")
    ap.add_argument("--thinking-answer-reserve", type=int, default=512, help="Tokens reserved for the visible final answer when thinking is active without an explicit thinking_budget (prevents empty answers under tight max_tokens; 0 = off, default: 512)")
    ap.add_argument("--thinking-budget-note", default=DEFAULT_THINK_BUDGET_NOTE, help="Sentence written at the end of thinking that the budget cuts short ('' = none)")
    ap.add_argument("--no-thinking-loop-guard", action="store_true", help="Disable automatic detection/closure of degenerate repeating loops inside <think>")
    ap.add_argument("--prefix-cache-slots", type=int, default=-1, help="Hybrid prefix-cache checkpoint slots in pinned RAM (~72 MiB/slot; default: -1 = auto 4 slots when engine supports it, 0 = off)")
    ap.add_argument("--engine-cmd", default=None, help="Advanced: override exact engine command (must support --serve-stdin protocol)")
    args = ap.parse_args()
    if args.mmproj and args.engine_cmd:
        ap.error("with --engine-cmd, put --mmproj in the engine command")

    # Reject unsupported --iq-model combinations before any host/tokenizer/engine work.
    if args.iq_model is not None:
        if args.engine_cmd:
            ap.error("--iq-model cannot be combined with --engine-cmd (pick one backend)")
        if (args.fp4 or args.fp6):
            ap.error("--iq-model is a CUDA IQ override; --fp4/--fp6 only apply to the Blackwell NVFP4 backend")
        try:
            args.iq_model = validate_iq_model(args.iq_model, args.track)
        except (ValueError, FileNotFoundError) as e:
            ap.error(str(e))

    bind_host = args.host
    if not args.api_key.strip():
        # Pin the checked IPv4 address so bind cannot resolve the hostname again.
        try:
            address = ipaddress.IPv4Address(socket.gethostbyname(bind_host))
        except (OSError, ValueError):
            address = None
        if address is None or not is_loopback_ip(str(address)):
            ap.error(f"Binding to {args.host!r} requires an API key. Set --api-key or QWEN4_API_KEY.")
        bind_host = str(address)

    # Resolve shared models_dir seamlessly (never misses ~/.qwen4_fast/models or ./models)
    if args.models_dir:
        models_dir = Path(os.path.expanduser(args.models_dir)).resolve()
    else:
        if args.track in ("nvfp4", "ud_iq4_xs", "iq3_xxs"):
            cand_tracks = [args.track]
        elif args.track == "metal":
            cand_tracks = ["iq3_xxs"]
        else:
            cand_tracks = ["iq3_xxs"]
            if sys.platform != "darwin":
                _, vm, cm = detect_nvidia_gpu()
                if cm >= 12 and vm >= 28000:
                    cand_tracks = ["nvfp4", "ud_iq4_xs", "iq3_xxs"]
                elif vm >= 22000:
                    cand_tracks = ["ud_iq4_xs", "iq3_xxs"]
        models_dir = (repo_root / "models").resolve()
        found = False
        for ct in cand_tracks:
            for c in (Path.home() / ".qwen4_fast" / "models", repo_root / "models", Path.home() / "qwen4_fast" / "models"):
                if (c / ct).exists() and (c / "tokenizer-compat" / "tokenizer.json").exists():
                    models_dir = c.resolve()
                    found = True
                    break
            if found:
                break

    tok_dir = Path(args.tokenizer) if args.tokenizer else (models_dir / "tokenizer-compat")
    if not tok_dir.exists():
        hint = "deploy.ps1" if os.name == "nt" else "bash deploy.sh"
        sys.exit(f"ERROR: Tokenizer directory not found: {tok_dir}. Run `{hint}` first.")

    if args.engine_cmd:
        if os.name == "nt":
            raw_parts = shlex.split(args.engine_cmd, posix=False)
            cmd = [a[1:-1] if len(a) >= 2 and a[0] == a[-1] and a[0] in ('"', "'") else a for a in raw_parts]
        else:
            cmd = shlex.split(args.engine_cmd)
        backend_desc = f"custom ({cmd[0]})"
    else:
        prec_flag = "--fp4" if args.fp4 else "--fp6"
        cmd, backend_desc = build_default_engine_cmd(
            repo_root=repo_root,
            models_dir=models_dir,
            track=args.track,
            prec_flag=prec_flag,
            max_seq=args.max_seq,
            kv_mode=args.kv,
            expert_profile=args.expert_profile,
            iq_model=args.iq_model,
            mmproj=args.mmproj,
        )
        if args.mmproj and "--mmproj" not in cmd:
            ap.error("--mmproj requires the CUDA IQ backend")

    eff_max_seq = 65536
    if "--max-seq" in cmd:
        try:
            eff_max_seq = int(cmd[cmd.index("--max-seq") + 1])
        except Exception:
            pass
    eff_track = args.track
    if args.iq_model is not None:
        eff_track = "iq3_xxs" if args.track == "auto" else args.track
    elif eff_track == "auto":
        bd = backend_desc.lower()
        eff_track = "metal" if "metal" in bd else ("nvfp4" if "nvfp4" in bd else ("ud_iq4_xs" if "ud_iq4_xs" in bd else "iq3_xxs"))

    # Reserve the TCP port BEFORE loading 15-45 GiB weights into VRAM!
    class _ReuseHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    bind_port = args.port
    httpd = None
    max_tries = 16 if args.auto_port else 1
    for attempt in range(max_tries):
        try:
            httpd = _ReuseHTTPServer((bind_host, bind_port), BaseHTTPRequestHandler)
            break
        except OSError as e:
            if attempt + 1 < max_tries:
                bind_port += 1
                continue
            sys.exit(f"ERROR: Port {bind_port} on {args.host} is already in use ({e}). Pass --port <num> or --auto-port.")
    assert httpd is not None
    httpd.daemon_threads = True

    print(f"[serve] Reserved http://{args.host}:{bind_port} — loading tokenizer from {tok_dir}...", flush=True)
    tokenizer = load_qwen4_tokenizer(tok_dir)

    bin_has_gen_s = binary_supports_sampling(cmd[0]) if cmd else False
    if args.no_sampling:
        sampling_enabled = False
    elif args.allow_sampling or ("--allow-sampling" in cmd) or ("--temp" in cmd):
        sampling_enabled = True
        if "--allow-sampling" not in cmd and "--temp" not in cmd:
            cmd.append("--allow-sampling")
    elif bin_has_gen_s:
        sampling_enabled = True
        cmd.append("--allow-sampling")
    else:
        sampling_enabled = False

    bin_has_pc = binary_supports_prefix_cache(cmd[0]) if cmd else False
    pc_already_set = ("--prefix-cache-slots" in cmd) or ("--no-prefix-cache" in cmd)
    eff_pc_slots = 0
    if not pc_already_set and bin_has_pc:
        if args.prefix_cache_slots > 0:
            eff_pc_slots = args.prefix_cache_slots
            cmd.extend(["--prefix-cache-slots", str(eff_pc_slots)])
        elif args.prefix_cache_slots < 0:
            eff_pc_slots = 4
            cmd.extend(["--prefix-cache-slots", str(eff_pc_slots)])
    elif "--prefix-cache-slots" in cmd:
        try:
            eff_pc_slots = int(cmd[cmd.index("--prefix-cache-slots") + 1])
        except Exception:
            eff_pc_slots = 0

    try:
        worker = EngineWorker(cmd, default_mode=args.mode, sampling_enabled=sampling_enabled)
    except Exception:
        httpd.server_close()
        raise

    ctx = ServerContext(
        worker=worker,
        tokenizer=tokenizer,
        model_id=args.model_id,
        default_reasoning_effort=args.reasoning_effort,
        default_max_tokens=args.max_tokens,
        backend_desc=backend_desc,
        max_seq=eff_max_seq,
        track=eff_track,
        api_key=args.api_key,
        default_temp=args.default_temp,
        default_top_p=args.default_top_p,
        default_top_k=args.default_top_k,
        default_presence_penalty=args.default_presence_penalty,
        default_frequency_penalty=args.default_frequency_penalty,
        default_repetition_penalty=args.default_repetition_penalty,
        default_min_p=args.default_min_p,
        thinking_budget=args.thinking_budget,
        thinking_budget_note=args.thinking_budget_note,
        thinking_loop_guard=(not args.no_thinking_loop_guard),
        thinking_answer_reserve=args.thinking_answer_reserve,
    )
    httpd.RequestHandlerClass = make_handler(ctx)
    # vision capability: the engine was launched with an mmproj (image encoder)
    ctx.vision_enabled = "--mmproj" in cmd

    def handle_sig(signum: int, _frame: Any) -> None:
        print(f"\n[serve] Shutting down (signal {signum})...", flush=True)
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    disp_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    ui_url = f"http://{disp_host}:{bind_port}"
    base_url = f"{ui_url}/v1"
    if sampling_enabled:
        samp_desc = (
            f"GEN_S (default temp={ctx.default_temp:g}, top_p={ctx.default_top_p:g}, top_k={ctx.default_top_k})"
            if ctx._temp_explicit
            else f"GEN_S (Qwen4 default temp=1.0/0.7, top_p={ctx.default_top_p:g}, top_k={ctx.default_top_k})"
        )
    else:
        samp_desc = "greedy (legacy/Metal)"
    print(
        f"\n=== qwen4_fast ready ===\n"
        f"  Chat UI  : {ui_url}\n"
        f"  API / v1 : {base_url}\n"
        f"  Telemetry: {ui_url}/v1/telemetry\n"
        f"  Model ID : {args.model_id}\n"
        f"  Backend  : {backend_desc}\n"
        f"  Context  : {eff_max_seq:,} tok · Mode: {args.mode} · reasoning={args.reasoning_effort}\n"
        f"  Sampling : {samp_desc}\n"
        + (f"  Cache    : HybridPrefixCache ({eff_pc_slots} slots)\n" if eff_pc_slots > 0 else "")
        + (f"  Thinking : budget {ctx.thinking_budget:,} tok per reply, then a forced close\n" if ctx.thinking_budget > 0 else "")
        + ("  Guard    : Thinking-loop guard ON (auto-closes degenerate <think> cycles)\n" if ctx.thinking_loop_guard else ""),
        flush=True,
    )
    if args.open:
        can_open = (sys.platform in ("darwin", "win32")) or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if can_open:
            threading.Timer(0.6, lambda: webbrowser.open(ui_url)).start()
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()
        worker.stop()


if __name__ == "__main__":
    main()
