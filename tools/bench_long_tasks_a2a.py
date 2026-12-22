#!/usr/bin/env python3
"""
Serious Long-Task Apples-to-Apples Engineering Benchmark (qwen4_fast vs Strata v0.2.29).

Runs 3 real, sustained 30s-120s+ software engineering tasks against any OpenAI-compatible
server over `/v1/chat/completions` streaming, capturing exact monotonic wall-clock SSE
event traces (ready for 1.0x side-by-side video & Remotion) AND executing generated code
with real pytest / Python unit tests:

  1. task1_repo_build       — Cold ~11K-token repo spec -> complete 5-file persistent DAG
                              workflow engine + SQLite WAL store + CLI + pytest suite
                              (max_tokens=12288, ~25-50s on RTX 3090).
  2. task2_refactor_18k     — Cold ~18K-token multi-module gateway service with 4 planted
                              production bugs -> root-cause audit + complete 4-file refactor
                              + circuit breaker + Prometheus export + regression tests
                              (max_tokens=12288, ~20-45s on RTX 3090).
  3. task3_humaneval164     — Full 164-problem HumanEval coding suite back-to-back with
                              per-problem wall-clock timeline & sandboxed unit-test grading
                              (~45-95s on RTX 3090).

Executing generated Python requires Linux bubblewrap and system Python 3.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple

if __package__:
    from .eval_sandbox import check_humaneval_solution, run_python
    from .eval_stream import iter_chat_stream
else:
    from eval_sandbox import check_humaneval_solution, run_python
    from eval_stream import iter_chat_stream


DATA_CACHE = Path("/root/eval_cache") if os.access("/root", os.W_OK) else (Path.home() / ".cache" / "qwen4_eval")


# ---------------------------------------------------------------------------
# Realistic Codebase Generators (Deterministic, Self-Contained, Runnable Python)
# ---------------------------------------------------------------------------

def _gateway_core_files() -> Dict[str, str]:
    """Four core gateway service modules containing 4 real planted bugs."""
    router_py = '''\
"""HTTP prefix and parameter router for the internal API gateway."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple


class RouteNotFoundError(LookupError):
    pass


class MethodNotAllowedError(RuntimeError):
    def __init__(self, path: str, method: str, allowed: List[str]) -> None:
        super().__init__(f"Method {method} not allowed for {path}; allowed={allowed}")
        self.path = path
        self.method = method
        self.allowed = allowed


@dataclass
class RouteEntry:
    method: str
    pattern: str
    handler: Callable[..., Any]
    timeout_s: float = 30.0
    max_retries: int = 1
    tags: Tuple[str, ...] = field(default_factory=tuple)

    def matches(self, path: str) -> Optional[Dict[str, str]]:
        pat_parts = [p for p in self.pattern.strip("/").split("/") if p]
        path_parts = [p for p in path.strip("/").split("/") if p]
        if self.pattern.endswith("/*"):
            prefix = pat_parts[:-1]
            if len(path_parts) < len(prefix) or path_parts[: len(prefix)] != prefix:
                return None
            return {"wildcard": "/".join(path_parts[len(prefix):])}
        if len(pat_parts) != len(path_parts):
            return None
        params: Dict[str, str] = {}
        for pp, rp in zip(pat_parts, path_parts):
            if pp.startswith(":"):
                params[pp[1:]] = rp
            elif pp != rp:
                return None
        return params


class GatewayRouter:
    """Routes incoming requests to registered handlers."""

    def __init__(self) -> None:
        self._routes: List[RouteEntry] = []

    def add_route(
        self,
        method: str,
        pattern: str,
        handler: Callable[..., Any],
        timeout_s: float = 30.0,
        max_retries: int = 1,
        tags: Tuple[str, ...] = (),
    ) -> None:
        entry = RouteEntry(
            method=method.upper(),
            pattern=pattern,
            handler=handler,
            timeout_s=timeout_s,
            max_retries=max_retries,
            tags=tags,
        )
        self._routes.append(entry)

    def resolve(self, method: str, path: str) -> Tuple[RouteEntry, Dict[str, str]]:
        """BUG #1: Iterates in registration order so a wildcard registered before
        a static or parameterized route shadows more specific routes, AND fails to
        distinguish 405 MethodNotAllowed from 404 RouteNotFound properly when a
        wildcard matches another method."""
        m = method.upper()
        matched_methods: List[str] = []
        for entry in self._routes:
            params = entry.matches(path)
            if params is not None:
                if entry.method == m:
                    return entry, params
                matched_methods.append(entry.method)
        if matched_methods:
            raise MethodNotAllowedError(path, m, sorted(set(matched_methods)))
        raise RouteNotFoundError(f"No route for {m} {path}")

    def list_routes(self) -> List[Dict[str, Any]]:
        return [
            {
                "method": r.method,
                "pattern": r.pattern,
                "timeout_s": r.timeout_s,
                "max_retries": r.max_retries,
                "tags": list(r.tags),
            }
            for r in self._routes
        ]
'''

    cache_py = '''\
"""Thread-safe bounded LRU cache with per-entry TTL."""
from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class CacheEntry:
    value: Any
    expires_at: Optional[float]
    size_bytes: int = 0


class ResponseCache:
    """In-memory response cache with capacity limit and TTL."""

    def __init__(
        self,
        max_entries: int = 256,
        default_ttl_s: Optional[float] = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self.max_entries = max_entries
        self.default_ttl_s = default_ttl_s
        self._clock = clock
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.RLock()
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._expirations = 0

    def get(self, key: str) -> Optional[Any]:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return None
            now = self._clock()
            if entry.expires_at is not None and now >= entry.expires_at:
                # BUG #2: Deletes expired key only on read, never purges expired entries
                # before capacity eviction in put(), AND forgets to increment _misses!
                del self._data[key]
                self._expirations += 1
                return None
            self._data.move_to_end(key)
            self._hits += 1
            return entry.value

    def put(
        self,
        key: str,
        value: Any,
        ttl_s: Optional[float] = None,
        size_bytes: int = 0,
    ) -> None:
        eff_ttl = self.default_ttl_s if ttl_s is None else ttl_s
        now = self._clock()
        expires_at = (now + eff_ttl) if (eff_ttl is not None and eff_ttl > 0) else None
        # BUG #2b: ttl_s == 0 is treated as "never expires" instead of immediate expiration!
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = CacheEntry(value=value, expires_at=expires_at, size_bytes=size_bytes)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)
                self._evictions += 1

    def invalidate(self, key: str) -> bool:
        with self._lock:
            return self._data.pop(key, None) is not None

    def stats(self) -> Dict[str, Any]:
        # BUG #2c: Reads shared counters and _data without holding self._lock
        total = self._hits + self._misses
        return {
            "size": len(self._data),
            "max_entries": self.max_entries,
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
            "expirations": self._expirations,
            "hit_rate": (self._hits / total) if total > 0 else 0.0,
        }
'''

    limiter_py = '''\
"""Per-tenant token-bucket rate limiter."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, Tuple


@dataclass
class BucketState:
    rate_per_sec: float
    burst: float
    tokens: float
    last_refill: float


class TenantRateLimiter:
    """Enforces per-tenant request rates with optional custom overrides."""

    def __init__(
        self,
        default_rps: float = 50.0,
        default_burst: float = 100.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if default_rps <= 0 or default_burst <= 0:
            raise ValueError("default_rps and default_burst must be > 0")
        self.default_rps = float(default_rps)
        self.default_burst = float(default_burst)
        self._clock = clock
        self._buckets: Dict[str, BucketState] = {}
        self._overrides: Dict[str, Tuple[float, float]] = {}
        self._lock = threading.Lock()
        self._allowed = 0
        self._rejected = 0

    def set_tenant_limit(self, tenant_id: str, rps: float, burst: float) -> None:
        if rps <= 0 or burst <= 0:
            raise ValueError("rps and burst must be > 0")
        with self._lock:
            self._overrides[tenant_id] = (float(rps), float(burst))
            # BUG #3a: Existing bucket is NOT updated when override changes!

    def allow(self, tenant_id: str, cost: float = 1.0) -> Tuple[bool, float]:
        if cost < 0:
            raise ValueError("cost must be >= 0")
        with self._lock:
            now = self._clock()
            b = self._buckets.get(tenant_id)
            if b is None:
                rps, burst = self._overrides.get(tenant_id, (self.default_rps, self.default_burst))
                b = BucketState(rate_per_sec=rps, burst=burst, tokens=burst, last_refill=now)
                self._buckets[tenant_id] = b
            elapsed = now - b.last_refill
            # BUG #3b: If clock jitters backwards or cost > burst, elapsed can subtract
            # tokens or cost > burst returns a finite retry_after that can NEVER succeed!
            b.tokens = min(b.burst, b.tokens + elapsed * b.rate_per_sec)
            b.last_refill = now
            if b.tokens >= cost:
                b.tokens -= cost
                self._allowed += 1
                return True, 0.0
            self._rejected += 1
            retry_after = (cost - b.tokens) / b.rate_per_sec
            return False, retry_after

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "tenants": len(self._buckets),
                "allowed": self._allowed,
                "rejected": self._rejected,
            }
'''

    pool_py = '''\
"""Bounded upstream connection pool with health checking."""
from __future__ import annotations

import queue
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, Optional


class PoolExhaustedError(TimeoutError):
    pass


class PoolClosedError(RuntimeError):
    pass


@dataclass
class PooledConnection:
    conn_id: int
    raw: Any
    created_at: float
    last_used_at: float
    use_count: int = 0


class UpstreamPool:
    """Thread-safe bounded pool of upstream client connections."""

    def __init__(
        self,
        factory: Callable[[], Any],
        closer: Callable[[Any], None],
        health_check: Optional[Callable[[Any], bool]] = None,
        max_size: int = 8,
        max_idle_s: float = 120.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._factory = factory
        self._closer = closer
        self._health_check = health_check
        self.max_size = max_size
        self.max_idle_s = max_idle_s
        self._clock = clock
        self._idle: "queue.LifoQueue[PooledConnection]" = queue.LifoQueue(maxsize=max_size)
        self._lock = threading.Lock()
        self._created = 0
        self._in_use = 0
        self._closed = False
        self._next_id = 1

    def acquire(self, timeout_s: float = 5.0) -> PooledConnection:
        deadline = self._clock() + timeout_s
        while True:
            with self._lock:
                if self._closed:
                    raise PoolClosedError("UpstreamPool is closed")
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                with self._lock:
                    if self._closed:
                        raise PoolClosedError("UpstreamPool is closed")
                    if self._created < self.max_size:
                        self._created += 1
                        cid = self._next_id
                        self._next_id += 1
                        # BUG #4a: If self._factory() raises an exception, self._created
                        # was already incremented and is NEVER decremented -> permanent slot leak!
                        raw = self._factory()
                        now = self._clock()
                        self._in_use += 1
                        return PooledConnection(cid, raw, now, now, 1)
                remaining = deadline - self._clock()
                if remaining <= 0:
                    raise PoolExhaustedError(f"Pool exhausted (max_size={self.max_size})")
                try:
                    conn = self._idle.get(timeout=min(remaining, 0.05))
                except queue.Empty:
                    continue

            now = self._clock()
            stale = (now - conn.last_used_at) > self.max_idle_s
            unhealthy = False
            if not stale and self._health_check is not None:
                # BUG #4b: If health_check(conn.raw) raises an exception, _created is
                # NEVER decremented and closer() is NEVER called -> slot & FD leak!
                unhealthy = not self._health_check(conn.raw)
            if stale or unhealthy:
                self._closer(conn.raw)
                with self._lock:
                    self._created -= 1
                continue
            with self._lock:
                self._in_use += 1
            conn.last_used_at = now
            conn.use_count += 1
            return conn

    def release(self, conn: PooledConnection, broken: bool = False) -> None:
        with self._lock:
            self._in_use = max(0, self._in_use - 1)
            if self._closed or broken:
                self._created = max(0, self._created - 1)
                drop = True
            else:
                drop = False
        if drop:
            try:
                self._closer(conn.raw)
            except Exception:
                pass
            return
        conn.last_used_at = self._clock()
        self._idle.put(conn)

    @contextmanager
    def connection(self, timeout_s: float = 5.0) -> Iterator[PooledConnection]:
        conn = self.acquire(timeout_s=timeout_s)
        broken = False
        try:
            yield conn
        except Exception:
            broken = True
            raise
        finally:
            self.release(conn, broken=broken)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        while True:
            try:
                conn = self._idle.get_nowait()
            except queue.Empty:
                break
            try:
                self._closer(conn.raw)
            except Exception:
                pass
            with self._lock:
                self._created = max(0, self._created - 1)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "created": self._created,
                "in_use": self._in_use,
                "idle": self._idle.qsize(),
                "max_size": self.max_size,
                "closed": self._closed,
            }
'''
    return {
        "gateway/router.py": router_py,
        "gateway/cache.py": cache_py,
        "gateway/limiter.py": limiter_py,
        "gateway/pool.py": pool_py,
    }


def _make_realistic_subsystem_module(idx: int) -> str:
    """Generate distinct, realistic service subsystem modules (~300 tokens each) so
    the cold repo context hits genuine ~11K (Task 1) and ~18K (Task 2) sizes."""
    domains = [
        ("auth_jwt", "JwtAuthMiddleware", "token_skew_s", "verify_claims"),
        ("audit_sink", "AuditLogSink", "flush_interval_ms", "append_event"),
        ("tls_reloader", "CertReloader", "poll_period_s", "reload_bundle"),
        ("trace_ctx", "TracePropagator", "sample_ratio", "extract_span"),
        ("schema_guard", "PayloadValidator", "max_body_bytes", "validate_json"),
        ("header_norm", "HeaderNormalizer", "max_headers", "canonicalize"),
        ("retry_policy", "RetryBudget", "budget_ratio", "allow_retry"),
        ("health_probe", "ReadinessProbe", "quorum_pct", "evaluate_backends"),
        ("tenant_cfg", "TenantConfigStore", "refresh_ttl_s", "get_policy"),
        ("compression", "CodecNegotiator", "min_compress_b", "choose_encoding"),
        ("cors_policy", "CorsEvaluator", "max_age_s", "apply_headers"),
        ("ip_acl", "CidrFilter", "deny_default", "check_remote"),
        ("webhook_sig", "HmacSigner", "replay_window_s", "verify_signature"),
        ("quota_ledger", "QuotaLedger", "window_sec", "charge_units"),
        ("canary_split", "CanarySplitter", "sticky_salt", "select_backend"),
        ("shadow_tap", "ShadowMirror", "mirror_pct", "enqueue_copy"),
        ("grpc_bridge", "GrpcTranscoder", "deadline_ms", "map_status"),
        ("sse_framer", "SseStreamFramer", "heartbeat_s", "format_chunk"),
        ("cost_meter", "TokenCostMeter", "usd_per_mtok", "record_usage"),
        ("secret_vault", "SecretResolver", "lease_sec", "fetch_secret"),
    ]
    base, cls_base, param, meth = domains[idx % len(domains)]
    tier = idx // len(domains) + 1
    mod_name = f"{base}_v{tier}"
    cls_name = f"{cls_base}V{tier}"
    port = 8100 + (idx * 29) % 1400
    thresh = round(0.05 + ((idx * 19) % 85) / 100.0, 2)
    cap = 128 + (idx % 8) * 64
    return f'''\
# === FILE: service/subsystems/{mod_name}.py ===
"""Subsystem {mod_name}: production middleware component for tier {tier}."""
from __future__ import annotations

import hashlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class {cls_name}Config:
    enabled: bool = True
    listen_port: int = {port}
    {param}: float = {thresh}
    ring_capacity: int = {cap}
    strict_mode: bool = {str(idx % 2 == 0)}


@dataclass
class {cls_name}Record:
    request_id: str
    tenant_id: str
    timestamp: float
    latency_ms: float
    status_code: int
    digest: str


class {cls_name}:
    """Stateful handler for {mod_name} with bounded ring telemetry."""

    def __init__(self, config: Optional[{cls_name}Config] = None) -> None:
        self.config = config or {cls_name}Config()
        self._lock = threading.Lock()
        self._ring: List[{cls_name}Record] = []
        self._by_tenant: Dict[str, int] = {{}}
        self._errors = 0

    def {meth}(self, request_id: str, tenant_id: str, payload: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
        t0 = time.monotonic()
        if not self.config.enabled:
            return True, {{"bypassed": True, "module": "{mod_name}"}}
        raw = f"{{request_id}}:{{tenant_id}}:{{sorted(payload.items())}}".encode("utf-8")
        digest = hashlib.sha256(raw).hexdigest()[:16]
        ok = bool(request_id) and bool(tenant_id)
        if not ok:
            with self._lock:
                self._errors += 1
            return False, {{"error": "invalid_context", "module": "{mod_name}"}}
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        rec = {cls_name}Record(
            request_id=request_id,
            tenant_id=tenant_id,
            timestamp=time.time(),
            latency_ms=round(elapsed_ms, 4),
            status_code=200,
            digest=digest,
        )
        with self._lock:
            self._ring.append(rec)
            if len(self._ring) > self.config.ring_capacity:
                self._ring.pop(0)
            self._by_tenant[tenant_id] = self._by_tenant.get(tenant_id, 0) + 1
        return True, {{"digest": digest, "port": self.config.listen_port, "ok": True}}

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            return {{
                "module": "{mod_name}",
                "buffered": len(self._ring),
                "tenants": len(self._by_tenant),
                "errors": self._errors,
                "param": self.config.{param},
            }}

'''


def build_task1_prompt() -> str:
    """~11K-token realistic existing service repo + spec for building a complete
    5-file persistent DAG workflow engine with full pytest suite."""
    repo_ctx = "".join(_make_realistic_subsystem_module(i) for i in range(16))
    return (
        "You are a senior staff backend engineer working in the following Python 3.10+ production service repository.\n"
        "Study the existing service conventions, dataclasses, threading locks, and stdlib-only architecture below:\n\n"
        f"{repo_ctx}\n"
        "=== ENGINEERING SPECIFICATION ===\n"
        "Build a complete, self-contained, production-grade Persistent DAG Workflow Engine package under `workflow/` "
        "plus a comprehensive runnable test suite under `tests/test_workflow_suite.py` using ONLY the Python 3.10+ "
        "standard library (sqlite3, concurrent.futures, threading, dataclasses, argparse, json, time, uuid, random, etc.).\n\n"
        "Output ALL 5 complete files in full (NO ellipses, NO TODOs, NO placeholders, NO omitted methods). "
        "Wrap each file in an exact header line `=== FILE: <path> ===` followed by a ```python code block:\n\n"
        "1. `=== FILE: workflow/__init__.py ===` — clean package exports.\n"
        "2. `=== FILE: workflow/dag.py ===` —\n"
        "   - `CycleDetectedError(ValueError)` storing `cycle: List[str]`\n"
        "   - `TaskSpec(task_id, fn_name, depends_on=(), max_retries=2, base_backoff_s=0.05, priority=0, timeout_s=30.0, payload={})`\n"
        "   - `WorkflowDAG`: `add_task`, `validate()` (missing dependency check + Kahn topological validation that raises `CycleDetectedError` with an explicit cycle), `topological_order()`, `ready_tasks(completed, running, failed)`, `to_dict()` / `from_dict()`.\n"
        "3. `=== FILE: workflow/store.py ===` —\n"
        "   - Thread-safe SQLite (`WAL` journal mode, `threading.RLock`, `check_same_thread=False`) `WorkflowStore(db_path)`\n"
        "   - Schema tables: `workflows`, `tasks`, `attempts`, `dlq`, `events`\n"
        "   - `submit_workflow(workflow_id, dag, idempotency_key=None)` — returns existing workflow_id atomically if `idempotency_key` already exists\n"
        "   - `acquire_lease(worker_id, lease_ttl_s=5.0, now=None)` — reclaims expired running leases first, then claims the highest-priority ready pending task whose dependencies are all `succeeded` atomically\n"
        "   - `renew_lease(workflow_id, task_id, worker_id, lease_ttl_s=5.0, now=None) -> bool`\n"
        "   - `complete_task(workflow_id, task_id, worker_id, result)` / `fail_task(workflow_id, task_id, worker_id, error, retry_at=None, move_to_dlq=False)`\n"
        "   - `cancel_workflow(workflow_id)` / `list_dlq()` / `replay_dlq(dlq_id)` / `get_workflow_status(workflow_id)` / `get_metrics()`\n"
        "4. `=== FILE: workflow/runner.py ===` —\n"
        "   - `CancellationToken` (`cancel()`, `is_cancelled()`)\n"
        "   - `WorkflowRunner(store, registry, max_workers=4, lease_ttl_s=2.0, poll_interval_s=0.01, event_hook=None)`\n"
        "   - Executes tasks via `ThreadPoolExecutor`, supports jittered exponential backoff on transient failures, moves exhausted tasks to DLQ, emits structured JSON dict events to `event_hook`, supports `run_until_idle(timeout_s=15.0)` and `shutdown()`.\n"
        "5. `=== FILE: workflow/cli.py ===` —\n"
        "   - Full `argparse` CLI with subcommands `submit`, `status`, `dlq-list`, `dlq-replay`, `cancel`, `metrics`, returning integer exit codes from `main(argv=None)`.\n"
        "6. `=== FILE: tests/test_workflow_suite.py ===` —\n"
        "   - At least 15 thorough, deterministic, fast (<3s total) test functions (`def test_*():`) covering:\n"
        "     diamond DAG execution order, cycle detection error with cycle path, missing dependency validation, "
        "DAG JSON round-trip, idempotent workflow submission, priority ordering, lease expiration & worker takeover, "
        "lease heartbeat renewal, transient retry with backoff succeeding on retry 2, permanent failure -> DLQ -> replay -> success, "
        "workflow cancellation, concurrent 6-worker stress execution of a 20-task DAG, metrics snapshot, event_hook telemetry, and CLI `status`/`metrics`/`dlq-list` commands.\n"
        "   - Every test function must accept zero arguments (using `tempfile.TemporaryDirectory()` internally) so it runs cleanly under both `pytest` and direct Python execution.\n"
    )


def build_task2_prompt() -> str:
    """~18K-token realistic multi-module gateway codebase with 4 planted bugs."""
    core = _gateway_core_files()
    subsystems = "".join(_make_realistic_subsystem_module(i) for i in range(24))
    core_txt = "".join(f"# === FILE: {p} ===\n{src}\n\n" for p, src in core.items())
    return (
        "You are a principal systems engineer auditing and refactoring the following production Python API gateway codebase.\n\n"
        f"{core_txt}"
        f"{subsystems}\n"
        "=== REFACTORING & BUG-FIX TICKET ===\n"
        "Part 1 — Concise Root-Cause Diagnosis:\n"
        "Identify all 4 production bugs across `gateway/router.py`, `gateway/cache.py`, `gateway/limiter.py`, and `gateway/pool.py` "
        "(exact file, symbol, failure mode, and fix).\n\n"
        "Part 2 — Complete Refactored Production Files (NO ellipses, NO placeholders, preserve existing public APIs):\n"
        "Emit each updated file wrapped in `=== FILE: <path> ===` followed by a ```python code block:\n\n"
        "1. `=== FILE: gateway/router.py ===` —\n"
        "   - Fix BUG #1: Always prefer exact static routes over parameterized (`:id`) routes, and parameterized routes over wildcard (`/*`) routes (longest prefix first), regardless of registration order.\n"
        "   - Properly raise `MethodNotAllowedError` only when a matching route exists for another HTTP method (listing allowed methods for the highest-specificity match), and `RouteNotFoundError` otherwise.\n"
        "   - Add a per-route `CircuitBreaker` (`CLOSED`, `OPEN`, `HALF_OPEN`) with configurable `failure_threshold`, `recovery_timeout_s`, `record_success()`, `record_failure()`, `allow_request()`, and `state()`.\n"
        "2. `=== FILE: gateway/cache.py ===` —\n"
        "   - Fix BUG #2: Increment `_misses` on expired read, purge expired entries before LRU eviction in `put()`, treat `ttl_s <= 0` as immediate expiration (not infinite), and protect `stats()` with `self._lock`.\n"
        "   - Add `purge_expired() -> int` and `export_prometheus() -> str` emitting valid Prometheus text exposition metrics (`gateway_cache_hits_total`, `gateway_cache_misses_total`, `gateway_cache_evictions_total`, `gateway_cache_entries`).\n"
        "3. `=== FILE: gateway/limiter.py ===` —\n"
        "   - Fix BUG #3: Immediately update existing tenant bucket `rate_per_sec`/`burst` (clamping `tokens <= burst`) when `set_tenant_limit` is called; clamp `elapsed = max(0.0, now - b.last_refill)` against backward clock jitter; raise `ValueError` if `cost > b.burst` (impossible single acquisition) instead of returning an unreachable retry_after.\n"
        "   - Add `export_prometheus() -> str` (`gateway_limiter_allowed_total`, `gateway_limiter_rejected_total`, `gateway_limiter_tenants`).\n"
        "4. `=== FILE: gateway/pool.py ===` —\n"
        "   - Fix BUG #4: Wrap `self._factory()` so any factory exception rolls back `self._created` (zero slot leak); wrap `self._health_check(conn.raw)` in `try/except` so an exception marks the connection unhealthy, closes it safely, and decrements `self._created`.\n"
        "   - Add `drain(timeout_s=5.0) -> bool` that marks the pool closed, closes idle connections, and waits up to `timeout_s` for in-use connections to return.\n"
        "5. `=== FILE: tests/test_gateway_regression.py ===` —\n"
        "   - At least 14 zero-argument `def test_*():` regression tests proving every bug fix (route specificity precedence, 405 vs 404, circuit breaker state machine, cache TTL=0 & miss count & expired purge before eviction, limiter live override update & clock jitter & cost>burst rejection, pool factory failure & health-check exception zero-leak & drain, and Prometheus text export).\n"
    )


# ---------------------------------------------------------------------------
# Code Extraction & Automated Test Verification
# ---------------------------------------------------------------------------

FILE_BLOCK_RE = re.compile(
    r"(?:===\s*FILE:\s*([^\s=]+)\s*===\s*\n+```(?:python|py)?\s*\n|```(?:python|py)?\s*\n===\s*FILE:\s*([^\s=]+)\s*===\s*\n)(.*?)```",
    re.DOTALL,
)


def extract_and_verify_project(
    full_text: str,
    task_id: str,
    extra_regression_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Extract `=== FILE: path ===` python blocks, compile-check them, and execute all `test_*` functions."""
    if sys.platform != "linux":
        raise RuntimeError("Generated-project grading requires Linux bubblewrap")
    files: Dict[str, str] = {}
    for m in FILE_BLOCK_RE.finditer(full_text):
        rel = (m.group(1) or m.group(2) or "").strip()
        path = Path(rel)
        if (not path.parts or path.is_absolute() or PureWindowsPath(rel).drive
                or ".." in path.parts or "\\" in rel or "\x00" in rel):
            continue
        files[path.as_posix()] = m.group(3)

    if not files:
        return {
            "files_extracted": 0,
            "file_list": [],
            "syntax_ok": 0,
            "syntax_total": 0,
            "model_tests_passed": 0,
            "model_tests_total": 0,
            "hidden_tests_passed": 0,
            "hidden_tests_total": 0,
            "errors": ["No === FILE: ... === blocks found"],
        }

    with tempfile.TemporaryDirectory(prefix=f"q4_verify_{task_id}_") as td:
        root = Path(td)
        syntax_ok = 0
        syntax_errors: List[str] = []
        for rel, src in files.items():
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(src, encoding="utf-8")
            # Ensure package __init__.py exists for directories with .py files
            if len(Path(rel).parts) > 1 and Path(rel).parts[0] != "tests":
                init_p = root / Path(rel).parts[0] / "__init__.py"
                if not init_p.exists():
                    init_p.write_text("", encoding="utf-8")
            if rel.endswith(".py"):
                try:
                    py_compile.compile(str(p), doraise=True)
                    syntax_ok += 1
                except Exception as exc:
                    syntax_errors.append(f"{rel}: {exc}")

        def run_test_file(tf_path: Path, timeout_s: float = 30.0) -> Tuple[int, int, List[str]]:
            runner_code = f'''
import importlib.util, inspect, sys, traceback
sys.path.insert(0, '/inputs')
spec = importlib.util.spec_from_file_location("mod_under_test", {str(Path('/inputs') / tf_path.relative_to(root))!r})
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
passed = 0
total = 0
errs = []
for name, obj in sorted(vars(mod).items()):
    if name.startswith("test_") and callable(obj):
        sig = inspect.signature(obj)
        req = [p for p in sig.parameters.values() if p.default is inspect._empty]
        if req:
            continue
        total += 1
        try:
            obj()
            passed += 1
        except Exception as e:
            errs.append(f"{{name}}: {{type(e).__name__}}: {{e}}")
import json
print("RESULT_JSON:" + json.dumps({{"passed": passed, "total": total, "errors": errs[:10]}}))
'''
            try:
                rc, stdout = run_python(runner_code, timeout=timeout_s, files=root)
                # A nonzero child exit invalidates any RESULT_JSON it printed:
                # a crashed/forged runner must not contribute passing tests.
                if rc != 0:
                    return 0, 0, [f"runner_exit={rc}: {stdout[-400:]}"]
                for line in reversed(stdout.splitlines()):
                    if line.startswith("RESULT_JSON:"):
                        obj = json.loads(line[len("RESULT_JSON:"):])
                        passed, total = int(obj["passed"]), int(obj["total"])
                        if not (0 <= passed <= total):
                            return 0, 0, [f"invalid RESULT_JSON counts: {obj}"]
                        return passed, total, list(obj["errors"])
                return 0, 0, [f"runner_exit={rc}: no RESULT_JSON: {stdout[-400:]}"]
            except subprocess.TimeoutExpired:
                return 0, 0, [f"timeout>{timeout_s}s"]

        m_pass, m_tot, m_errs = 0, 0, []
        for rel in sorted(files):
            if rel.startswith("tests/test_") and rel.endswith(".py"):
                p, t, e = run_test_file(root / rel)
                m_pass += p
                m_tot += t
                m_errs.extend(e)

        h_pass, h_tot, h_errs = 0, 0, []
        if extra_regression_code:
            hf = root / "_hidden_regression.py"
            hf.write_text(extra_regression_code, encoding="utf-8")
            h_pass, h_tot, h_errs = run_test_file(hf)

        return {
            "files_extracted": len(files),
            "file_list": sorted(files.keys()),
            "syntax_ok": syntax_ok,
            "syntax_total": sum(1 for r in files if r.endswith(".py")),
            "model_tests_passed": m_pass,
            "model_tests_total": m_tot,
            "hidden_tests_passed": h_pass,
            "hidden_tests_total": h_tot,
            "errors": (syntax_errors + m_errs + h_errs)[:12],
        }


HIDDEN_GATEWAY_TESTS = '''
import time
from gateway.router import GatewayRouter, RouteNotFoundError, MethodNotAllowedError
from gateway.cache import ResponseCache
from gateway.limiter import TenantRateLimiter
from gateway.pool import UpstreamPool, PoolExhaustedError

def test_h1_router_specificity_over_wildcard():
    r = GatewayRouter()
    r.add_route("GET", "/api/*", lambda: "wild")
    r.add_route("GET", "/api/users/:id", lambda: "param")
    r.add_route("GET", "/api/users/me", lambda: "static")
    e1, _ = r.resolve("GET", "/api/users/me")
    assert e1.handler() == "static"
    e2, p2 = r.resolve("GET", "/api/users/42")
    assert e2.handler() == "param" and p2.get("id") == "42"
    e3, _ = r.resolve("GET", "/api/other/thing")
    assert e3.handler() == "wild"

def test_h2_router_405_vs_404():
    r = GatewayRouter()
    r.add_route("POST", "/items", lambda: "ok")
    try:
        r.resolve("GET", "/items")
        assert False, "expected MethodNotAllowedError"
    except MethodNotAllowedError:
        pass
    try:
        r.resolve("GET", "/missing")
        assert False, "expected RouteNotFoundError"
    except RouteNotFoundError:
        pass

def test_h3_cache_ttl_zero_and_miss_count():
    now = [100.0]
    c = ResponseCache(max_entries=2, default_ttl_s=10.0, clock=lambda: now[0])
    c.put("k0", "v0", ttl_s=0.0)
    assert c.get("k0") is None
    c.put("a", 1, ttl_s=5.0)
    c.put("b", 2, ttl_s=50.0)
    now[0] = 110.0
    c.put("c", 3, ttl_s=50.0)
    assert c.get("b") == 2 and c.get("c") == 3
    st = c.stats()
    assert st["misses"] >= 1

def test_h4_limiter_override_and_jitter():
    now = [10.0]
    rl = TenantRateLimiter(default_rps=10.0, default_burst=10.0, clock=lambda: now[0])
    ok, _ = rl.allow("t1", 5.0)
    assert ok
    rl.set_tenant_limit("t1", rps=100.0, burst=2.0)
    now[0] = 9.0  # backward clock jitter
    ok2, _ = rl.allow("t1", 2.0)
    assert ok2
    try:
        rl.allow("t1", 5.0)
        assert False, "cost > burst should raise ValueError"
    except ValueError:
        pass

def test_h5_pool_factory_and_healthcheck_no_leak():
    calls = [0]
    def fac():
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("boom")
        return {"id": calls[0], "closed": False}
    closed = []
    def cls(c):
        c["closed"] = True
        closed.append(c["id"])
    def hc(c):
        if c["id"] == 2:
            raise RuntimeError("hc crash")
        return True
    p = UpstreamPool(fac, cls, health_check=hc, max_size=1)
    try:
        p.acquire(timeout_s=0.2)
        assert False
    except RuntimeError:
        pass
    assert p.stats()["created"] == 0
    c2 = p.acquire(timeout_s=0.2)
    p.release(c2)
    c3 = p.acquire(timeout_s=0.2)
    assert c3.raw["id"] == 3 and 2 in closed
    p.release(c3)
    p.close()
'''


# ---------------------------------------------------------------------------
# OpenAI Streaming Client + HumanEval-164 Timed Runner
# ---------------------------------------------------------------------------

def get_gpu_mem_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0]
        return int(out.strip())
    except Exception:
        return 0


def get_first_model_id(base_url: str, api_key: str) -> str:
    req = urllib.request.Request(f"{base_url.rstrip('/')}/v1/models")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data") or []
    return models[0]["id"] if models else "default"


def stream_chat_trace(
    base_url: str,
    api_key: str,
    model_id: str,
    prompt_text: str,
    max_tokens: int,
    temperature: float = 0.0,
    timeout_s: float = 600.0,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0.0 else 0.95,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "reasoning_effort": "none",
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")

    t0 = time.monotonic()
    events: List[Tuple[float, str]] = []
    usage: Dict[str, Any] = {}
    finish_reason: Optional[str] = None
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for ev in iter_chat_stream(resp):
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                d = ch.get("delta") or {}
                # Only visible output may be graded as a submitted solution.
                txt = d.get("content") or ""
                if txt:
                    events.append((round(time.monotonic() - t0, 5), txt))
    if "prompt_tokens" not in usage or "completion_tokens" not in usage:
        raise ValueError("Benchmark stream omitted token usage; throughput cannot be calculated")
    t_end = round(time.monotonic() - t0, 5)
    full_text = "".join(e[1] for e in events)
    ttft = events[0][0] if events else t_end
    ptok = int(usage.get("prompt_tokens") or 0)
    ctok = int(usage.get("completion_tokens") or 0)
    dec_s = max(t_end - ttft, 1e-6)
    dec_tps = round(max(ctok - 1, 0) / dec_s, 2) if ctok > 1 else 0.0
    pp_tps = round(ptok / max(ttft, 1e-6), 1) if ptok > 0 else 0.0
    return {
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()[:16],
        "prompt_chars": len(prompt_text),
        "usage": usage,
        "finish_reason": finish_reason,
        "ttft_s": ttft,
        "t_end": t_end,
        "decode_tps": dec_tps,
        "prefill_tps": pp_tps,
        "gpu_mem_mib": get_gpu_mem_mib(),
        "n_events": len(events),
        "events": events,
        "output_chars": len(full_text),
        "_full_text": full_text,
    }


def load_humaneval() -> List[Dict[str, Any]]:
    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = DATA_CACHE / "humaneval_164.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    url = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"
    raw = gzip.decompress(urllib.request.urlopen(url, timeout=60).read()).decode("utf-8")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    cache_file.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def run_humaneval_timed(base_url: str, api_key: str, model_id: str, max_tokens: int = 512) -> Dict[str, Any]:
    rows = load_humaneval()
    suite_t0 = time.monotonic()
    passed = 0
    tot_ctok = 0
    tot_gen_s = 0.0
    timeline: List[Dict[str, Any]] = []
    # Grade AFTER all 164 generations finish (or measure generation wall separately from python exec!)
    # Wait: measure BOTH pure generation wall (excluding python subprocess grading) AND cumulative!
    gen_records = []
    gen_t0 = time.monotonic()
    for idx, r in enumerate(rows):
        user_msg = (
            "Complete the following Python function. Output ONLY valid Python code "
            "(either the full function or its body) inside a ```python code block, with no explanations.\n\n"
            f"```python\n{r['prompt']}```"
        )
        t_req_start = round(time.monotonic() - gen_t0, 4)
        tr = stream_chat_trace(base_url, api_key, model_id, user_msg, max_tokens=max_tokens, temperature=0.0, timeout_s=120.0)
        t_req_end = round(time.monotonic() - gen_t0, 4)
        ctok = int((tr.get("usage") or {}).get("completion_tokens") or 0)
        gen_s = max(tr["t_end"] - tr["ttft_s"], 1e-6)
        tot_ctok += max(ctok - 1, 0)
        tot_gen_s += gen_s
        gen_records.append((r, tr["_full_text"], t_req_start, t_req_end, tr["ttft_s"], tr["t_end"], ctok))
        if (idx + 1) % 25 == 0 or (idx + 1) == len(rows):
            print(
                f"  [Task3 HE-164 gen {idx+1:3d}/164] elapsed={t_req_end:.1f}s | dec={tot_ctok/max(tot_gen_s,1e-6):.1f} tok/s",
                flush=True,
            )
    gen_wall_s = round(time.monotonic() - gen_t0, 3)

    # Now grade all 164 solutions deterministically without polluting inference wall-clock!
    for idx, (r, txt, t_s, t_e, ttft, req_wall, ctok) in enumerate(gen_records):
        ok, err = check_humaneval_solution(r["prompt"], txt, r["test"], r["entry_point"])
        if ok:
            passed += 1
        timeline.append({
            "idx": idx,
            "task_id": r["task_id"],
            "entry_point": r["entry_point"],
            "t_start": t_s,
            "t_end": t_e,
            "ttft_s": ttft,
            "req_wall_s": req_wall,
            "tokens": ctok,
            "passed": ok,
            "error": err,
        })
    print(
        f"  [Task3 HE-164 DONE] pass@1={passed}/164 ({100.0*passed/164:.2f}%) | "
        f"pure_gen_wall={gen_wall_s:.2f}s | dec={tot_ctok/max(tot_gen_s,1e-6):.1f} tok/s",
        flush=True,
    )
    return {
        "passed": passed,
        "total": len(rows),
        "pass@1_pct": round(100.0 * passed / len(rows), 2),
        "pure_gen_wall_s": gen_wall_s,
        "decode_tps": round(tot_ctok / max(tot_gen_s, 1e-6), 1),
        "total_completion_tokens": tot_ctok + len(rows),
        "gpu_mem_mib": get_gpu_mem_mib(),
        "timeline": timeline,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Serious 30s-120s+ A2A Long-Task Engineering Suite")
    ap.add_argument("--url", required=True)
    ap.add_argument("--api-key", default="")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="1,2,3", help="Comma-separated tasks to run (1,2,3)")
    args = ap.parse_args()

    want = {x.strip() for x in args.tasks.split(",") if x.strip()}
    if not want or not want <= {"1", "2", "3"}:
        ap.error("--tasks must select one or more of 1,2,3")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_id = get_first_model_id(args.url, args.api_key)
    print(f"[{args.label}] url={args.url} model={model_id} tasks={sorted(want)}", flush=True)

    summary: Dict[str, Any] = {
        "schema": "qwen4_fast.long_tasks_a2a.v1",
        "label": args.label,
        "model_id": model_id,
        "temperature": 0.0,
        "enable_thinking": False,
        "tasks": {},
    }

    if "1" in want:
        print(f"\n[{args.label}] === Task 1: Multi-File Persistent DAG Workflow Engine Build (max_tokens=12288) ===", flush=True)
        p1 = build_task1_prompt()
        tr1 = stream_chat_trace(args.url, args.api_key, model_id, p1, max_tokens=12288, temperature=0.0, timeout_s=600.0)
        ver1 = extract_and_verify_project(tr1["_full_text"], "task1_repo_build")
        (out_dir / f"{args.label}_task1_output.md").write_text(tr1.pop("_full_text"), encoding="utf-8")
        tr1["verification"] = ver1
        (out_dir / f"{args.label}_task1_repo_build.json").write_text(json.dumps(tr1), encoding="utf-8")
        summary["tasks"]["task1_repo_build"] = {k: v for k, v in tr1.items() if k != "events"}
        print(
            f"  [Task1 DONE] ptok={tr1['usage'].get('prompt_tokens')} ctok={tr1['usage'].get('completion_tokens')} "
            f"ttft={tr1['ttft_s']:.2f}s wall={tr1['t_end']:.2f}s dec={tr1['decode_tps']:.1f} t/s "
            f"files={ver1['files_extracted']} syntax={ver1['syntax_ok']}/{ver1['syntax_total']} "
            f"model_tests={ver1['model_tests_passed']}/{ver1['model_tests_total']}",
            flush=True,
        )

    if "2" in want:
        print(f"\n[{args.label}] === Task 2: 18K-Token Gateway Refactor + 4 Bug Fixes (max_tokens=12288) ===", flush=True)
        p2 = build_task2_prompt()
        tr2 = stream_chat_trace(args.url, args.api_key, model_id, p2, max_tokens=12288, temperature=0.0, timeout_s=600.0)
        ver2 = extract_and_verify_project(tr2["_full_text"], "task2_refactor_18k", extra_regression_code=HIDDEN_GATEWAY_TESTS)
        (out_dir / f"{args.label}_task2_output.md").write_text(tr2.pop("_full_text"), encoding="utf-8")
        tr2["verification"] = ver2
        (out_dir / f"{args.label}_task2_refactor_18k.json").write_text(json.dumps(tr2), encoding="utf-8")
        summary["tasks"]["task2_refactor_18k"] = {k: v for k, v in tr2.items() if k != "events"}
        print(
            f"  [Task2 DONE] ptok={tr2['usage'].get('prompt_tokens')} ctok={tr2['usage'].get('completion_tokens')} "
            f"ttft={tr2['ttft_s']:.2f}s wall={tr2['t_end']:.2f}s dec={tr2['decode_tps']:.1f} t/s "
            f"files={ver2['files_extracted']} syntax={ver2['syntax_ok']}/{ver2['syntax_total']} "
            f"model_tests={ver2['model_tests_passed']}/{ver2['model_tests_total']} "
            f"hidden_regression={ver2['hidden_tests_passed']}/{ver2['hidden_tests_total']}",
            flush=True,
        )

    if "3" in want:
        print(f"\n[{args.label}] === Task 3: Full 164-Problem HumanEval Timed Coding Suite ===", flush=True)
        he3 = run_humaneval_timed(args.url, args.api_key, model_id, max_tokens=512)
        (out_dir / f"{args.label}_task3_humaneval164.json").write_text(json.dumps(he3), encoding="utf-8")
        summary["tasks"]["task3_humaneval164"] = {k: v for k, v in he3.items() if k != "timeline"}

    (out_dir / f"{args.label}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary -> {out_dir / f'{args.label}_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
