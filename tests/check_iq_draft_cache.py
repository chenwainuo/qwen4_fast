"""GPU regression for valid DFlash prefill K/V across Prefix Cache settings.

Guards the P0-A.5 fix (csrc/engine_iq.cu, commit 142fe50): toggling the ordinary
Prefix Cache at a fixed --pf-chunk must not change the DFlash draft K/V ring.
Before the fix the generated tokens were identical but the ring differed, so an
output-only parity test (check_prefill_parity.py) could not see it. This script
hashes the full ring per layer right after prefill.

Prompts (all > 2048 tokens so every ring slot is a real token):
  4608  cache-off committed 1536 rows vs cache-on 2048 -> df_fc reduced-precision
        reduction diverged. Repeated to exercise a real PF4096 hit (reuse 4096).
  4844  taps/fc/norm identical, K/V projection diverged under FP16 accumulation.
        First as a PF4096 append hit, later as a cold request.
  5376  negative control: 768 vs 2048 rows were already bit-identical.
  6099  cache-off took the 45-row Q8-activation path vs 2048-row GEMM.
        First as a PF4096 append hit, later cold.
Each (pf-chunk, cache) pair runs in a fresh engine process with identical request
order; cache `reused` counts are asserted so a silent cache-off fallback fails.

Build a diagnostic-only source without modifying the normal engine:
  python3 tests/check_iq_draft_cache.py --instrument csrc/engine_iq.cu /tmp/iq-probe.cu
  nvcc -O3 -std=c++17 --use_fast_math -Icsrc -arch=sm_86 /tmp/iq-probe.cu -lcublas -lcublasLt -o /tmp/iq-probe
  python3 tests/check_iq_draft_cache.py /tmp/iq-probe [model/PLE/DFlash/KV args]

The subprocess runs greedy hybrid. The probe reads the ring before the first
decode via a blocking cudaMemcpy and leaves the CUDA state untouched.
"""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from check_prefix_cache import check_counts, make_prompt, run_gen


DUMP_ENV = 'QWEN4_TEST_DRAFT_RING'
FIELDS = [f'{kind}{layer}' for kind in ('k', 'v') for layer in range(5)]
FIELD_BYTES = 2048 * 2 * 128 * 2


def instrument(source, destination):
    text = Path(source).read_text()
    anchor = '        if (hybrid_offload && N >= 128) {'
    if text.count(anchor) != 1:
        raise AssertionError(f"expected one draft probe insertion point in {source}")
    probe = r'''        if (const char* file = std::getenv("QWEN4_TEST_DRAFT_RING")) {
            if (N >= DF_SLIDING_WIN) {
                if (!has_dflash) std::abort();
                FILE* f = std::fopen(file, "ab");
                if (!f) std::abort();
                std::vector<__nv_bfloat16> data((size_t)DF_SLIDING_WIN * 2 * 128);
                for (auto caches : {d_df_k_cache, d_df_v_cache}) {
                    for (int l = 0; l < DF_NUM_LAYERS; ++l) {
                        CUDA_CHECK(cudaMemcpy(data.data(), caches[l], data.size() * 2, cudaMemcpyDeviceToHost));
                        if (std::fwrite(data.data(), 2, data.size(), f) != data.size()) std::abort();
                    }
                }
                if (std::fclose(f)) std::abort();
            }
        }
'''
    Path(destination).write_text(text.replace(anchor, probe + anchor))


def read_hashes(path, requests):
    expected = len(requests) * len(FIELDS) * FIELD_BYTES
    if path.stat().st_size != expected:
        raise AssertionError(f"expected {expected} draft ring bytes in {path}")
    with path.open('rb') as f:
        return [{name: hashlib.sha256(f.read(FIELD_BYTES)).hexdigest() for name in FIELDS}
                for _ in requests]


def check(engine_args):
    # Both original failures and the 5376-token negative case; cache-on
    # repeats and appends exercise actual recovery at PF4096.
    requests = [make_prompt(n, seed) for n, seed in
                ((4608, 31), (4608, 31), (4844, 31), (5376, 107), (6099, 107),
                 (4844, 31), (6099, 107))]
    failures = []
    with tempfile.TemporaryDirectory(prefix='qwen4-draft-cache-') as temp:
        for chunk in (4096, 8192):
            results = []
            for enabled in (False, True):
                path = Path(temp) / f'{chunk}-{enabled}.ring'
                flags = ['--pf-chunk', str(chunk)] + (
                    ['--prefix-cache-slots', '4'] if enabled else ['--no-prefix-cache'])
                with patch.dict(os.environ, {DUMP_ENV: str(path)}):
                    streams, err = run_gen(engine_args, flags, requests)
                reused = [0, 4096, 4096, 0, 4096, 0, 0] if chunk == 4096 else [0] * 7
                expected = [(r, len(ids) - r) for r, ids in zip(reused, requests)] if enabled else []
                check_counts(err, expected)
                results.append((streams, read_hashes(path, requests)))
            (a, ah), (b, bh) = results
            for i, (x, y) in enumerate(zip(ah, bh)):
                diffs = [name for name in FIELDS if x[name] != y[name]]
                if a[i] != b[i] or diffs:
                    failures.append((chunk, i, len(requests[i]), a[i] == b[i], diffs))
            print(f'PF{chunk}: {len(requests)} paired requests, {len(FIELDS) * len(requests)} ring fields', flush=True)
    if failures:
        raise AssertionError(f"draft cache mismatches: {failures}")
    print('PASS cache-independent DFlash K/V and greedy hybrid outputs')


if __name__ == '__main__':
    if sys.argv[1] == '--instrument':
        instrument(*sys.argv[2:])
    else:
        check(sys.argv[1:])
