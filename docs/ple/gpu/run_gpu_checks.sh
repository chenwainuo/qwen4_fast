#!/usr/bin/env bash
# PLE GPU validation (docs/ple/PLAN.md). Run ONLY while the production service is
# stopped (wrap with docs/ple/gpu/with_service_window.sh); the script refuses to
# start if anything still listens on port 8080. Every engine run is bounded by
# `timeout`, and every case asserts completeness (token-stream counts / PARITY
# lines / exact logits file size / row-check PASS). A hang or truncated output
# FAILS and can never satisfy Gate B: zero-byte files used to compare equal by
# md5 (`d41d8cd9...`), which is what the `selftest` phase below regression-tests.
#
#   selftest      CPU-only regression test of the logits artifact gate (safe with
#                 the production service up)
#   phase1        IQ4_NL: row-checks (ram+direct), Gate A board parity (worktree
#                 ram vs direct; prod vs worktree ram), logits gate (see `logits`)
#   logits        Gate B: bounded prod-binary diagnosis + worktree ram/direct
#                 bitwise fp16 logits identity on the short prompts
#   phase2        phase2-rows + phase2-gen
#   phase2-rows   Q8_0 ram/direct + BF16 direct row-checks, BF16 RAM feasibility
#                 guard on this host, Q8_0 ram==direct logits identity
#   phase2-gen    Q8_0 direct nospec/dflash2/hybrid board parity, Q8_0 ram==direct
#                 parity, BF16 direct within-format parity
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 2
# sanity: must be in the repo root
[ -f csrc/engine_iq.cu ] || { echo "bad cd"; exit 2; }

PHASE="${1:?usage: run_gpu_checks.sh selftest|phase1|logits|phase2|phase2-rows|phase2-gen}"
BIN_WT="${BIN_WT:-/mnt/ssassd/build-cache/tmp/opencode/qwen4_fast_iq_sm86_dev}"
BIN_PROD="${BIN_PROD:-/home/vincenty/qwen4_fast/qwen4_fast_iq_pf8192}"
MDL=/home/vincenty/.qwen4_fast/models/iq3_xxs
NGRAM=/mnt/ssassd/PolyStrata-data/models/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/ngram
SCRATCH=/mnt/ssassd/build-cache/tmp/opencode/ple-gpu
LOGS=docs/ple/gpu/logs
mkdir -p "$SCRATCH" "$LOGS"
GPU_ARGS="--model $MDL/qwen4_iq.q4iq --dflash $MDL/dflash2_q4.q4iq --expert-profile /home/vincenty/qwen4_fast/profiles/expert_profile_q4ep.bin --max-seq 131072 --kv int8 --vram-reserve-mb 192"
PLE_IQ4NL="$MDL/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
PLE_Q80="$NGRAM/Qwen4-35B-A3B-ngram-Q8_0.gguf"
PLE_BF16="$NGRAM/Qwen4-35B-A3B-ngram-BF16.gguf"
VOCAB=248320
# short prompts are 33 tokens total; header is 4 x u32
GATE_WANT=$((16 + 33 * VOCAB * 2))
BF16_TABLE_BYTES=40960917696

fail=0

# A logits artifact is usable only at its exact complete size. Empty/truncated/
# missing files must be rejected before any md5 comparison.
logits_ok() { # <file> <want_bytes>; prints a reason on failure
    local f="$1" want="$2" got
    if ! got=$(stat -c %s -- "$f" 2>/dev/null); then echo "missing"; return 1; fi
    if [ "$got" = "$want" ]; then return 0; fi
    echo "size $got != $want"
    return 1
}

if [ "$PHASE" = selftest ]; then
    sfail=0
    T=$(mktemp -d "${TMPDIR:-/tmp}/ple-gate-selftest.XXXXXX") || exit 2
    want=32
    : >"$T/empty"
    head -c $((want - 1)) /dev/zero >"$T/truncated"
    head -c $((want + 1)) /dev/zero >"$T/oversized"
    head -c "$want" /dev/zero >"$T/complete"
    for f in empty truncated oversized missing; do
        if why=$(logits_ok "$T/$f" "$want"); then
            echo "SELFTEST FAIL: accepted invalid artifact '$f'"; sfail=1
        else
            echo "SELFTEST PASS: rejected '$f' ($why)"
        fi
    done
    if logits_ok "$T/complete" "$want"; then
        echo "SELFTEST PASS: accepted exact-size artifact"
    else
        echo "SELFTEST FAIL: rejected exact-size artifact"; sfail=1
    fi
    # Regression for the bogus 2026-12-11 Gate-B PASS: three empty files share
    # one md5 and must still fail because the size gate rejects them all.
    cp "$T/empty" "$T/a.f16"; cp "$T/empty" "$T/b.f16"; cp "$T/empty" "$T/c.f16"
    gate_ok=1
    for f in a b c; do logits_ok "$T/$f.f16" "$want" >/dev/null || gate_ok=0; done
    if [ "$gate_ok" = 1 ]; then
        echo "SELFTEST FAIL: three empty logits accepted by the Gate-B size gate"; sfail=1
    else
        echo "SELFTEST PASS: three empty logits cannot satisfy Gate B"
    fi
    rm -rf "$T"
    [ "$sfail" = 0 ] && echo "SELFTEST ALL PASS" || echo "SELFTEST FAILURES"
    exit "$sfail"
fi

run() { # run <name> <timeout_s> <cmd...> — bounded, captures engine peak RSS (VmHWM)
    local name="$1" tmo="$2"; shift 2
    echo "=== $name (timeout ${tmo}s) ==="
    timeout "$tmo" stdbuf -oL -eL "$@" >"$LOGS/$name.log" 2>&1 &
    local pid=$! peak=0 v ep=""
    while kill -0 "$pid" 2>/dev/null; do
        # timeout/stdbuf exec the engine in a child; sample the engine, not the wrapper
        [ -z "$ep" ] && ep=$(pgrep -P "$pid" 2>/dev/null | head -n1)
        [ -n "$ep" ] && v=$(awk '/VmHWM/{print $2}' /proc/"$ep"/status 2>/dev/null)
        [ -n "${v:-}" ] && [ "$v" -gt "$peak" ] && peak=$v
        sleep 0.5
    done
    wait "$pid"; local rc=$?
    echo "peak_rss_kb=$peak" >>"$LOGS/$name.log"
    tail -3 "$LOGS/$name.log" | sed 's/^/  | /'
    echo "  (peak RSS $((peak / 1024)) MiB, rc=$rc)"
    [ $rc -eq 124 ] && echo "  !! $name TIMED OUT after ${tmo}s"
    [ $rc -ne 0 ] && echo "  !! $name rc=$rc"
    return $rc
}
all_ids() { grep -hE "^ALL_" "$LOGS/$1.log" 2>/dev/null; }
first_n_ids() { all_ids "$1" | head -n "$2"; }
assert_gen() { # <log-name> <prompts> — both-mode output: 2 ALL_ + 1 PARITY per prompt
    local ns df pa
    ns=$(grep -c "^ALL_NOSPEC_IDS:" "$LOGS/$1.log" 2>/dev/null || true)
    df=$(grep -c "^ALL_DFLASH2_IDS:" "$LOGS/$1.log" 2>/dev/null || true)
    pa=$(grep -c "^\[PARITY\]" "$LOGS/$1.log" 2>/dev/null || true)
    if [ "$ns" = "$2" ] && [ "$df" = "$2" ] && [ "$pa" = "$2" ]; then
        echo "COMPLETE $1: nospec=$ns dflash2/hybrid=$df parity=$pa"
        return 0
    fi
    echo "INCOMPLETE $1: nospec=$ns dflash2=$df parity=$pa expected=$2"; return 1
}
assert_rowcheck() {
    if grep -q "PLE row check: PASS" "$LOGS/$1.log" 2>/dev/null; then echo "PASS $1"; return 0; fi
    echo "MISSING row-check PASS in $1"; return 1
}
streams_equal() { # <log-a> <log-b> [shortlist_a] [shortlist_b]
    local a="$1" b="$2" n="${3:-}" m="${4:-}"
    if [ -n "$n" ] && [ -n "$m" ]; then
        diff <(first_n_ids "$a" "$n") <(first_n_ids "$b" "$m") >/dev/null
    else
        diff <(all_ids "$a") <(all_ids "$b") >/dev/null
    fi
}

if curl -s -o /dev/null --max-time 2 http://127.0.0.1:8080/v1/models; then
    echo "REFUSING: port 8080 still serving — stop the production service first"; exit 1
fi

# Gate B. The prod binary's dump_logits path predates the hybrid CPU-MoE pool
# activation now added to the worktree; on the 12 GB hybrid profile it spins in
# k_hybrid_wait_cpu_iq forever. diag_dump_logits.sh records that baseline
# limitation with a bounded tiny-prompt run (GPU busy, CPU pool threads asleep).
run_logits_gate() {
    local why n io
    if [ -x "$BIN_PROD" ]; then
        bash docs/ple/gpu/diag_dump_logits.sh "$BIN_PROD" "$SCRATCH/logits_prod.f16" 240 \
            >"$LOGS/diag_prod_logits.log" 2>&1
        local drc=$?
        tail -4 "$LOGS/diag_prod_logits.log" | sed 's/^/  | /'
        if [ "$drc" = 124 ]; then
            echo "GATE-B prod: BLOCKED (prod-binary dump_logits hangs; baseline hybrid CPU-MoE worker limitation, see diag_prod_logits.log)"
        elif [ "$drc" = 0 ] && why=$(logits_ok "$SCRATCH/logits_prod.f16" $((16 + 2 * VOCAB * 2))); then
            echo "GATE-B prod: prod dump_logits completed ($why)"
        else
            echo "GATE-B prod: BLOCKED (diag rc=$drc; see diag_prod_logits.log)"
        fi
    else
        echo "GATE-B prod: SKIP (binary not present)"
    fi

    for n in wtram wtdir; do
        if [ "$n" = wtram ]; then io="--ple-io ram"; else io="--ple-io direct"; fi
        rm -f "$SCRATCH/logits_$n.f16"
        run "logits_$n" 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" $io \
            --ids-file docs/ple/gpu/prompts_short.txt --dump-logits "$SCRATCH/logits_$n.f16" --quiet || fail=1
        if why=$(logits_ok "$SCRATCH/logits_$n.f16" "$GATE_WANT"); then
            echo "COMPLETE logits_$n: $GATE_WANT bytes"
        else
            echo "INCOMPLETE logits_$n: $why"; fail=1
        fi
    done

    if logits_ok "$SCRATCH/logits_wtram.f16" "$GATE_WANT" && logits_ok "$SCRATCH/logits_wtdir.f16" "$GATE_WANT"; then
        if cmp -s "$SCRATCH/logits_wtram.f16" "$SCRATCH/logits_wtdir.f16"; then
            ( cd "$SCRATCH" && md5sum logits_wtram.f16 logits_wtdir.f16 ) >"$LOGS/logits_md5.txt"
            cat "$LOGS/logits_md5.txt"
            echo "GATE-B wtram==wtdir IQ4_NL [33 toks, bitwise fp16]: PASS"
        else
            echo "GATE-B wtram==wtdir IQ4_NL: FAIL (complete artifacts differ)"; fail=1
        fi
    else
        echo "GATE-B wtram==wtdir IQ4_NL: FAIL (incomplete/missing artifacts)"; fail=1
    fi
}

if [ "$PHASE" = logits ]; then
    run_logits_gate
    echo "logits gate done: fail=$fail"
    exit $fail
fi

if [ "$PHASE" = phase1 ]; then
    run rowcheck_direct_iq4nl 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" --ple-io direct --ple-row-check && assert_rowcheck rowcheck_direct_iq4nl || fail=1
    run rowcheck_ram_iq4nl    900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" --ple-io ram    --ple-row-check && assert_rowcheck rowcheck_ram_iq4nl || fail=1

    for MODE in both hybrid-both; do
        run "gen_prod_${MODE}" 900 "$BIN_PROD" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" \
            --ids-file docs/ple/gpu/prompts_short.txt --mode "$MODE" --max-new 64 --quiet \
            && assert_gen "gen_prod_${MODE}" 2 || fail=1
        run "gen_wtram_${MODE}" 1800 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" --ple-io ram \
            --ids-file docs/ple/gpu/prompts_full.txt --mode "$MODE" --max-new 64 --quiet \
            && assert_gen "gen_wtram_${MODE}" 6 || fail=1
        run "gen_wtdir_${MODE}" 1800 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" --ple-io direct \
            --ids-file docs/ple/gpu/prompts_full.txt --mode "$MODE" --max-new 64 --quiet \
            && assert_gen "gen_wtdir_${MODE}" 6 || fail=1
    done

    for M in both hybrid-both; do
        if streams_equal "gen_wtram_${M}" "gen_wtdir_${M}"; then
            echo "GATE-A wtram==wtdir [$M, 6 prompts incl. 8192-tok]: PASS"
        else
            echo "GATE-A wtram==wtdir [$M]: FAIL"; fail=1
        fi
    done
    if streams_equal gen_prod_both gen_wtram_both 4 4; then
        echo "GATE-A prod==wtram [both, 2 short prompts]: PASS"
    else
        echo "GATE-A prod==wtram: FAIL"; fail=1
    fi
    if streams_equal gen_wtram_both gen_wtram_hybrid-both; then
        echo "GATE-A wtram nospec[both]==nospec[hybrid-both]: PASS"
    else
        echo "GATE-A wtram nospec across runs: FAIL"; fail=1
    fi

    run_logits_gate
    echo "phase1 done: fail=$fail"
    exit $fail
fi

if [ "$PHASE" = phase2-rows ] || [ "$PHASE" = phase2 ]; then
    run rowcheck_direct_q80  900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_Q80"  --ple-io direct --ple-row-check && assert_rowcheck rowcheck_direct_q80 || fail=1
    run rowcheck_ram_q80     900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_Q80"  --ple-io ram    --ple-row-check && assert_rowcheck rowcheck_ram_q80 || fail=1
    run rowcheck_direct_bf16 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_BF16" --ple-io direct --ple-row-check && assert_rowcheck rowcheck_direct_bf16 || fail=1

    # BF16 RAM full-model is ~53 GiB RSS on a 46 GiB host. If MemAvailable is low
    # the in-engine guard must reject explicitly; if it is high enough to pass the
    # guard, cap the attempt so an allocation/OOM failure stays bounded and is
    # still an explicit "RAM mode impossible" result.
    avail_kb=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    need_bytes=$((BF16_TABLE_BYTES + 2 * 1024 * 1024 * 1024))
    if [ $((avail_kb * 1024)) -lt "$need_bytes" ]; then
        echo "BF16 RAM probe: MemAvailable $((avail_kb / 1024)) MiB < $((need_bytes / 1024 / 1024)) MiB (+2 GiB headroom) — guard will reject"
        run ram_bf16_guard 420 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_BF16" --ple-io ram --ple-row-check
    else
        echo "BF16 RAM probe: MemAvailable $((avail_kb / 1024)) MiB passes the guard — capping attempt at 32 GiB cgroup memory"
        run ram_bf16_guard 420 systemd-run --user --collect --scope -p MemoryMax=34359738368 -p MemorySwapMax=0 -- \
            stdbuf -oL -eL "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_BF16" --ple-io ram --ple-row-check
    fi
    if grep -q "Use --ple-io direct" "$LOGS/ram_bf16_guard.log" 2>/dev/null; then
        echo "RAM BF16 guard: PASS (explicit MemAvailable rejection recorded)"
    elif grep -q "Failed to allocate pinned PLE buffer" "$LOGS/ram_bf16_guard.log" 2>/dev/null; then
        echo "RAM BF16 guard: PASS (bounded allocation failure recorded)"
    else
        echo "RAM BF16 guard: FAIL/UNEXPECTED (no explicit rejection in log)"; fail=1
    fi

    # Within-format identity for Q8_0 across I/O modes (strongest available Gate B
    # branch on this host; IQ4_NL prod branch is baseline-blocked, see `logits`).
    for n in q80ram q80dir; do
        if [ "$n" = q80ram ]; then io="--ple-io ram"; else io="--ple-io direct"; fi
        rm -f "$SCRATCH/logits_$n.f16"
        run "logits_$n" 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_Q80" $io \
            --ids-file docs/ple/gpu/prompts_short.txt --dump-logits "$SCRATCH/logits_$n.f16" --quiet || fail=1
        if why=$(logits_ok "$SCRATCH/logits_$n.f16" "$GATE_WANT"); then
            echo "COMPLETE logits_$n: $GATE_WANT bytes"
        else
            echo "INCOMPLETE logits_$n: $why"; fail=1
        fi
    done
    if logits_ok "$SCRATCH/logits_q80ram.f16" "$GATE_WANT" && logits_ok "$SCRATCH/logits_q80dir.f16" "$GATE_WANT"; then
        if cmp -s "$SCRATCH/logits_q80ram.f16" "$SCRATCH/logits_q80dir.f16"; then
            ( cd "$SCRATCH" && md5sum logits_q80ram.f16 logits_q80dir.f16 ) >"$LOGS/logits_q80_md5.txt"
            cat "$LOGS/logits_q80_md5.txt"
            echo "GATE-B q80ram==q80dir [33 toks, bitwise fp16]: PASS"
        else
            echo "GATE-B q80ram==q80dir: FAIL (complete artifacts differ)"; fail=1
        fi
    else
        echo "GATE-B q80ram==q80dir: FAIL (incomplete/missing artifacts)"; fail=1
    fi

    rm -f "$SCRATCH/logits_bf16dir.f16"
    run logits_bf16dir 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_BF16" --ple-io direct \
        --ids-file docs/ple/gpu/prompts_short.txt --dump-logits "$SCRATCH/logits_bf16dir.f16" --quiet || fail=1
    if why=$(logits_ok "$SCRATCH/logits_bf16dir.f16" "$GATE_WANT"); then
        echo "COMPLETE logits_bf16dir: $GATE_WANT bytes (direct-only; no RAM reference on this host)"
    else
        echo "INCOMPLETE logits_bf16dir: $why"; fail=1
    fi
    echo "phase2-rows done: fail=$fail"
    [ "$PHASE" = phase2 ] || exit $fail
fi

if [ "$PHASE" = phase2-gen ] || [ "$PHASE" = phase2 ]; then
    run gen_q80dir_both   900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_Q80" --ple-io direct \
        --ids-file docs/ple/gpu/prompts_full.txt --mode both         --max-new 64 --quiet && assert_gen gen_q80dir_both 6 || fail=1
    run gen_q80dir_hybrid 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_Q80" --ple-io direct \
        --ids-file docs/ple/gpu/prompts_full.txt --mode hybrid-both  --max-new 64 --quiet && assert_gen gen_q80dir_hybrid 6 || fail=1
    run gen_q80ram_both   900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_Q80" --ple-io ram \
        --ids-file docs/ple/gpu/prompts_full.txt --mode both         --max-new 64 --quiet && assert_gen gen_q80ram_both 6 || fail=1
    run gen_bf16dir_both  900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_BF16" --ple-io direct \
        --ids-file docs/ple/gpu/prompts_full.txt --mode both         --max-new 64 --quiet && assert_gen gen_bf16dir_both 6 || fail=1
    run gen_bf16dir_hybrid 900 "$BIN_WT" $GPU_ARGS --ple-gguf "$PLE_BF16" --ple-io direct \
        --ids-file docs/ple/gpu/prompts_full.txt --mode hybrid-both  --max-new 64 --quiet && assert_gen gen_bf16dir_hybrid 6 || fail=1

    if streams_equal gen_q80dir_both gen_q80dir_hybrid; then
        echo "GATE-A Q8_0 direct nospec[both]==nospec[hybrid-both]: PASS"
    else
        echo "GATE-A Q8_0 direct across runs: FAIL"; fail=1
    fi
    if streams_equal gen_q80dir_both gen_q80ram_both; then
        echo "GATE-A Q8_0 ram==direct [both, 6 prompts incl. 8192-tok]: PASS"
    else
        echo "GATE-A Q8_0 ram==direct: FAIL"; fail=1
    fi
    if streams_equal gen_bf16dir_both gen_bf16dir_hybrid; then
        echo "GATE-A BF16 direct nospec[both]==nospec[hybrid-both]: PASS"
    else
        echo "GATE-A BF16 direct across runs: FAIL"; fail=1
    fi
    echo "phase2-gen done: fail=$fail"
    [ "$PHASE" = phase2 ] || exit $fail
fi

if [ "$PHASE" = phase2 ]; then
    echo "phase2 done: fail=$fail"
    exit $fail
fi

echo "unknown phase $PHASE"; exit 2
