#!/usr/bin/env bash
# Bounded diagnosis of --dump-logits on a hybrid-offload engine build.
# A 2-token prompt is the smallest input that still drives the exact-path MoE;
# on the 12 GB profile every build before the PoolGuard fix spins in
# k_hybrid_wait_cpu_iq while the host MoE pool sleeps. The sampler records GPU
# utilization/memory and the engine thread-state mix so the hang is
# distinguishable from a slow model load.
#   usage: diag_dump_logits.sh <binary> <out.f16> [timeout_s]
set -uo pipefail
cd "$(dirname "$0")/../../.." || exit 2
BIN="${1:?usage: diag_dump_logits.sh <binary> <out.f16> [timeout_s]}"
OUT="${2:?}"
TMO="${3:-240}"
MDL=/home/vincenty/.qwen4_fast/models/iq3_xxs
GPU_ARGS="--model $MDL/qwen4_iq.q4iq --dflash $MDL/dflash2_q4.q4iq --expert-profile /home/vincenty/qwen4_fast/profiles/expert_profile_q4ep.bin --max-seq 131072 --kv int8 --vram-reserve-mb 192"
PLE_IQ4NL="$MDL/Qwen4-35B-A3B-ngram-IQ4_NL.gguf"
ENGINE_LOG="${OUT%.f16}.engine.log"

rm -f "$OUT"
timeout "$TMO" "$BIN" $GPU_ARGS --ple-gguf "$PLE_IQ4NL" --ids "9707,1879" \
    --dump-logits "$OUT" --quiet >"$ENGINE_LOG" 2>&1 &
tpid=$!
ep=""
max_util=0; max_mem=0; states=""; last_states=""
find_engine_pid() { # argv[0] is the absolute binary path
    local p
    for p in /proc/[0-9]*; do
        if [ -r "$p/cmdline" ] && tr '\0' '\n' 2>/dev/null < "$p/cmdline" | head -n1 | grep -qxF "$BIN"; then
            echo "${p#/proc/}"; return 0
        fi
    done
    return 1
}
while kill -0 "$tpid" 2>/dev/null; do
    if [ -z "$ep" ] || [ ! -r "/proc/$ep/status" ]; then ep=$(find_engine_pid); fi
    if [ -n "$ep" ] && [ -r "/proc/$ep/status" ]; then
        IFS=', ' read -r util mem < <(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null)
        [ -n "${util:-}" ] && [ "$util" -gt "$max_util" ] 2>/dev/null && max_util=$util
        [ -n "${mem:-}" ]  && [ "$mem" -gt "$max_mem" ] 2>/dev/null && max_mem=$mem
        states=$(awk '{print $3}' /proc/"$ep"/task/*/stat 2>/dev/null | sort | uniq -c | tr -s ' \n' ' ')
        [ -n "${states// /}" ] && last_states="$states"
    fi
    sleep 2
done
wait "$tpid"; rc=$?
size=$(stat -c %s -- "$OUT" 2>/dev/null || echo missing)
want=$((16 + 2 * 248320 * 2))
echo "DIAG binary=$BIN rc=$rc timeout=${TMO}s out_size=$size (want $want)"
echo "DIAG max_gpu_util=${max_util}% max_gpu_mem=${max_mem}MiB last_engine_thread_states=[${last_states% }] (R=running S=sleeping)"
echo "DIAG engine_log=$ENGINE_LOG (tail below)"
tail -3 "$ENGINE_LOG" 2>/dev/null | sed 's/^/  | /'
if [ "$rc" = 124 ]; then
    echo "DIAG VERDICT: HANG at ${TMO}s bound — engine alive with GPU loaded and host threads asleep (hybrid CPU-MoE pool not serviced)"
elif [ "$rc" = 0 ] && [ "$size" = "$want" ]; then
    echo "DIAG VERDICT: COMPLETE — dump finished with exact artifact size"
else
    echo "DIAG VERDICT: ABNORMAL EXIT rc=$rc size=$size"
fi
exit "$rc"
