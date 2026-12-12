#!/usr/bin/env bash
# Run one bounded GPU test command with the production systemd service stopped.
# The service is restarted by an EXIT/INT/TERM trap and a loopback chat
# completion is verified even when the GPU command fails or times out.
#   usage: with_service_window.sh <name> <timeout_s> <cmd...>
set -uo pipefail
SVC=qwen4-pf8192-restored.service
LAUNCH=/mnt/ssassd/Projects/qwen4_fast/run-iq3-xxs-gsq-rco-128k-pf8192.sh
NAME="${1:?usage: with_service_window.sh <name> <timeout_s> <cmd...>}"
TMO="${2:?}"
shift 2
LOG="/mnt/ssassd/build-cache/tmp/opencode/ple-window-${NAME}.log"

chat_ok() {
    curl -fs --max-time 90 -H 'Content-Type: application/json' \
        -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"hello"}],"max_tokens":1,"temperature":0}' \
        http://127.0.0.1:8080/v1/chat/completions | \
        python3 -c 'import json, sys; r = json.load(sys.stdin); assert r["object"] == "chat.completion" and r["choices"][0]["message"]["role"] == "assistant" and r["usage"]["completion_tokens"] > 0; print("chat.completion tokens:", r["usage"]["completion_tokens"])' 2>/dev/null
}

restore() {
    local rc=$?
    trap - EXIT INT TERM
    echo "[window] restoring $SVC"
    # A transient systemd-run unit is unloaded when stopped; recreate it with the
    # recorded name/command if `systemctl start` cannot find it.
    if ! systemctl --user start "$SVC" 2>/dev/null; then
        echo "[window] transient unit gone after stop — recreating from $LAUNCH"
        local -a launch_env=()
        if [ -n "${QWEN4_API_KEY:-}" ]; then launch_env+=(--setenv=QWEN4_API_KEY); fi
        systemd-run --user "${launch_env[@]}" --unit "${SVC%.service}" "$LAUNCH" || { echo "[window] ERROR: recreate failed"; exit 91; }
    fi
    local i ok=0
    for i in $(seq 1 30); do
        if chat_ok; then ok=1; break; fi
        sleep 3
    done
    if [ "$ok" = 1 ]; then
        echo "[window] RESTORE OK: loopback chat completion works"
    else
        echo "[window] RESTORE FAILURE: chat did not complete after restart"; rc=90
    fi
    exit "$rc"
}
trap restore EXIT INT TERM

echo "[window] stopping $SVC for bounded GPU window (${TMO}s)"
systemctl --user stop "$SVC" || exit 92
for _ in $(seq 1 45); do
    if ! curl -s -o /dev/null --max-time 1 http://127.0.0.1:8080/v1/models; then
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
        [ "${used:-99999}" -lt 1024 ] && break
    fi
    sleep 2
done
echo "[window] GPU now: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
echo "[window] running: $*"
timeout "$TMO" "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
echo "[window] command rc=$rc (log $LOG)"
exit "$rc"
