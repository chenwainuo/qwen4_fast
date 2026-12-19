#!/usr/bin/env bash
# Build a qwen4_fast engine stamped with its build identity:
#   <fork-owner>-<YYMMDD build date>-<short HEAD>-<branch>[-dirty]
# e.g. local-261219-754cbb6-dev
#
#   tools/build_iq.sh                  # IQ engine   -> ./qwen4_fast_iq  (sm_86)
#   tools/build_iq.sh --blackwell      # Blackwell   -> ./qwen4_fast     (sm_120a)
#   tools/build_iq.sh /tmp/engine      # custom output path
#
# Overrides: QWEN4_FORK_OWNER, NVCC, CCBIN, ARCH.
# A plain nvcc build without -DQWEN4_BUILD_VERSION reports "unknown", never a
# stale version, so the stamp cannot lie about what a binary was built from.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."

NVCC="${NVCC:-/opt/cuda-12.8/bin/nvcc}"
CCBIN="${CCBIN:-/usr/bin/g++-13}"
OWNER="${QWEN4_FORK_OWNER:-local}"

engine=iq
out=""
for arg in "$@"; do
    case "$arg" in
        -b|--blackwell) engine=blackwell ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) out="$arg" ;;
    esac
done

if [ "$engine" = blackwell ]; then
    src=csrc/engine.cu
    lib=-lcublasLt
    arch="${ARCH:-sm_120a}"
    extra=(-Xcompiler -fopenmp)
    [ -n "$out" ] || out=qwen4_fast
else
    src=csrc/engine_iq.cu
    lib=-lcublas
    arch="${ARCH:-sm_86}"
    extra=()
    [ -n "$out" ] || out=qwen4_fast_iq
fi

version="${OWNER}-$(date +%y%m%d)-$(git rev-parse --short HEAD)-$(git rev-parse --abbrev-ref HEAD)"
# Only the compiled sources decide "dirty": unrelated worktree edits must not
# make a clean engine build look modified.
git diff --quiet HEAD -- csrc 2>/dev/null || version="${version}-dirty"

echo "[build] $src -> $out (arch=$arch)"
echo "[build] version=$version"
"$NVCC" -ccbin "$CCBIN" -O3 -std=c++17 --use_fast_math -Icsrc \
    -arch="$arch" -DQWEN4_BUILD_VERSION="\"$version\"" \
    "${extra[@]}" "$src" -o "$out" "$lib"
echo "[build] done: $out"
