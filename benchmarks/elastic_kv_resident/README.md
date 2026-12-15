# ElasticKV resident cache on an RTX 5080

## Setup

Windows, RTX 5080 16 GiB, CUDA 12.8, sm_120a. Local Qwen4 v2 UD graft Q4IQ trunk, DFlash2 Q4, INT8 KV, direct SSD PLE, shipped expert profile, 2,304 MiB VRAM reserve, 4,096 MiB pinned KV budget, four prefix slots and a 2,048-token prefill chunk. Both configurations use the same CUDA IQ binary. The VRAM budget includes the resident pool. Each comparison holds the budget and GPU expert count constant.

## Code prompt

The input is a chat request containing a local source excerpt. For each length and configuration, a fresh process runs three rounds of the same prompt. Each round runs nospec, DFlash2 and then hybrid. The first nospec request starts without a cached prefix. The following eight requests reuse all but the last input token. All requests produce 128 tokens. The decode columns are medians of three engine-reported rates per mode. First-token latency measures one initial request per process after model load, so it is particularly sensitive to system load and file caching.

| Input tokens | KV MiB | Resident tokens/layer | GPU experts | First token, s | DFlash2 tok/s | Hybrid tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 32769 | 128 | 0 | 8448 | 53.47 | 181.9 | 177.7 |
| 32769 | 128 | 8192 | 8448 | 29.11 | 247.1 | 237.3 |
| 65537 | 512 | 0 | 8118 | 42.09 | 241.6 | 242.9 |
| 65537 | 512 | 16384 | 8118 | 22.07 | 318.5 | 319.2 |

All 18 paired outputs match token for token across configurations. The three modes also agree within each configuration. [Per-request log](code.csv) includes input and output hashes. Each length uses one prompt, with the cache disabled first. These observations describe repeated-prefix decode on this machine. They do not predict end-to-end speed on other prompts, context lengths or hardware.

## Reproduce

Build the IQ engine and follow [the guide](../../docs/elastic-kv.md). Set `QWEN4_IQ_BIN`, `QWEN4_TEST_MODEL`, `QWEN4_TEST_PLE`, `QWEN4_TEST_DFLASH` and `QWEN4_TEST_TOKENIZER`. Run from the repository root with fresh output paths.

```bash
for config in "32769 128 8192" "65537 512 16384"; do
  set -- $config
  python tests/check_elastic_resident.py --engine "$QWEN4_IQ_BIN" \
    --lengths "$1" --vram "$2" --tokens 128 --output "off-$1.jsonl"
  python tests/check_elastic_resident.py --engine "$QWEN4_IQ_BIN" \
    --lengths "$1" --vram "$2" --tokens 128 --resident "$3" \
    --reference "off-$1.jsonl" --output "on-$1.jsonl"
done
```

## Other checks

The timing, parity and GSM8K runs used no SSD tier for KV. They preceded a fix to SSD eviction during prefill. The separate SSD regression was reproduced with the old eviction logic, then rerun with the fix. The new test checks that a fault for one layer never unmaps a later layer's write pages. The standalone pager stress test also verified 5,120 sampled pages across ten layers at 1,048,576 positions. This checks storage integrity only.

- [Greedy parity](parity.csv) compares the resident build with the static d0e0fcf engine. The 20 cases include five local prompts and 15 boundary or prefix cases up to 8,193 input tokens. The resident runs use nospec, DFlash2 and hybrid with zero and four prefix slots. All 120 results match. The 128 MiB budget and 8,192-token pool match the shorter code run.
- [GSM8K](gsm8k.csv) with the same 128 MiB budget, 8,192 resident tokens and DFlash2 scored 196/200 using `tools/eval_accuracy.py` and a 512-token output limit. This is a short-prompt quality check. The code runs exercise long-context cache behavior.
- [CUDA resource usage](kernels.csv) from `cuobjdump --dump-resource-usage` shows zero stack and local bytes for the three cache kernels and the resident INT8 attention specialization on sm_86, sm_89 and sm_120a. The first two targets were compile-only. The same 19 unrelated specializations use stack on sm_120a as in cb7d794.
