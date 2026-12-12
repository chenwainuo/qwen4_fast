# IQ prefix reuse on RTX 3080 Ti

Run the CUDA IQ binary with `--serve-stdin --prefix-cache-slots 4`. When using
`tools/serve.py --engine-cmd`, place these flags inside the engine command.
The cache is opt-in. Use `--no-prefix-cache` to disable it. Each slot needs
about 73 MiB of pinned host RAM with DFlash2. The slots share one live GPU
KV buffer. A different conversation can evict the whole chain.

The engine saves the last existing chunk boundary strictly before the end
of the prompt. A prompt of exactly one chunk produces no checkpoint. Use
`--pf-chunk 4096` or `--pf-chunk 8192` to override automatic sizing. The
stderr line reports the exact number of reused and freshly processed tokens.
Run `python3 tests/check_prefix_cache.py ./qwen4_fast_iq <engine arguments>`
with the model, PLE, DFlash2 and KV flags to check repeat, append, branch
and early divergence on a GPU.

## Local acceptance on 2026-12-12

The [paired log](rtx3080ti_prefix_cache.tsv) uses a44fa90 as the base,
IQ3_XXS, IQ4_NL RAM PLE, DFlash2, 131072 INT8 KV, 192 MiB reserve and
a 12 GB sm_86 card. The 4096 chunk run used the same ordered requests in two
fresh processes, first with zero slots and then with four. TTFT includes
writing GEN_S and reading the first T line, excluding model load and
tokenization. Each entry is one observation. Temperature was zero with
32 output tokens. Output IDs were compared directly before hashing.
The separate GPU regression above checks 8192-token chunks.

The first four prompts use PROMPTS_BOARD from tools/bench_iq_3090_4070.py
with thinking disabled. Longer cases use the tokenized string
`Read this file and explain the server.\n` followed by separately tokenized
tools/serve.py truncated to the listed total length. Tool and repeat use
8950 tokens. Extend appends `\nTool output: 4 tests passed. Summarize.`.
Short appends ID 9707 to the first 8192 tokens. Long advances to 16510
tokens. Rewind replaces everything after 8192 with IDs 201 through 205.
Changed replaces the first ID with 87. All test inputs are synthetic.
