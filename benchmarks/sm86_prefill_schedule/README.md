# RTX 3080 Ti: hot expert metadata scheduling

Measured 2026-12-12 against upstream `a44fa901c0f0b97e86931e35d5fd399c8128d4fd` and the scheduling change in `55e8664`. The 40-token short prompt is unchanged within measurement noise; the 1,901–2,000-token document/code cases improved prefill by 6.6–12.3%. At 40,962 tokens, the median improvement across the three modes is 3.25% (each mode compares medians of three runs). Decode medians range from -1.90% to +1.49% across the 16 matching cases. These are single-GPU results; other architectures were not physically tested.

**Setup:** NVIDIA GeForce RTX 3080 Ti 12 GB, driver 620.85.02; CUDA 13.5, GCC 14.3.1, sm_86, `-O3 --use_fast_math`. Both binaries use the upstream IQ engine and the same temporary `pf_chunk=8192` adjustment for the 10–15 GiB tier (upstream default 4096); the only other source difference is the metadata scheduling patch. PLE uses upstream RAM mode with IQ4_NL table, IQ3_XXS model, Q4 DFlash2 drafter, expert profile, INT8 KV, `max_seq=131072`, and 192 MiB VRAM reserve. No control vector was passed.

- Original binary SHA-256: `166aeb4588b2ba8e3974f7dee03d18b738e1a3a2386bfbb9b9bcb8cd85151dac`
- Patched binary SHA-256: `80042040f3d47cb63a1e2c1ff23550991ca6296a5071a218a2e277008134e2dd`

**Method:** 16 prompt/mode/length cases, three runs per binary (96 total), in process order old/new, new/old, old/new with 10 seconds between processes. Requests within each process were separated by two seconds. Greedy temperature 0, stop ID 248046; each request resets prefill. Short is a 40-token question; medium cases are real README and source excerpts; 8K uses the benchmark manual; 40K uses a manual-based prompt. The 8K hybrid 768-token case provides a longer decode. Prefill and decode are engine-reported tokens/s; TTFT is measured by the client from sending the request to receiving the first streamed token. Accept is the engine-reported average; nospec reports 1.0. Values below are per-binary medians, matched by prompt and mode.

The [raw scalar rows](matrix.csv) include every run, output length, timing, acceptance and complete generated-token SHA-256. Every matching old/new case has identical hashes; for the five prompts with all three modes, nospec, DFlash2 and hybrid also match token-for-token in each binary. The additional 10-prompt × three-mode stock board on the patched binary reports **COMPLETE=PASS**, with exact speculative parity; its [verification](stock-board.json) records generated lengths. Both checks use pf8192 on this GPU. Full logs and input IDs are retained in the local evaluation directory `qwen4-prefill-tuning-20261212/generic/`.

| Prompt | Input | Mode | Output | Prefill old → new | Decode old → new | TTFT old → new (s) | Accept old → new |
|---|---:|---|---:|---:|---:|---:|---:|
| long40k | 40962 | dflash2 | 384 | 5217.4 → 5386.8 (+3.25%) | 262.6 → 262.0 | 7.855 → 7.607 | 2.775 → 2.775 |
| long40k | 40962 | hybrid | 384 | 5213.3 → 5382.4 (+3.24%) | 262.4 → 264.8 | 7.860 → 7.613 | 2.775 → 2.775 |
| long40k | 40962 | nospec | 384 | 5225.2 → 5398.0 (+3.31%) | 137.8 → 138.1 | 7.843 → 7.592 | 1.000 → 1.000 |
| long8k | 7799 | dflash2 | 256 | 5333.1 → 5521.6 (+3.53%) | 304.9 → 304.8 | 1.465 → 1.417 | 3.312 → 3.312 |
| long8k | 7799 | hybrid | 256 | 5329.1 → 5514.7 (+3.48%) | 309.5 → 308.6 | 1.467 → 1.421 | 3.269 → 3.269 |
| long8k | 7799 | hybrid | 768 | 5322.2 → 5515.2 (+3.63%) | 329.1 → 327.2 | 1.469 → 1.420 | 3.845 → 3.845 |
| long8k | 7799 | nospec | 256 | 5394.7 → 5565.5 (+3.17%) | 137.1 → 136.5 | 1.451 → 1.404 | 1.000 → 1.000 |
| medium_code | 1901 | dflash2 | 256 | 4239.2 → 4725.6 (+11.47%) | 269.5 → 270.4 | 0.449 → 0.403 | 2.667 → 2.667 |
| medium_code | 1901 | hybrid | 256 | 4177.6 → 4689.1 (+12.24%) | 273.4 → 273.2 | 0.456 → 0.406 | 2.667 → 2.667 |
| medium_code | 1901 | nospec | 256 | 4426.4 → 4727.6 (+6.80%) | 143.3 → 142.1 | 0.430 → 0.403 | 1.000 → 1.000 |
| medium_doc | 2000 | dflash2 | 256 | 4180.3 → 4693.3 (+12.27%) | 342.1 → 338.9 | 0.479 → 0.427 | 3.657 → 3.657 |
| medium_doc | 2000 | hybrid | 256 | 4263.3 → 4768.3 (+11.85%) | 343.6 → 343.2 | 0.471 → 0.420 | 3.657 → 3.657 |
| medium_doc | 2000 | nospec | 256 | 4269.5 → 4551.5 (+6.60%) | 140.3 → 140.0 | 0.470 → 0.440 | 1.000 → 1.000 |
| short | 40 | dflash2 | 128 | 770.7 → 769.8 (-0.12%) | 268.4 → 272.4 | 0.052 → 0.052 | 2.745 → 2.745 |
| short | 40 | hybrid | 128 | 743.5 → 745.0 (+0.20%) | 300.1 → 294.4 | 0.054 → 0.054 | 2.745 → 2.745 |
| short | 40 | nospec | 128 | 614.3 → 613.5 (-0.13%) | 128.2 → 129.3 | 0.066 → 0.066 | 1.000 → 1.000 |

## Next experiments

The prior 40K phase profile identified MoE and QSA as the largest opportunities. Test overlap of the shared expert with routing during prefill, and compare QSA projection scheduling, with exact parity checks. An INT8 attention-product experiment may be worthwhile, but changes numerics and requires accuracy/KLD validation before merging. These alternatives were not measured as part of this receipt.
