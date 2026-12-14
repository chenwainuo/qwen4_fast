# Reuse a Qwen4 GGUF trunk on CUDA IQ

If you already have a compatible Qwen4-35B-A3B GGUF v3 model, point the CUDA IQ engine at it directly. Rebuild `qwen4_fast_iq` first. No offline conversion or persistent packed copy of the trunk is needed. The existing Q4IQ commands and defaults still work.

## Start the server

The tested [GSQ-RCO IQ3_XXS file](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/blob/5ad37d0645bfce69cab202c1077fad1243e25bed/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf) contains the whole 40-layer trunk despite its split filename. For models with trunk tensors across multiple shards, keep the matching numbered files together. Use the first shard as the entry point.

```sh
TRUNK=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
MODELS="$HOME/.qwen4_fast/models"
python3 tools/serve.py --models-dir "$MODELS" --track iq3_xxs --iq-model "$TRUNK"
```

The server still uses these assets under `$MODELS`.

- `tokenizer-compat/`
- `iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` for PLE
- `iq3_xxs/dflash2_q4.q4iq` for the draft model

An explicit `--iq-model` selects CUDA IQ. With `--track auto`, it uses the IQ3_XXS profile defaults. Specify `--track ud_iq4_xs` for that profile. To choose a different PLE path, pass it to the native engine directly.

```sh
./qwen4_fast_iq --model "$TRUNK" \
  --ple-gguf "$MODELS/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
  --dflash "$MODELS/iq3_xxs/dflash2_q4.q4iq" \
  --expert-profile profiles/expert_profile_q4ep.bin --serve-stdin
```

## Prefill chunk size

Omit `--pf-chunk` to keep the CUDA IQ engine's automatic choice, which depends on the VRAM tier and, on larger GPUs, the requested context limit. To override it, use `4096` or `8192` with either a GGUF or a Q4IQ trunk. The example reuses `MODELS` and `TRUNK` from [Start the server](#start-the-server).

```sh
python3 tools/serve.py --models-dir "$MODELS" --iq-model "$TRUNK" --max-seq 16384 --pf-chunk 8192
```

Check the native startup log for `pf_chunk=8192`. The server rejects this override with Metal, NVFP4 or `--engine-cmd`. For a custom CUDA IQ command, put the flag inside the command string.

## What changes at startup

The engine detects GGUF by magic, reads expert projections sequentially and places the slices into aligned per-expert records in the existing host layer buffer. Selected tensors are converted and indexer projections combined during loading. Packing and device placement then use the existing IQ path. This repeats on each launch, so cold startup may take longer. Windows uses the pinned embedding fallback for GGUF.

This loader targets the Qwen4 tensor names, shapes, PLE metadata and supported GGML types used by this engine. It skips optional MTP tensors. The dedicated NVFP4 engine, Metal, automatic downloads and the draft model format are unchanged.

## Check a model against an existing pack

```sh
g++ -std=c++17 -O3 -Icsrc tests/test_gguf_trunk.cpp -o test_gguf_trunk
./test_gguf_trunk
./test_gguf_trunk "$TRUNK" /path/to/matching.q4iq
```

The first command after compilation runs synthetic fixtures without a GPU. The second checks named entries against a Q4IQ packed from the same weights.
