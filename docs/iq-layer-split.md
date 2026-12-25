# Experimental two-GPU IQ inference

Build the IQ binary from source for both visible devices. This path targets two 12 GB RTX 3060s on Linux. Use a local filesystem with direct I/O support for the PLE file. Start with the normal IQ model and DFlash2 arguments and add `--split-layers --ple-io direct --no-prefix-cache --tree-stop-p 0.22`. The last option sets the adaptive draft threshold used by the 12 GB hybrid path.

The first 20 layers run on CUDA device 1. Device 0 owns layers 20 through 39, all five DFlash taps and the output head. Both devices must fit their local experts in VRAM. Dense weights, scratch buffers and cache allocations are duplicated. CUDA events order copies through pinned host memory, so the devices do not need peer access. The stages run sequentially for each batch.

Use matching devices with the same prefill chunk size, KV format and eight-token verification width. Prefix checkpoints and simulated VRAM limits are unsupported. The default single-device path remains available by omitting `--split-layers`.

Run the regression with the server stopped and both GPUs available. Set `MODEL_DIR` to the directory that contains `iq3_xxs` and `tokenizer-compat`.

```sh
python3 tests/check_split_layers.py --bin ./qwen4_fast_iq \
  --model "$MODEL_DIR/iq3_xxs/qwen4_iq.q4iq" \
  --ple-gguf "$MODEL_DIR/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
  --dflash "$MODEL_DIR/iq3_xxs/dflash2_q4.q4iq" \
  --tokenizer "$MODEL_DIR/tokenizer-compat"
```

The test first rejects unsupported configurations. It then compares every generated token against single-device greedy decoding on four board prompts and two longer prompts, including a multi-chunk prefill.
