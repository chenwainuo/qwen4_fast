# Experimental two-GPU IQ inference

Build the IQ binary from source for both visible devices. This path targets two 12 GB RTX 3060s on Linux. Use a local filesystem with direct I/O support for the PLE file. Start with the normal IQ model and DFlash2 arguments and add `--split-layers --ple-io direct --no-prefix-cache --tree-stop-p 0.22`. The last option sets the adaptive draft threshold used by the 12 GB hybrid path.

The first 20 layers run on CUDA device 1. Device 0 owns layers 20 through 39, all five DFlash taps and the output head. Both devices must fit their local experts in VRAM. Each device loads only what it executes: device 1 loads the dense weights, PLE projections and state/KV allocations for layers 0 through 19, and device 0 loads those for layers 20 through 39 plus the output head, the DFlash2 drafter and its codebooks. The embedding table is pinned once by device 1 and device 0 maps the same pages. The remaining scratch buffers are still per device. CUDA events order copies through pinned host memory, so the devices do not need peer access. During multi-chunk prefill, device 1 can process the next chunk while device 0 finishes the current chunk. Only layer 1 reads the mapped PLE buffer. Once its lookup finishes, the host can prepare rows for the next chunk while the GPU processes the remaining layers. Chunks of up to 64 tokens also transfer Q8 activations for the exact path. Decode still runs the two stages in sequence.

Use matching devices with the same prefill chunk size, KV format and eight-token verification width. Simulated VRAM limits are unsupported. The default single-device path remains available by omitting `--split-layers`.

To reuse a prefix across requests in one engine process, replace `--no-prefix-cache` with `--prefix-cache-slots 2`. Each device saves its recurrent state at the same chunk boundary. A hit requires both devices to match the input prefix and position. The engine processes at least one remaining token and reports the reused and prefilled token counts on stderr. Each slot uses pinned host memory on both sides of the split.

Run the regression with the server stopped and both GPUs available. Set `MODEL_DIR` to the directory that contains `iq3_xxs` and `tokenizer-compat`.

```sh
python3 tests/check_split_layers.py --bin ./qwen4_fast_iq \
  --model "$MODEL_DIR/iq3_xxs/qwen4_iq.q4iq" \
  --ple-gguf "$MODEL_DIR/iq3_xxs/Qwen4-35B-A3B-ngram-IQ4_NL.gguf" \
  --dflash "$MODEL_DIR/iq3_xxs/dflash2_q4.q4iq" \
  --tokenizer "$MODEL_DIR/tokenizer-compat"
```

The test first rejects unsupported configurations. It then compares every generated token against single-device greedy decoding on four board prompts and three longer prompts. The 8,193-token case reuses the first bridge slot for a one-token tail after two full chunks. The cache test checks a cold request, a hit in each decoding mode and a miss on a different prompt.
