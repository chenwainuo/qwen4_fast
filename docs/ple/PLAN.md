# CUDA IQ PLE implementation and acceptance

Scope is the external n-gram GGUF table on qwen4_fast_iq. Keep existing launches in RAM mode by default.

1. Add --ple-io ram|direct for IQ4_NL. In Linux direct mode keep a file descriptor and bounded batch staging buffers, read only requested rows, bypass the page cache using appropriately aligned direct I/O. Preserve hash, prompt history, prefill, decode and speculative verification semantics. Report unsupported I/O explicitly. Preserve Windows builds.
2. After validating stage 1, validate the actual GGUF tensor metadata and dispatch BF16, Q8_0 and IQ4_NL with format-correct row stride and decode. Both I/O modes must work.
3. Verify independent row reference, malformed inputs, same-format RAM/direct exact results, deterministic nospec/dflash2/hybrid board and long-context parity, quality and CUDA resource gates per AGENTS.md. Record reproducible commands, hardware, RAM residency and actual logs. Never infer an unrun result.
4. Commit incremental work, tests and implementation report locally. Keep production binary intact. Record original GPU process and restart command before stopping it, limit downtime to GPU checks, restore original service and verify an authenticated request.
