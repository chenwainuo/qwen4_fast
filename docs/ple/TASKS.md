# PLE acceptance task checklist (docs/ple/PLAN.md)

Stage 1 — `--ple-io ram|direct` for IQ4_NL
- [x] `csrc/ple_table_iq.hpp`: GGUF metadata parse + validation + CPU row resolution + O_DIRECT reader
- [x] CPU test `tests/ple_row_check.cpp` passes (malformed inputs, direct-vs-buffered row bytes,
      tree row resolution, golden decode parity) — runnable while production service is up
- [x] Python golden reference `tools/ple_row_golden.py` produced for IQ4_NL (+Q8_0/BF16)
- [x] Engine: `--ple-io` flag, direct-mode staging, staged lookup kernel, mega-graph split in direct mode
- [x] GPU: RAM↔direct byte-identical row check + board parity (nospec/dflash2/hybrid, temp=0) + logits dump parity
- [x] RAM residency recorded (RAM mode vs direct mode RSS)
- [x] Stage-1 GPU evidence committed

Stage 2 — metadata validation + BF16/Q8_0/IQ4_NL dispatch (both I/O modes)
- [x] GGUF metadata validated in both modes (name/type/dims/rows/size); unsupported → explicit error
- [x] RAM-mode feasibility guard (MemAvailable) with explicit error
- [x] Q8_0 + BF16 golden references produced
- [x] Direct-mode end-to-end runs for Q8_0 and BF16 (parity gates per available references)
- [x] `--ple-row-check` GPU decode vs CPU decode vs Python golden for each format
- [x] RAM-mode BF16/Q8_0: record hardware situation on this host (46 GB RAM) explicitly
- [x] Stage-2 GPU evidence committed

Cross-cutting gates (AGENTS.md)
- [x] Gate A: deterministic nospec/dflash2/hybrid 0-diff on six tested prompts up to 8192 tokens
- [ ] Gate B: quality evidence (bitwise logit identity prod-binary ↔ worktree-ram ↔ worktree-direct)
- [ ] Gate C: cuobjdump STACK: 0 on changed kernels (sm_86; fatbin sm_80/86/89/90/120 builds like CI)
- [x] Windows build preservation + direct mode implemented (`FILE_FLAG_NO_BUFFERING` PleDirect port, 2026-12-15; CPU row-check + replay + GPU row-check PASS on sm_120); remaining: Gate B bitwise prod↔direct logits on Windows
- [x] Original binary retained; service restored and chat request verified
- [x] Local implementation checkpoints recorded

See ACCEPTANCE.md for the exact local sign-off scope and the open release gates.
