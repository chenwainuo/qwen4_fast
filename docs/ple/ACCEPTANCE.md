# PLE acceptance on Linux and RTX 3080 Ti

The five phase2-gen runs completed with exit code zero. Independently parsed both token lists per prompt and compared across runs. For each format, all six prompts (up to 8192 input tokens) produced 64 matching tokens for nospec, dflash2 and hybrid in direct mode. Q8_0 RAM also matched direct. IQ4_NL RAM/direct matched in the earlier six-prompt runs. The CPU golden checks, 1500 random direct-read batches and artifact rejection self-test passed.

For 33 input tokens, each complete logits file contained 16,389,136 bytes. IQ4_NL RAM/direct SHA-256 was bca009f8e1a7caa34fdb59e0af0e8caf44deb78d33a27d0ba8c8c0d0841ce749. Q8_0 RAM/direct was b5f351277278b16353a5f5ab501b22f67891c9b57725ac3fe34d7d670b3cb53e. BF16 direct produced the expected size and passed the GPU vs CPU row comparison. The production dump timed out. Full BF16 RAM exceeded available memory.

Measured process peaks during the logits runs (KiB) were 24,095,968 RAM and 14,234,320 direct for IQ4_NL, and 34,075,928 RAM and 13,975,048 direct for Q8_0. The changed lookup kernel had zero stack and zero local bytes on sm_86. This signs off the tested Linux/sm_86 features. Windows builds, other GPU architectures, 128K prompt parity and a full external accuracy/KLD benchmark are outside the evidence collected here.

The original pf8192 service returned a successful chat completion after the final test window.

IQ4_NL direct used NVMe. Q8_0 and BF16 used SAS SSD. See the [GPU logs](gpu/logs/).
