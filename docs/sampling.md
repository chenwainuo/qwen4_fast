# CUDA sampling contract

The Blackwell and IQ sampling paths select the **64 highest raw logits before applying penalties**. Only those tokens can be emitted by the sampler. This limit also applies to greedy decoding with penalties.

Use `top_k` from 0 through 64. The Python server defaults to 20 when the field is omitted. An explicit `0` keeps all 64 candidates for subsequent filtering. Values from 1 through 64 keep that many candidates after penalties. If a larger value reaches `build_sample_dist`, it has the same effect as 64. Neither `0` nor a larger value enables full-vocabulary sampling.

## Order of operations

1. The GPU selects the raw Top-64. Smaller token IDs win ties between identical scores.
2. For tokens seen in the prompt or output, the CPU divides positive logits by `repetition_penalty` and multiplies negative logits by it. For tokens already emitted, it then subtracts `presence_penalty + frequency_penalty * output_count`. Negative presence or frequency penalties can increase a score.
3. The CPU ranks the adjusted candidates again. At `temperature=0` it takes the highest score. Without penalties, greedy decoding can use the raw argmax directly.
4. At positive temperature the sampler applies `top_k`, temperature scaling and softmax. When `0 < min_p < 1` it drops probabilities below `min_p` times the maximum. When `0 < top_p < 1` it keeps the shortest prefix reaching `top_p` of the remaining mass. It normalizes the final probabilities before sampling.

For example, suppose the 64 highest scores lie between 9 and 10 and rank 65 scores 8.9. If the first 64 tokens have all appeared in the output and rank 65 has not, a presence penalty of 1.5 would make rank 65 the full-vocabulary winner. The GPU has already excluded it. A negative penalty that boosts a previously emitted token at rank 65 has the same limitation. Even `top_k=20` can therefore differ from a sampler that adjusts the whole vocabulary first.

## Verification

Both engines draw from the target with `sample_from_dist` and follow a draft only when it matches the draw. A single remaining candidate needs no random draw. The separate `spec_verify_sample` helper tests a deterministic draft and samples the remaining tokens on rejection. It treats draft probabilities of at least `1 - 1e-7` as certain. The CUDA engine loops do not call that helper.

Build [the test](../tests/check_topk.cu) from the repository root with the CUDA toolkit. The `cpu` mode supplies the raw Top-64 on the host and runs the production host functions without launching GPU kernels or loading weights.

```sh
nvcc -std=c++17 -O2 -arch=sm_86 -Icsrc tests/check_topk.cu -o check_topk
./check_topk cpu
```

The test compares a double-precision reference over all 248,320 logits with the same calculation restricted to the raw Top-64. It checks agreement and expected differences for `top_k` values 0, 20, 64, 65 and 128. At temperatures 0.5 and 1.3, fixed-seed trials check direct draws, draft acceptance, the distribution conditional on rejection and the combined output against the restricted reference. Drafts include the first, middle and last retained candidates and an excluded token. These are statistical regression checks, with a six-standard-deviation limit per count. They cannot prove equivalence for every input.

On a CUDA host, build for the device architecture and run `./check_topk` without arguments to include the actual Top-64 kernels. `./check_topk race` runs only the small kernel batch for race checking. Engine-level speculative parity requires separate inference runs.
