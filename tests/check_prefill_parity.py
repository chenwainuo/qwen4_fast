"""Compare greedy hybrid outputs across IQ prefill sizes on one GPU.

Pass the binary and model arguments as for check_prefix_cache.py. Allow at
least 20498 tokens. This checks observable outputs and cache accounting,
not internal draft state.
"""
import random
import sys

from check_prefix_cache import check_counts, make_prompt, run_gen


def check(engine_args):
    requests = [make_prompt(n, tail_seed=n) for n in (4097, 4160, 4161, 6143, 6144)]
    requests += [make_prompt(4844, tail_seed=31), make_prompt(5376, tail_seed=107)]
    # The 4096 midpoint inside the final batch is not a new cache slot.
    requests += [make_prompt(n, tail_seed=1001) for n in (13000, 13000, 13064)]
    requests.append(random.Random(20482).choices(range(200, 59000), k=20482))

    for chunk in (4096, 8192):
        flags = ["--pf-chunk", str(chunk), "--prefix-cache-slots", "4"]
        streams, err = run_gen(engine_args, flags, requests)
        reused = [0] * len(requests)
        reused[-3:-1] = [12288 if chunk == 4096 else 8192] * 2
        expected = [(r, len(ids) - r) for r, ids in zip(reused, requests)]
        check_counts(err, expected)
        if len(streams) != len(requests) or not all(streams):
            raise AssertionError(f"PF{chunk}: expected {len(requests)} nonempty streams, got {len(streams)}")
        if streams[-4] != streams[-3]:
            raise AssertionError(f"PF{chunk}: cold and repeated prompt outputs differ")
        if chunk == 4096:
            reference = streams
        else:
            for ids, a, b in zip(requests, reference, streams):
                if a != b:
                    raise AssertionError(f"PF4096/PF8192 differ for {len(ids)} tokens: {a} vs {b}")
    print(f"PASS {len(requests)} PF4096/PF8192 pairs including repeat and append")


if __name__ == "__main__":
    check(sys.argv[1:])
