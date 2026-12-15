# ElasticKV for CUDA IQ

ElasticKV allocates attention cache pages as a sequence grows. Run a locally built `qwen4_fast_iq` with `tools/serve.py`. The default cache stays static. The Metal and native NVFP4 engines do not implement this mode.

## Start a local server

Use the existing IQ model directory, PLE table, tokenizer and optional drafter. Rebuild the IQ engine from this branch before starting the server.

```bash
python tools/serve.py --track iq3_xxs --kv int8 --dynamic-ctx \
  --kv-vram-mb 512 --kv-ram-mb 4096 --port 8080
```

For disk spill, add `--kv-ssd-dir /path/to/fast-local-ssd --kv-ssd-mb 8192`. Choose a local directory with enough free space. Disk traffic can dominate latency. For a custom `--engine-cmd`, put the cache flags in the native command itself. The server checks the `elastic_kv` capability on startup before sending `KVSTATS`.

| Option | Behavior |
|---|---|
| `--dynamic-ctx` | Enables paged KV and index storage. Without `--max-seq` the virtual limit is 1,048,576 tokens. An explicit dynamic limit must be between 64 and 1,048,576. |
| `--kv-vram-mb` | Reserves a cache budget before expert placement. Auto uses 256 MiB below 14 GiB of GPU memory, 512 MiB from 14 GiB, and 2,048 MiB from 20 GiB. |
| `--kv-ram-mb` | Sets the pinned host cache budget. Auto uses half of available RAM up to 16 GiB. Zero disables this tier. |
| `--kv-ssd-dir`, `--kv-ssd-mb` | Enables a temporary swap file. The default limit with a directory is 32,768 MiB. Without a directory disk spill stays off. |
| `--kv-trim-idle` | Releases idle cache storage between requests. |
| `--auto-grow-output` | Server option for chat completions in dynamic mode. An omitted token limit allows generation until a stop condition or the remaining context limit. Explicit positive limits still apply. Explicit zero returns HTTP 400. |

The reported capacity is bounded by the virtual limit and the number of pages the configured tiers can hold across all attention layers. The engine leaves 16 tokens of headroom for verification. Actual allocations can fail sooner if memory or disk availability changes. Model weights, PLE, index data and staging buffers also require memory. Keep enough VRAM and pinned RAM for active pages. An SSD cannot substitute for the entire working set.

## Observe cache use

```bash
curl http://127.0.0.1:8080/v1/kv-stats
```

Use the same credentials as for other API requests. The endpoint reports `active_tokens`, `max_tokens_capacity`, page counts, allocated MiB, eviction counts and SSD reads/writes. During generation it returns the last available snapshot without waiting on the worker. Detailed health responses include `kv_stats`. Public liveness responses omit them.

The IQ process advertises `elastic_kv` in `CAPS` in dynamic mode. `KVSTATS` returns one `KV` line. Generation also emits that line before `DONE`. `GEN` with an internal token limit of zero uses the remaining capacity. Clients using the native protocol should consume the extra line. Static mode keeps the original generation response format.

## Implementation

KV pages hold 64 tokens. Fixed device page tables let CUDA graphs reuse their addresses as physical pages move. VRAM holds hot pages, mapped pinned memory permits GPU access to host pages, and SSD holds evicted data. Disk faults use eager execution so the host can stage the required pages. Prefix restores truncate the logical cache to the restored checkpoint. Speculative tree commits resolve both source and destination through the page tables.

## Tests

Run `python -m unittest discover -s tests -p test_dynamic_ctx_e2e.py -v` for the server, mock engine and optional live cases. To enable the live cases, set the following environment variables to local paths.

- `QWEN4_IQ_BIN` points to the built IQ executable. The default is the repository's IQ binary.
- `QWEN4_TEST_MODEL`, `QWEN4_TEST_PLE`, `QWEN4_TEST_DFLASH` and `QWEN4_TEST_TOKENIZER` point to the trunk, PLE shard, packed drafter and tokenizer directory.
- `QWEN4_TEST_PLE_IO` and `QWEN4_TEST_RESERVE_MB` optionally override PLE access and GPU headroom.

The live tests compare generated IDs in static mode and all three tiers, then grow an HTTP conversation beyond 64K input tokens. Run the separate GPU memory test with a CUDA architecture supported by your toolkit and GPU.

```bash
nvcc -O3 -std=c++17 -arch=sm_86 -Icsrc tests/test_elastic_kv.cu -o test_elastic_kv
./test_elastic_kv --1m
```

The optional `--1m` test allocates and checks synthetic cache data up to 1,048,576 token positions. This test measures storage integrity. It does not establish model quality or inference speed at that length.
