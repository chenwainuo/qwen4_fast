# API usage / timings: per-request cache and timing truth

Every completion response reports **per-request** measurements from the engine.
The fields follow the two conventions clients already read: OpenAI's
`prompt_tokens_details.cached_tokens` and llama.cpp server's `timings`
(`cache_n`, `prompt_ms`, ...). Nothing here is estimated from wall time or from
evidence counts; the numbers come from the engine's own bookkeeping for that
request.

## Fields

Where a field goes depends on the API's own spec name for cached prompt tokens:

| API | Cached prompt tokens | Timing block |
|---|---|---|
| `/v1/chat/completions` | `usage.prompt_tokens_details.cached_tokens` | `timings` |
| `/v1/responses` | `usage.input_tokens_details.cached_tokens` | `timings` |
| `/v1/messages` (Anthropic) | `usage.cache_read_input_tokens` | `timings` |

`timings` (llama.cpp names, kept alongside the existing
`prefill_tokens_per_second` / `decode_tokens_per_second` / `spec_avg_accept`):

| Key | Meaning |
|---|---|
| `cache_n` | prompt tokens served from the prefix cache (reused) |
| `prompt_n` | prompt tokens actually prefilled |
| `prompt_ms` | engine-side prefill time for this request, milliseconds |
| `predicted_ms` | engine-side decode time for this request, milliseconds |

Invariants:

- `cache_n + prompt_n == usage.prompt_tokens` (`prompt_tokens` is the whole
  prompt; cached tokens are a subset, never added on top, so `total_tokens`
  stays prompt + completion).
- `prompt_ms` uses the same denominator as `prefill_tokens_per_second`
  (`prefill_ms = (prefill_s - vision_encode_s) * 1000`), so
  `prompt_ms * prefill_tokens_per_second / 1000 ≈ prompt_n`. On text-only
  requests the vision term is zero.
- Both are measured **inside the engine for that request**, after the server's
  single engine lock is acquired. Time a request spends queued behind other
  requests is not included: `prompt_ms` is engine performance, so it does not
  drift when concurrency changes.
- The server runs one request at a time against one engine, so each `DONE` line
  and each response's numbers belong to exactly one request.

## Absent vs zero

- A field **is omitted** when the engine did not report it (older binary, or a
  third-party `--engine-cmd`). Clients should fall back to their own estimate
  in that case.
- A field **is 0** when the engine reported an honest zero: a cache miss, or
  `--no-prefix-cache` (the engine reports `reused=0`).

## Multi-phase replies

A reply that takes two engine generations (a thinking budget forced a close, or
the fork's B4 think-resume) does **not** add the phases up for the token counts.
Phase 2 re-prefills the same prompt plus phase-1 output, so summing would count
the prompt twice and could push `cache_n` above `usage.prompt_tokens` (measured:
`cache_n=57344` against a 28925-token prompt).

Instead:

* `cache_n`, `prompt_n` and `prompt_ms` describe the HTTP request's prompt, i.e.
  phase 1. `cache_n + prompt_n == usage.prompt_tokens` and
  `cached_tokens <= prompt_tokens` hold again.
* `predicted_ms` is the sum of decode time over all phases.
* `reprefill_ms` is the prefill time phase 2 and later spent re-prefilling, so
  nothing is hidden; `phases` says how many generations the reply took.

An engine that emits only one generation reports no `reprefill_ms`/`phases`
keys at all.

## Engine protocol

The server reads the values from the engine's `DONE` line. The first four fields
are unchanged (`DONE <completion_tokens> <prefill_tps> <decode_tps> <avg_accept>`);
newer engines append `key=value` tokens:

```
DONE 128 4983.2 131.0 4.800 reused=4096 prefilled=512 prefill_ms=102.7 decode_ms=977.1
```

An engine that prints only the four positional fields keeps working: the keys
are simply absent, and the server omits the corresponding response fields.
