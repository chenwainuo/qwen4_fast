# Tool-call contract

Date: 2026-12-19. Implementation: `tools/serve.py` `ToolCallGate`, wired into all six reply
paths (chat / responses / anthropic × sync / stream).

## Contract

**A captured tool-call block is structured into `tool_calls` / `function_call` / `tool_use`
only when the outer block is closed, the whole body parses and the request declared that exact
function name**. Rejected blocks return to the text stream in their original position. Chat
`stop` and Anthropic `stop_sequences` apply to that text, including across tag boundaries.

| Case | Behaviour | Counter (`[gen]` line) | Dedicated `[warn]` line |
|---|---|---|---|
| Request declared no tools | Block never captured; the tag decodes as content | `tc_text_no_tools=` | `tool_call_text_without_tools` |
| Function name not in the declared set | Raw block (with tags) re-injected into content | `tc_undeclared_fn=` | `tool_call_undeclared_fn` |
| Declared but the block does not parse | Raw block re-injected into content | `tool_parse_failed=` | `tool_call_parse_failed` |
| Declared and parses | Structured into a call | `tool_calls=` | none |

- Text alone cannot trigger a tool finish reason. An already accepted call survives a later
  stop. A stop suppresses all later calls. Valid tool arguments bypass text stop matching.
- Re-injected text uses the exact tokenizer surface forms of the tool-call special tokens
  (`TAG_TC_START` / `TAG_TC_END` in `tools/serve.py`); a block truncated before its end tag is
  re-injected without one.
- Every `[gen]` line gains `tools= text_chars= tool_calls= tool_parse_failed= tc_text_no_tools=
  tc_undeclared_fn=`; each fired kind additionally produces one `[warn]` line with the request id
  and the number of characters involved.
- The response JSON schema is unchanged; the counters exist only in server logs.

## Why pass through instead of raising or parsing anyway

The old behaviour parsed any captured block regardless of declaration and answered a request
that declared no tools with `finish_reason="tool_calls"`, `content=None` — the model's raw
answer was dropped entirely, and a text-only client saw an empty reply it could neither use nor
diagnose. Raising an HTTP error would hide the model's output behind a server error. Passing
the raw text through keeps the engine honest (no loss), visible (counters + `[warn]`), and
non-fabricating (a call is only reported when the request asked for that function); the stop
lives in the client that asked for text only, which can classify the markup against its own
task semantics.

## Multi-phase rate accounting (same change)

A reply that takes two engine generations (thinking budget forced a close, or the loop guard
fired) counts every output token once, but a phase that broke out on the loop guard never
emits its `done` event and has no rates. Its tokens stay in `completion_tokens` while its
duration is unknown — so it is excluded from the `decode_tps` / `avg_accept` denominators and
its presence is reported via `[warn] phase_stats_missing phases=k/n tokens=…`, instead of
spreading its tokens over the timed phases' wall time. The `[gen] thinking-budget` line also
gains `phase1_hit_max_new=` next to the existing `think_budget_hit=` (a forced close, from
either the budget cap or the loop guard — not by itself a sign the model overspent).

## Change record

- 2026-12-19: initial contract (declaration gating, pass-through, counters, `[warn]` lines,
  multi-phase denominators). Tests: `tests/test_serve_tool_call_contract.py` (18 cases over all
  six paths) plus the converted tool-call suites.

- 2026-12-20. Empty blocks, partial parameters and unclosed calls retain their literal text.
  Anthropic keeps pending text in the same block until a call is accepted. Responses emits a
  separate message for each text span around accepted calls. Chat retains its single content
  field and separate tool list.

Use `TAG_TC_START` and `TAG_TC_END` for the tokenizer's special-token literals.
