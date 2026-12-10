# ERROR_SURFACE — F16-156 Error-Message Quality Pass

Gate (roadmap F16-156): every refusal the F16 paths can issue
(admission, budget, PLE, shape) must name its cause and size — an
operator at 3 AM is the audience. This file pairs each trigger with
the message it now emits. Messages are quoted from the source at the
F16-156 branch head; `…` marks a runtime-substituted size, always a
number (count, dimension, byte size, or value), never a bare refusal.

Coverage key:
- **config test** — `CheckErrorSurface()` in
  `extensions/gemma4/tests/config_test.cpp` (test `gemma4.config`)
  asserts the sized fragment of the message on its trigger.
- **gtt test** — `extensions/gemma4/tests/gtt_budget_test.cpp`
  (test `gemma4.gtt_budget`, pre-existing F16-117 coverage).
- **probe156** — live serve probe
  `~/src/gufo-f16-bench/err156/probe156.py` against the real E4B F16
  ladder rung (load refusal + over-context prompt refusal).
- **enumerated** — trigger and sized construction verified in source
  this slice; the path needs a loaded device model to fire, so it is
  listed with its exact trigger condition instead of a unit trigger.

## 1. Admission — config (extensions/gemma4/config.cpp)

| Trigger | Message |
|---|---|
| `general.architecture` is not `gemma4` | `GGUF architecture is not gemma4: general.architecture='…'` |
| `general.architecture` is not `gemma4-assistant` (draft) | `GGUF architecture is not gemma4-assistant: general.architecture='…'` |
| Any core dimension is zero / rms_eps ≤ 0 | `gemma4 dimensions must be positive: block_count=…, embedding_length=…, attention.head_count=…, context_length=…, attention.layer_norm_rms_epsilon=…` |
| Per-layer array length ≠ layer count | `… must describe every layer: it has … entries for … layers` |
| Per-layer array entry is 0 or > 2^32-1 | `… has an invalid entry: entry … is … (entries must be 1..4294967295)` |
| Layers disagree on feed-forward width | `per-layer feed-forward widths are not supported: layer … declares feed_forward_length=… but layer 0 declares …; every layer must share one width` |
| Layers disagree on expert width | `per-layer expert widths are not supported: layer … declares expert_feed_forward_length=… but layer 0 declares …; every layer must share one width` |
| `attention.sliding_window_pattern` length ≠ layers | `attention.sliding_window_pattern has … entries, expected block_count=… (one entry per layer)` |
| Key head dim ≠ value head dim (either class) | `gemma4 requires equal key and value head dimensions: attention.key_length=… vs attention.value_length=…, attention.key_length_swa=… vs attention.value_length_swa=…` |
| Head dim not a positive multiple of 64 | `gemma4 head dimensions must be positive multiples of 64: head dimension … is not` |
| RoPE dim ≠ head dim | `gemma4 rope must span the full head dimension: rope.dimension_count=… vs attention.key_length=…, rope.dimension_count_swa=… vs attention.key_length_swa=…` |
| RoPE base ≤ 0 | `gemma4 rope bases must be positive: rope.freq_base=…, rope.freq_base_swa=…` |
| Sliding window is 0 | `gemma4 sliding window must be positive: attention.sliding_window=0` |
| Query heads not a multiple of a layer's KV heads (incl. 0 KV heads) | `gemma4 query heads must be a multiple of KV heads in layer …: attention.head_count=… is not a multiple of … KV heads` |
| `attention.shared_kv_layers` ≥ block_count | `gemma4 attention.shared_kv_layers=… must leave at least one layer owning KV: block_count=…` |
| Expert routing out of range | `gemma4 expert routing must use 1..… of at most … experts: expert_used_count=…, expert_count=…` |
| Negative final logit softcap | `gemma4 final logit softcap must not be negative: final_logit_softcapping=…` |
| No sliding/global mix (all one class) | `gemma4 targets need both sliding and global layers: … global of … layers` |
| Draft target-hidden mismatch | `gemma4-assistant embedding_length_out=… must match the target embedding_length=…` |
| Draft does not share KV in every layer | `gemma4-assistant drafts must share KV in every layer: attention.shared_kv_layers=…, nextn_predict_layers=…, block_count=…` |
| Draft attention constants differ from target | `gemma4-assistant attention constants differ from the target: key_length … vs …, key_length_swa … vs …, sliding_window … vs …` |
| Draft layer cannot attend its target KV source | `gemma4-assistant layer … cannot attend its target KV source: source layer … of … target layers, draft … KV heads vs target …` |

All rows in this section: **config test**.

## 2. PLE (extensions/gemma4/config.cpp, ValidatePerLayerInputs)

| Trigger | Message |
|---|---|
| `block_count x embedding_length_per_layer_input` > 2^32-1 | `gemma4 per-layer input width overflows: block_count=… x embedding_length_per_layer_input=… = … exceeds the 4294967295 maximum` |
| A global PLE tensor is missing | `gemma4 per_layer_token_embd.weight is missing` / `per_layer_model_proj.weight` / `per_layer_proj_norm.weight` (tensor named; pre-existing) |
| A global PLE tensor has the wrong shape | `gemma4 per_layer_….weight has shape […], expected […]` (pre-existing, both shapes sized) |

PLE rows: **config test** (overflow row asserted this slice; shape
rows pre-existing sized messages, exercised by the F16-017/018
config and binding tests).

## 3. Shape / binding (extensions/gemma4/weights.cpp)

| Trigger | Message |
|---|---|
| Required tensor absent | `missing tensor … (expected shape [cols, rows, experts])` — all three sizes substituted |
| Tensor shape mismatch | `tensor … has shape […, …, …], expected […, …, …]` (pre-existing, both sides sized) |
| Tensor format not admitted / block does not divide columns | `tensor … has unsupported format … (admitted: …; format block … must divide its … columns)` |
| Tensor data runs past its GGUF data section (placement) | `tensor … extends past the end of its GGUF data section: it ends at byte … of a … B section (F16-149-D1)` |
| Tensor data truncated in section | `tensor … is truncated: it needs … B at file offset … of its GGUF data section` |
| Scalar tensor not finite | `tensor … is not finite (value is NaN / infinite)` |
| `rope_freqs.weight` entry ≤ 0 or non-finite | `rope_freqs.weight must contain positive finite divisors: entry … of … is …` |
| `token_embd.weight` vocab dim 0 or > 2^31-1 | `token_embd.weight must be a [hidden, vocab] matrix: its vocabulary dimension reads … (0 or above the 2147483647 maximum)` |
| Sliding layer lacks its own `attn_v` | `sliding layer … lacks attn_v: a sliding layer needs its own V projection of width … (a missing V is only defined for global layers, where V is the unnormalized K projection)` |
| Draft vocabulary ≠ target vocabulary | `gemma4-assistant vocabulary differs from the target: draft token_embd.weight has … rows, target vocabulary is …` |

All rows in this section: **config test** (missing / shape / format
rows asserted this slice; the rest sized this slice and enumerated
here with their triggers).

## 4. Budget / admission — load (extensions/gemma4/engine.cpp, gtt_budget.cpp)

| Trigger | Message |
|---|---|
| GTT budget exceeded, pre-upload or exact recheck (F16-117) | `gemma4 GTT budget exceeded for '…': admission requires … B (… GiB) = weights … B + KV cache … B + scratch … B, plus GTT already in use … B and reserve … B, against an effective GTT budget of … B (… GiB[, from GUFO_GTT_BUDGET_BYTES]); refusing the load before allocation instead of failing mid-load at the runtime cliff` (pre-existing sized message) |
| Model options non-positive | `gemma4 model options must be positive: prefill_chunk=…, max_logit_rows=…` |
| Requested context > native context | `requested context … exceeds the model's native context length …` |
| Draft token count out of range | `gemma4 draft tokens must be 1..…` (pre-existing sized message) |
| Minimum draft tokens out of range | `gemma4 minimum draft tokens must be 1..draft tokens: minimum is …, draft tokens …` |

GTT row: **gtt test**. Context row: **probe156** (load probe,
`--context 999999999` against the E4B F16 rung). Remaining rows:
sized this slice, **enumerated**.

## 5. Session / context (extensions/gemma4/engine.cpp)

| Trigger | Message |
|---|---|
| Prompt longer than session context (Sync) | `prompt of … tokens exceeds the session context of … tokens` |
| Evaluate on a full session | `session context is full: … tokens already fill the session context of … tokens` |
| EvaluateAll would overflow the session | `tokens exceed the session context: session holds … tokens and … more were offered, against a session context of … tokens` |
| Speculative cycle reaches the context end | `session context is full: position … + 1 reaches the session context of … tokens` |
| Batch member session is full | `session context is full: session … holds … tokens against its context of … tokens` |
| Batch token count ≠ session count | `gemma4 batch needs one token per session: … tokens for … sessions` |
| Batch wider than one decode forward | `gemma4 batch of … sessions is wider than one decode forward of … rows` |
| Image span out of bounds / over the row limit | `invalid image placement: image at offset … spans … rows in a prompt of … tokens (executor row limit …)` |

Prompt row: **probe156** fired the serve surface live — a
3,000-word prompt (3,001 tokens) against a 1,024-token context was
refused with the host admission message `prompt has 3001 tokens but
the context is 1024; increase --context or shorten the
conversation` (host layer, pre-existing sized message); the
extension Sync message in the table is the same refusal one layer
down. Remaining rows: sized this slice, **enumerated** — each
fires only inside a live device session.

## Out of scope, stated plainly

- Snapshot save/restore refusals in engine.cpp (`snapshot is
  truncated`, `snapshot size does not match its header`, …) name
  their cause but carry no size; they are a state-file surface, not
  an F16 admission/budget/PLE/shape refusal, and are left for a
  later slice rather than silently widened here.
- Generic GGUF reader failures (`missing or invalid GGUF integer
  …` etc. in config.cpp's Reader) already name the exact key.
- Tool-syntax and chat-template parse errors name the expected
  token; they are input-syntax surfaces, not model refusals.
