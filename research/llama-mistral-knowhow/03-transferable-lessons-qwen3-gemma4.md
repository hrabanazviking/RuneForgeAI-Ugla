# 03 — Transferable Lessons: qwen3 + gemma4 (for family builders)

Why this file exists: a Llama/Mistral family crew will hit the same
classes of trap Aesir hit on qwen3 and gemma4. The lessons transfer;
the architectures are not this pack's subject. **Gemma is explicitly
NOT to be duplicated** — the community gemma4 extension exists, is
ahead, and is the house's daily Gufo surface (02 §7). Qwen likewise
already has Gufo's flagship family; what follows is pitfall knowledge,
not a second implementation plan.

## 3.1 qwen3: RoPE pairing and BOS policy are gates, not defaults

**PROVEN-IN-RUNS (01 §5.1; Wave change 4; S-025/S-026).** zen-4b-i1
(qwen3) initially degenerated on every prompt (", and, and…") while
the oracle was clean. Root cause: **qwen3 fell through to interleaved
(GPT-J) RoPE**; the fix put qwen3 in the NeoX (split-half) pairing
gate, like qwen2, and added qwen3 to the loader's **no-BOS gate**.
After the fix: short ChatML probe oracle-exact; the residual battery
"degeneration" was then proven **not** an engine defect by raw-oracle
token parity (01 §3 rule 1).

Suspects cleared by measurement along the way (record them so a crew
does not re-chase them): config (key_length 128), QK-norm (present,
applied per-head pre-RoPE in llama.cpp order), GQA mapping, tokenizer
counts (176 = 176).

**Rule Q-1.** *Every architecture gets an explicit RoPE-pairing entry
and an explicit BOS entry in config. "Fell through to the default" is
the single most expensive failure shape in Aesir's record: it produces
fluent degeneration, not an error, and burns days if the comparator is
also wrong (see rule L-7).* Applies verbatim to llama (NeoX) and to
mistral3 (NeoX + YaRN scaling, §02).

**Rule Q-2.** *QK-norm presence and placement (per-head, pre-RoPE,
llama.cpp order) is a per-architecture config fact to verify against
the reference, not a universal.* The llama GGUF anatomy (01 §1.4)
marks `attn_q_norm`/`attn_k_norm` optional for exactly this reason.

**Rule Q-3.** *When a fixed engine still "degenerates", re-grade raw
before touching code:* zen's residual was the file/oracle's own
behaviour under the raw-oracle rule. Two of Aesir's scariest qwen3
symptoms were comparator artifacts, one was a real gate bug — only
the discipline separates them.

## 3.2 gemma4: shared-KV layers and array-valued metadata

**PROVEN-IN-RUNS (01 §5.1; S-039/S-040/S-041, laptop CPU).** Aesir's
generic-CPU gemma4 forward landed: config parsing (SWA head dim/rope
base, `shared_kv_layers`, per-layer input length, sliding-window
pattern), relational tensor validation (541 tensors validate), a
gemma4 tokenizer mode, shared-KV under owning layers, full PLE
branch, `layer_output_scale`, global RoPE. Q4_K_M PROVEN (probe
tf-CPU 10/11 rank-0, fr-BOS bit-identical + EOS; long 693-token prompt
beyond the 512 window tf 32/32 rank-0, fr-BOS identical 32/32).
Batched prefill twin (S-041) gave 2.64×–3.70× on long prompts with
every run bit-identical to the crown ids.

The two lessons that transfer to **any** new family:

1. **Shared-KV / relational tensor structure.** The wave's wall was
   `blk.15.attn_k.weight`: layer 15 is a shared-KV layer and *has no
   K tensor of its own*. A validator that requires every layer to
   carry the full tensor set rejects a valid file.
   **Rule G-1.** *Tensor validation must be relational — derived
   from the architecture's config (which layers share KV, which are
   sliding-window, per-layer embedding branches) — never a flat
   per-layer checklist. A missing tensor is a config question before
   it is a file defect.* Any future architecture with shared or
   elided tensors (a live trend) hits this first.
2. **Array-valued metadata.** Gemma4 stores `feed_forward_length` as
   **ARRAY(INT32)**; Aesir's loader collapses array-valued numeric
   metadata to element 0 when the element type matches. BF16 tensors
   (ggml type 30) are admitted through the pool and converted.
   **Rule G-2.** *The GGUF metadata reader must tolerate array-valued
   numerics (take element 0 on type match) and per-tensor BF16, or
   the probe will misread config on real files while passing every
   synthetic fixture.* Gufo-side note: Piece 02 §3.1 records Gufo's
   reader sizing every type in its enum; the array-collapse behaviour
   is a config-layer property each new family's config code must
   state explicitly.

Also transferable from the gemma4 line:

- **BOS-controlled grading:** gemma4 rows carry a BOS-controlled
  free-running oracle (fr-BOS) in addition to tf/fr oracles (01 §3
  rule 2) — when an architecture's BOS handling is in question, the
  oracle must be run in both modes and the mode recorded per row.
- **Q2_K at 2 bits is per-file:** Gemma-4 Q2_K parity NOT PROVEN
  (D-04, OPEN — no ≤2 near-tie band measured, no defect proven).
  Together with Ministral's robust Q2_K and Coder's degenerate Q2_K,
  the record shows all three outcomes for one rung across families
  (rule M-5).
- **IQ1_S, third confirmation:** Gemma-4 is the third family
  confirming IQ1_S token-exact parity is impossible by construction
  (D-01) — the coherence class is a cross-architecture fact, not a
  llama quirk (01 §1.3).
