# 02 — The Mistral Record: mistral3 First Landing (Ministral-3)

Evidence key as in `01-llama-architecture-record.md`. The whole Mistral
record in Aesir rests on **one model**: Ministral-3-3B in the form
`Ministral-3-3B-Qwen3.8-Max-Reasoning-Distilled-i1` (arch `mistral3`) —
the first mistral3 model on the platform (01 §4.1; Wave, Ministral
section). Generalising from one distilled 3B file is itself a risk and
is flagged as such in §2.5.

## 2.1 What was proven — PROVEN-IN-RUNS (VM CPU)

Full ladder run in-wave (01 §4.1):

| Rung | Verdict | Notes (Wave) |
|---|---|---|
| Q6_K | CORRECT | t1 OOM-killed once under campaign contention at RSS 4.04 GB — environment, not a verdict; RSS 4.43 GB |
| Q5_K_M | CORRECT | RSS 4.10 GB |
| Q4_K_M | Probe CORRECT; full battery completed in the final sweep | Peaked probe "2 + 2 = 4" exact |
| Q3_K_M | CORRECT | RSS 3.45 GB |
| Q2_K | CORRECT — **notably robust at 2 bits** | RSS 3.13 GB |
| IQ2_M | CORRECT | RSS 2.99 GB |
| IQ1_S | 1-bit class | Keeps the JSON schema shape with corrupted tokens — the coherence class, as with llama i1 files (01 §1.3) |

- **Tokenizer parity exact:** battery t1 = **174 tokens on both
  engines** (01 §3 corpus fixtures; Wave). No trailing-newline-style
  convention gap was found for this file — contrast SmolLM2 (01 §1.4).
- **Template:** the file's own format is
  `[SYSTEM_PROMPT]{sys}[/SYSTEM_PROMPT][INST]{user}[/INST]`, rendered
  from the GGUF template per the raw-oracle discipline (Wave).
- **The IQ files' embedding is Q5_K** — the phase-4 IQ-embedding trap
  (01 §1.6 rule L-5) never applied to this family; a mixed-file lesson
  that the embedding type is a per-file fact, not a per-family one.
- **Context sizing:** Aesir sizes the runtime context from the file
  (262144 for this GGUF), so RSS runs ~1.2–1.6 GB above file size on
  every quant (Wave). See rule L-3 in the llama record.
- **Vision tower boundary:** the Pixtral (Ministral) vision tower is
  parsed/spec-validated only in Aesir's record — **PROVEN-IN-TESTS at
  most**; the end-to-end image-chat proof belongs to Gemma (01 §5.1).
  A Mistral family must not cite Aesir for a working Pixtral path.

## 2.2 What differed from llama / qwen3

1. **YaRN rope.** Ministral-3 carries YaRN rope scaling as GGUF
   metadata: **factor 16, original context 16384** (01 §7). Neither
   the llama wave files nor zen-qwen3 exercised a scaled-rope path of
   this kind; qwen3's lesson was the RoPE *pairing* gate (NeoX vs
   interleaved, §03), Mistral's is the *scaling* gate.
2. **Template family.** The `[SYSTEM_PROMPT]…[INST]` form differs from
   both llama-3 header tokens and ChatML; it must come from the file
   (rule L-4), never from a per-family hard-code.
3. **Tokenizer.** Mistral-line tokenizers (tekken-class BPE in the
   Mistral ecosystem) are a different implementation family from the
   llama/qwen SPM/BPE paths Aesir parity-tested. **Honesty boundary:**
   Aesir's record proves *token-count and battery parity on this one
   file* (174 = 174, battery rendered from its own template); it does
   **not** contain a tekken edge-case corpus. Any stronger tekken
   claim would be DESIGNED-ONLY and is not made here. (Post-wave
   S-056 banked tokenizer parity fixes — UTF-8-safe special scan, SPM
   space prefix, GPT-2 pre-tokenization, Gemma decode (01 §3) — the
   pattern a Mistral tokenizer must be tested against, not a Mistral
   result.)

**Design rule M-1.** *Rope scaling (type, factor, original context)
   is config read from GGUF metadata and applied exactly as the
   reference does at short length first; a family that cannot show
   its scaling parameters came from the file has not landed the
   architecture.* (01 §7; Wave S-027/S-028 audits)

**Design rule M-2.** *Tokenizer parity is proven per file (token
   counts on the battery prompts, byte-identical where the reference
   tokenizer is available) before any generation grade is trusted —
   a tokenizer off-by-convention invalidates every downstream number
   while looking like an engine divergence.* (01 §3; Wave)

## 2.3 The OPEN risk: YaRN-at-length (S-104)

**OPEN — never exercised.** YaRN appears only as GGUF metadata
(factor 16, orig ctx 16384); every battery prompt is ~174–230 tokens,
so YaRN behaviour at length was never verified (01 §7; court D-15
reclassified it from a divergence to an untested gate component).
Short-length Ministral correctness stands; length behaviour is OPEN.
Roadmap road: **S-104**.

Concretely, for a Gufo Mistral family this means:

- Admission at short context proves nothing about positions beyond
  the original 16384 context or about the scaled regime at all.
- The admission gate (§04) must add a **length leg**: prompts that
  cross the original-context boundary, graded against the CPU oracle
  run at the same length, before any long-context claim is made.
- Until that leg exists and passes, QUALITY.md for any mistral3 model
  must carry the S-104 caveat verbatim in substance: *YaRN-at-length
  unexercised*.

## 2.4 Mistral design rules, collected

- **M-1** Rope scaling from file metadata, short-length proof first
  (§2.2).
- **M-2** Tokenizer parity per file before grading (§2.2).
- **M-3** *Never generalise the family from the distilled file.* The
  one proven mistral3 artifact is a Qwen3.8-distilled reasoning
  variant; its template and behaviour are its own. A mainstream
  Ministral/Mistral GGUF is a new admission, not a covered case.
  (01 §4.1 — the record contains no other mistral3 file.)
- **M-4** *Budget RSS above file size when context is sized from the
  file* (rule L-3 applies with Mistral's 262144-token metadata as
  the worked example).
- **M-5** *Q2_K robustness at 2 bits is a property of this file's
  proof, not a Mistral promise:* Q2_K was notably robust here while
  Gemma-4 Q2_K parity was NOT PROVEN (D-04) and Coder Q2_K was
  faithful-by-shared-degeneracy. Per-file grading decides. (01 §4.1, §7)
