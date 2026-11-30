# 04 — The Gufo-Law Build Plan for a Future Llama/Mistral Family

Status: **plan, DESIGNED-ONLY** — no step here has been executed. It is
grounded in the tree at the fork base this dossier branches from
(`yrsa/our-gufo` @ 5438fa98) and in Gufo's extension law (02 §2.3).
Difficulty sizes are estimates for one experienced crew on the Z13
Devlab, stated so the commissioning decision can be made honestly.

## 4.1 Shape of the thing to build

One family library + one model extension per architecture, mirroring
the only in-tree text family:

- Family: `src/families/llama/` beside `src/families/qwen/` (today
  `src/families/` holds **only** `qwen` — verified in-tree). Mistral
  either joins this family as a config variant (shared dense
  transformer, differing rope scaling + tokenizer + template) or
  takes its own `src/families/mistral/`; §4.6 sizes both options and
  recommends deciding after Step 2, when the config delta is measured
  rather than guessed.
- Models: `src/models/llama/` (and `src/models/mistral/` if split),
  each with `extension.json` + `extension.cmake` + `models.lock.json`,
  compiled in, statically linked, public boundary only
  (`include/gufo/ext/`), listed in `extensions.lock` when it ships as
  Core (02 §2.3).

## 4.2 File-by-file surfaces (mirroring `src/models/qwen/`)

Model extension (`src/models/llama/`), named against the qwen files
verified in-tree:

| New file | Mirrors | Contents |
|---|---|---|
| `extension.json` | qwen's (schema 1) | provider id (e.g. `llama`), capability `text_generation`, key `gguf:llama`, model rows, speculative modes, targets, licenses, tests |
| `extension.cmake` | qwen's | build logic; generated registry source + constants header so manifest and code cannot drift |
| `models.lock.json` | qwen's | every weight file pinned by HF revision + size + SHA-256; weights never bundled |
| `probe.cpp` / `probe.hpp` | qwen's | **metadata-only probe**: reads GGUF header via `include/gufo/ext/gguf_reader.hpp`, says yes iff `general.architecture` is `llama` (resp. `mistral3`) and config validates relationally (rule G-1). No GPU, no weight load; first yes in registry order wins, no yes = hard error |
| `provider.cpp` / `extension.cpp` | qwen's | factory + registration entry (`llama_register` / `llama_provider_register`) |
| `weights.cpp` | qwen's | tensor binder: per-tensor type dispatch (rule: 270/271 files are mixed — 01 §1.5), relational validation, embedding-type dispatch that fails closed (rule L-5) |
| `state.cpp` / `state.hpp` | qwen's `state.hpp` | CPU reference path: per-block dequant via core's canonical CPU helpers (`src/core/quant/ggml_dequant.*`) — this is the family's grading oracle |
| `forward.cpp` / `forward.hpp` | qwen's | host forward orchestration |
| `modules/` (`attention`, `embed`, `ffn`, `norm`, `rope`, `quant_gemm`, `residual`, `unembed`, each `.cpp`/`.hpp`) | qwen's `modules/` | llama needs no `ssm` module (no recurrent state — simpler than qwen's hybrid); `rope` carries NeoX pairing + (mistral) YaRN scaling from file metadata (rules Q-1, M-1) |
| `hip/` (`decode.cpp`, `prefill.cpp`, `executor.cpp`, `model_loader.cpp`, batched decode) | qwen's `hip/` | GPU execution; speculative verifier only if/when a draft path is admitted (gate part 5) |
| `functional/` + tests in `extension.json` | qwen's | tokenizer + chat-template tests first (rule M-2), continuation identity/layout tests as the cache work lands |
| `README.md`, `AGENTS.md` | qwen's | hand-edited docs per house README law |

Family library (`src/families/llama/`), mirroring
`src/families/qwen/` sub-libraries (each with `CMakeLists.txt` +
`library.json`):

- `config/` — `llama_config.cpp/.hpp`: arch-prefixed metadata read
  with suffix matching + array-valued-numeric tolerance (rules L-4,
  G-2); explicit RoPE-pairing, BOS, EOS, QK-norm entries per arch
  (rules Q-1, Q-2).
- `hip_common/` — `gemm_route.hpp` (the family's own route table,
  §4.3), `quant_ops.hpp` (Sub16-class decoders), `rope.hpp`
  (NeoX + YaRN), `attention_policy.hpp`, `execution_policy.hpp`,
  continuation hooks. Llama KV is plain attention KV — no recurrent
  state — so the checkpoint-cache contract (02 §6) is *easier* here
  than for qwen's hybrids: restored state is KV chunks only.
- `kernels/` — `gemv_quant.hip` (decode GEMV), `prefill_quant_gemm`
  + wave64 variant if it earns its place by measurement,
  `attention_decode.hip` / `attention_batched.hip` (GQA), `rope.hip`,
  `norm.hip`, `embed.hip`, `fused.hip`, `small_batch_*` for
  speculative verification if admitted.
- `control_tokens/` — BOS/EOS/stop handling per file metadata.

Per-model docs: `docs/internal/models/<model>/` with `BENCHMARKS.md`,
`QUALITY.md`, `EXPERIMENTS.md`, `README.md`, `ROCM.md`, plus a public
page in `docs/models/` (≤120 lines) — the same set every in-tree model
carries (02 §5).

## 4.3 Kernel-route needs for the llama/mistral quant mixes

**Carries over (designs + in-tree machinery, not pasted code):**

- Gufo core already sizes and CPU-dequantizes **every** quant type a
  llama/mistral file carries, IQ grids included (02 §3.1) — the CPU
  reference/oracle path needs no new dequant work.
- The Qwen family's nine direct GPU types (Q8_0, Q3_K, Q4_K, Q5_K,
  Q6_K, Q8_K, IQ4_NL, IQ4_XS, IQ3_S) and its **Sub16 decoder design**
  (16-element sub-blocks; wider measured 13% slower, DRAM-bound —
  02 §4) are the template for the llama family's `quant_ops.hpp`.
  A llama family's mainstream mixes (Q4_K_M, Q8_0, Q5_K/Q6_K crowns)
  need **no new quant math** — only the family route table +
  binder admission.
- This campaign's dense-forward lessons: decode is the lever
  (rule L-8); speculative verification reductions must reproduce
  scalar decode's reduction order exactly (02 §4/§6).
- The low-bit IQ decoders are the one quant area where this campaign
  has already moved Gufo: the T1 work (roadmap T1) builds IQ2_XS /
  IQ2_S / IQ3_XXS (tranche 1) and IQ1_S / IQ1_M (tranche 2, gated on
  T3 coherence grading) into the **qwen** family's route. A llama
  family admitting i1 artifacts needs the same decoder set in its
  own `hip_common` — re-implemented there or factored into a shared
  family-common home **only if** the boundary gates allow it; do not
  assume sharing is free. IQ2_M-class mixes additionally need the
  per-tensor minority types (IQ3_S/IQ2_XS/K) admitted together
  (01 §1.5).

**Genuinely new:**

- Llama GQA attention kernels in the family's own shape (qwen's
  attention carries hybrid/SSM concerns llama lacks; llama's is the
  plain case, but it is still new code).
- YaRN rope scaling kernel/config path for mistral3 (no in-tree
  family exercises scaled rope of this kind).
- Mistral tokenizer support (tekken-class) if Gufo's tokenizer layer
  does not already cover the admitted files — **UNKNOWN** in this
  pass; Step 1 of §4.5 must establish it before any Mistral estimate
  is trusted (cf. §02 rule M-2 and its honesty boundary).
- Llama chat-template handling for the admitted files' own templates
  (llama-3 header-token form; mistral `[INST]` form) — from the
  files, per rule L-4.

## 4.4 The five-part admission gate (per model, no exceptions)

From Gufo's quality contract (02 §5; roadmap preamble) specialised
by Aesir's discipline (01 §3):

1. **Census** — the artifact is pinned (HF revision + size + sha256
   in `models.lock.json`), its tensor-type census is recorded
   (per-tensor types incl. the embedding's own type), and every type
   it contains is admitted by the family route table or the model is
   not admitted. Mixed-type is the norm, not an exception.
2. **Matched-token grading vs the CPU oracle** — teacher + candidate
   on the same predetermined history; full next-token distributions
   compared (non-finite counts, normalized-logit error, KL,
   teacher-token NLL, top-1/top-k agreement), graded raw (never
   template-rendered), earliest changed boundary captured on
   discrepancy. Aesir's band applies as prior evidence: rank ≤2 with
   sub-logit gap = faithful. IQ1_S artifacts grade under the T3
   coherence criteria instead — token-exact is impossible by
   construction (D-01).
3. **QUALITY.md** — per-rung entries in
   `docs/internal/models/<model>/QUALITY.md`, failures and
   inconclusive results kept visible; for mistral3, the S-104
   YaRN-at-length caveat stated until the length leg passes.
4. **HTTP pp2048/tg128 with reference column** — release build,
   through the HTTP server, llama.cpp on the same machine in the
   same table (`BENCHMARKS.md`); un-runnable = `N/A`, unfinished =
   `TODO`, never a number without the reference column.
5. **Speculative == AR checked** — if the model admits any
   speculative mode (prompt lookup counts), speculative output must
   equal plain autoregressive output token-for-token; acceptance,
   correctness, and speed reported as three separate numbers. If no
   speculative mode is admitted at first landing, the check is
   recorded as not-applicable with the reason, not silently skipped.

Plus the family-level extras this pack adds from Aesir's record:
spill/residency token-identity if any offload path exists (rule L-2);
YaRN length leg for mistral3 (§02 §2.3); embedding-type end-to-end
proof per admitted embedding quant (rule L-5).

## 4.5 Steps, sized

| # | Step | Size | Depends on |
|---|---|---|---|
| 1 | Recon + census: establish tokenizer coverage (llama SPM/BPE, mistral tekken), template handling, and the config delta llama-vs-qwen / mistral-vs-llama from real files | **S** (days) | candidate artifacts (§4.6) |
| 2 | Family skeleton: `src/families/llama/{config,hip_common}` + model extension skeleton (probe, factory, extension.json/cmake, lock) saying yes to one pinned artifact and loading it on the CPU reference path | **M** (1–2 wks) | 1 |
| 3 | CPU-reference forward + matched-token grading harness green on the first artifact (this is the oracle every later step grades against) | **M** (1–2 wks) | 2 |
| 4 | GPU decode GEMV for the mainstream K/Q8 route set (Sub16-class decoders, family route table) + prefill GEMM; gate parts 2–4 on artifact #1 | **L** (3–5 wks) | 3 |
| 5 | Second artifact admission (mainstream Q8_0 or the i1 IQ set incl. embedding proofs; IQ1_S only under T3 criteria) — mostly gate work if the route set covers it | **S–M** per artifact | 4 (+T1/T3 for IQ) |
| 6 | Mistral delta: YaRN config+kernel, tekken tokenizer if Step 1 found a gap, `[INST]` template; first mistral3 admission incl. the **length leg** | **M–L** (2–4 wks) | 4; S-104 leg is the long pole |
| 7 | Speculative path (prompt lookup first — no draft model needed) + gate part 5; continuation-cache integration proof | **M** (1–3 wks) | 4 |
| 8 | Ship-as-Core paperwork: `extensions.lock`, per-model docs set, Devlab tiers, public model page | **S** (days) | all above per model |

Total to a first admitted llama model: **L–XL** (roughly 6–10 crew-
weeks). Mistral as a config-variant of the llama family is the
cheaper branch of the Step-2 decision; a separate mistral family
repeats Steps 2–4 in miniature and is **not** recommended on current
evidence (one proven file, §02 rule M-3).

## 4.6 Candidate first artifacts (by pin)

1. **SmolLM2-1.7B-Instruct-heretic i1 (llama)** — already on the Z13
   and pinned (`~/src/gufo-fixtures-models/SHA256SUMS.txt`):
   IQ2_M sha256 `71b43b8bdfa92496df78834484393ade3199d8ec0c74a38849a593a27cddad9d`;
   IQ1_S sha256 `ba83f02cffb22ff1d7f93d57b4276d187e8159f3e54e2154fc03ca2864e16559`.
   Small, Aesir-graded (IQ2_M PROVEN faithful; IQ1_S coherence class),
   and it exercises the mixed-type + IQ routes end-to-end. Recommended
   **first** artifact once Step 4's IQ scope is decided; if the family
   lands K-routes first, it is the first IQ admission (Step 5).
   Oprius-3.1-1.1B i1 IQ1_S (sha256
   `704fee0dbbf1d11a1e4c506c30a358be8154ee0be477d1a06e693adaa82432d2`,
   t3-fixtures store) is the second i1 candidate — its IQ3_S embedding
   is the rule-L-5 proof case.
2. **A mainstream llama GGUF at Q4_K_M and/or Q8_0** — e.g. a
   Llama-3.2-3B Q4_K_M (Aesir's CUDA profile line used Llama-3.2-3B
   Q4_K_M and L3-8B-Stheno Q4_K_S as real-weight profiles, 01 §2.1)
   or Stheno Q3_K_M itself, whose crown grades (S-037) are the richest
   prior evidence any llama artifact has. **Pin discipline:** the
   wave store was wiped; whichever file is chosen is re-fetched and
   its HF revision + size + sha256 recorded in `models.lock.json` at
   acquisition — no pin is asserted here for a file not on disk.
3. **A Ministral-3 GGUF** — the Aesir-proven file is the Qwen3.8-
   distilled i1 variant (§02); a mainstream Ministral-3-3B GGUF is a
   *new* admission under rule M-3, not a covered case. Either way:
   pin recorded at acquisition; admission incomplete until the
   YaRN length leg (§02 §2.3) passes.

## 4.7 Open risks, stated plainly

- **YaRN-at-length (S-104) — OPEN.** The largest single unknown in
  this pack. Short-prompt mistral3 correctness is proven; nothing
  beyond ~230-token prompts or past the 16384 original context is.
- **Tokenizer edges — partially UNKNOWN.** Llama-side parity has
  proven conventions (trailing-newline class, 01 §1.4); mistral
  tekken has one file's count parity and no edge corpus (§02 §2.2).
  Budget Step 1 honestly.
- **One-file Mistral record.** Every mistral3 claim traces to a
  single distilled 3B file. Mainstream Mistral files may differ in
  template, tokenizer revision, and rope metadata.
- **IQ1_S grading depends on T3.** If the coherence-grading adoption
  (roadmap T3) has not landed, IQ1_S artifacts cannot be admitted —
  only carried as known-ungradeable. IQ2_M-class mixes do not have
  this dependency.
- **Vendored-MMQ unknown (02 §8 #4).** Whether the vendored IQ vecdot
  code in the Flash-Next/DeepSeek trees is quality-gated is UNKNOWN;
  T1's U1 audit settles it for qwen. A llama family must not quietly
  inherit that surface as its IQ base without the same audit.
- **D-03 (Oprius-i1 IQ1_S step-1 anomaly) — OPEN,** carried with its
  comparator-stability re-open path (01 §1.6 #7).
