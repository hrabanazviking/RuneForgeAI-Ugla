# Llama / Mistral Architecture Know-How Pack — T6 Dossier

**What this is.** The design dossier a future Llama- or Mistral-family Gufo
extension crew starts from, distilled from Project Aesir's CPU-proven
architecture record so the pitfalls do not have to be re-derived. It is the
dossier half of roadmap item **T6** (`research/aesir-gufo-cross-audit/
04-transfer-roadmap.md` §T6). The extension itself is separate,
high-difficulty family-building work; nothing in this folder is code.

**Location choice.** The cross-audit lives at
`research/aesir-gufo-cross-audit/` in this fork, so this pack sits beside
it at `research/llama-mistral-knowhow/`. (At this branch's base the
`research/` tree is carried by the audit branch; the two folders become
siblings when the branches land together.)

**Proof discipline (binding on every claim below).** Claims are the
cross-audit inventory's **PROVEN rows only** (Piece 01,
`01-aesir-asset-inventory.md`). Anything designed-only or unproven in
Aesir's record is labelled **DESIGNED-ONLY** or **OPEN** in place, never
upgraded. Every design rule carries its evidence pointer: `01 §x` =
Piece 01 section; `Wave` = Aesir `docs/MODEL_WAVE_CLOUD_HYPERVISOR_EPYC.md`
(the campaign spine, in the Aesir repo); `02 §x` = Piece 02 (Gufo surface
map). Maturity labels follow Piece 01: PROVEN-IN-RUNS (measured
generating real models on real hardware) / PROVEN-IN-TESTS
(oracle/fixture/test evidence only).

**Contents.**

1. `01-llama-architecture-record.md` — the llama record: Stheno crown,
   spill token-identity, GGUF anatomy, quant mixes in the wild, and every
   llama pitfall Aesir hit, stated as a design rule.
2. `02-mistral-record.md` — mistral3 first landing (Ministral-3): what
   differed from llama/qwen3, YaRN handling, tokenizer notes, and the
   unexercised YaRN-at-length road (S-104) flagged OPEN.
3. `03-transferable-lessons-qwen3-gemma4.md` — qwen3 RoPE/BOS pitfalls;
   gemma4 shared-KV and array-valued-metadata lessons. Gemma is **not**
   to be duplicated: the community gemma4 extension exists and is ahead
   (02 §7). These lessons transfer to family-building generally.
4. `04-gufo-family-build-plan.md` — the Gufo-law build plan: probe +
   factory, the config/weights/forward surfaces mirroring
   `src/models/qwen/`, kernel-route needs, the five-part admission gate
   per model, candidate first artifacts by pin, sized difficulty per
   step, and open risks stated plainly.

**Headline design rules (all proven; details + pointers inside).**

- Grade raw, never against a template-rendered comparator; teacher-forcing
  rank + logit gap; rank ≤2 with sub-logit gap = faithful. (01 §3)
- Dispatch quantization per tensor, never per file: 270/271 real GGUFs
  are mixed-type. (01 §1.3)
- The embedding table is a quant format too: a wrong embedding decoder
  collapses every prompt to `<unk>` while the rest of the engine looks
  fine. (01 §1.3, phase-4 defect)
- RoPE variant and BOS policy are per-architecture gates, not defaults:
  qwen3 needed NeoX split-half + no-BOS; getting either wrong produces
  fluent-looking degeneration, not an error. (01 §5.1)
- Spill/residency changes must re-prove token identity against the
  whole-resident run; "it loads" is not evidence. (01 §5.2)
- YaRN-at-length for mistral3 is **OPEN** (S-104): short-prompt
  correctness is proven; length behaviour was never exercised. (01 §7)
