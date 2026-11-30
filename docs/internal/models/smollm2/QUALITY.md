# SmolLM2-1.7B quality

No grading run exists yet (no forward; F3 owns the first
matched-token grading vs the CPU oracle).

Prior evidence from Aesir's record (dossier 01 section 1.2), CPU
backends: SmolLM2-1.7B-Instruct-heretic-i1 ladder Q4_K_M, Q6_K,
Q5_K_M, Q3_K_M, IQ2_M, IQ1_S -- all CORRECT; IQ2_M PROVEN faithful
(teacher-forcing rank band); IQ1_S CORRECT-as-faithful in the
coherence class (token-exact parity is not proven by construction,
D-01 -- grade under the T3 coherence criteria).

## F3 grading (2026-11-30, this branch; full record: F3_RECORD.md)

Oracle: llama.cpp on this machine (`llama-server` dd6b945, -ngl 0),
RAW prompts, teacher-forcing on the oracle's greedy history.

- **IQ2_M -- PASS (Aesir band).** P1 "The capital of France is",
  20 steps: rank-0 18/20, rank<=2/sub-logit 20/20, mean gap 0.022,
  max gap 0.408. P3 structured, 13 steps: rank-0 13/13
  (token-exact incl. EOS; the oracle's own output is exactly
  `{"city": "Paris", "country": "France"}`). Combined band
  33/33 = 100% >= the 95% faithful band. Free-running greedy P1:
  coherent factual loop (" Paris. The capital of France is
  Paris." repeated) -- the file's raw greedy class.
- **IQ1_S -- COHERENCE-FAITHFUL (T3 class; token-exact not
  demanded, D-01).** Reference generation on the same file opens
  " often described as the while; ..." (T3's filed sample opens
  identically) and stops at EOS; Gufo generates " theateau, but
  the same as above." + EOS: sentence-shaped, one degraded token
  blend, clean stop -- the reference's own 1-bit behaviour class.
  Dequant bit-exactness for this file: T2/T3 banked (1.71B
  elements, max diff 0).
- **Failure kept visible:** F3's first gate run (split-half NeoX
  RoPE) FAILED both prompts (band 75% / 53.8%). Bisect proved the
  family's GGUF Q/K layout takes interleaved pairing; fixed and
  re-graded to the PASS above. Full bisect table in F3_RECORD.md.
- Speculative: NOT APPLICABLE for both files (no MTP/draft tensors
  in the 218-tensor census; see F3_RECORD.md gate part (e)).
- HTTP gate (part d): TODO -- no llama serve path exists yet
  (driver refuses by name pending the smollm tokenizer parity
  corpus). No HTTP number is claimed.
